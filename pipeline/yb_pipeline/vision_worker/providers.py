"""Vision model providers for the observation worker.

A provider has `describe()` (what it is: model, weights, versions), `load(device)` and `infer(rgb, frame)` returning
raw per-person outputs. Every output is checked by `check_detections` / `check_poses` before it is recorded: malformed
or non-finite values are dropped and reported, never repaired or invented.

Providers:
- `torch_detector`: torchvision Mask R-CNN ResNet-50 FPN v2 (COCO), the same weights file the official QC uses for
  its alignment layer, loaded read-only from a verified path. Person class only. Output: box, score, soft mask.
- `torch_pose`: torchvision Keypoint R-CNN ResNet-50 FPN (COCO person keypoints, 17 points). Output: box, score,
  keypoints (x, y) and per-keypoint heatmap scores (raw logits, NOT calibrated probabilities).
- `mock_detector` / `mock_pose`: deterministic synthetic people for tests (no torch); can inject failures, invalid
  output, CUDA load failures, per-frame CUDA kernel errors and (transient or persistent) CUDA out-of-memory.
Torch is imported only by the torch providers. Weights are never downloaded: `weights=None`, `weights_backbone=None`
and `load_state_dict` from the configured file.
"""
from __future__ import annotations

import math

import numpy as np

COCO_KEYPOINTS = ("nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
                  "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
                  "right_knee", "left_ankle", "right_ankle")
PERSON_LABEL = 1


class ProviderError(RuntimeError):
    pass


class DeviceError(ProviderError):
    """The requested accelerator failed. The worker stops on that device (it never mixes devices in one cache);
    the main pipeline decides whether a CPU run follows (`auto`) or the command fails (`cuda`)."""

    def __init__(self, msg, kind="device"):
        super().__init__(msg)
        self.kind = kind            # "device" | "oom"


def _is_oom(exc) -> bool:
    import torch
    oom = getattr(torch.cuda, "OutOfMemoryError", None)
    return (oom is not None and isinstance(exc, oom)) or "out of memory" in str(exc).lower()


def to_input(rgb, device):
    """HxWx3 uint8 -> 3xHxW float32 in [0, 1] on `device`. The uint8 image is moved first (4x fewer bytes than
    float32) and converted on the device; uint8/255 in float32 is correctly rounded on CPU and CUDA alike.
    The result is reused by both models of one frame (same numpy array object)."""
    import torch
    cache = to_input.__dict__.setdefault("last", (None, None, None))
    if cache[0] is rgb and cache[1] == device:
        return cache[2]
    t = torch.from_numpy(rgb).to(device, non_blocking=False).permute(2, 0, 1).float().div_(255.0)
    to_input.last = (rgb, device, t)
    return t


def release_input():
    to_input.last = (None, None, None)


def _run_model(model, device, rgb):
    """One forward pass. CUDA failures become DeviceError (kind "oom" after the cache is released); the worker
    decides about a retry. Timings are honest: the CUDA stream is synchronised before returning."""
    import torch
    try:
        with torch.inference_mode():
            out = model([to_input(rgb, device)])[0]
            if device != "cpu":
                torch.cuda.synchronize()
        return out
    except RuntimeError as exc:
        if device == "cpu":
            raise
        oom = _is_oom(exc)
        release_input()
        if oom:
            torch.cuda.empty_cache()
            raise DeviceError(f"CUDA out of memory: {exc}", kind="oom") from None
        raise DeviceError(str(exc)) from None


# ---------------------------------------------------------------- output checks

def _finite(*vals) -> bool:
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals)


def check_box(box, w, h):
    if len(box) != 4 or not _finite(*box):
        return "box is not 4 finite numbers"
    x1, y1, x2, y2 = box
    if not (x2 > x1 and y2 > y1):
        return "box has no area"
    if x1 < -1 or y1 < -1 or x2 > w + 1 or y2 > h + 1:
        return "box outside the image"
    return None


def check_detections(raw, w, h):
    ok, errors = [], []
    for i, d in enumerate(raw):
        box = [float(v) for v in d.get("box", [])]
        problem = check_box(box, w, h)
        score = d.get("score")
        if problem is None and not (_finite(score) and 0.0 <= score <= 1.0):
            problem = f"score {score!r} not in [0, 1]"
        m = d.get("mask_prob")
        if problem is None and m is not None:
            if getattr(m, "shape", None) != (h, w):
                problem = f"mask shape {getattr(m, 'shape', None)} is not {(h, w)}"
            elif not np.isfinite(m).all():
                problem = "mask has non-finite values"
        if problem:
            errors.append({"stage": "detector", "index": i, "error": problem})
            continue
        ok.append({"box": [min(max(box[0], 0.0), w), min(max(box[1], 0.0), h), min(max(box[2], 0.0), w),
                           min(max(box[3], 0.0), h)], "score": float(score), "mask_prob": m})
    return ok, errors


def check_poses(raw, w, h):
    ok, errors = [], []
    for i, p in enumerate(raw):
        box = [float(v) for v in p.get("box", [])]
        problem = check_box(box, w, h)
        kps, ks = p.get("keypoints"), p.get("keypoint_scores")
        if problem is None and not (_finite(p.get("score")) and 0.0 <= p["score"] <= 1.0):
            problem = f"score {p.get('score')!r} not in [0, 1]"
        if problem is None and (kps is None or len(kps) != 17 or ks is None or len(ks) != 17):
            problem = "keypoints are not 17 points with 17 scores"
        if problem is None:
            for (x, y), s in zip(kps, ks):
                if not _finite(x, y, s):
                    problem = "non-finite keypoint"
                    break
        if problem:
            errors.append({"stage": "pose", "index": i, "error": problem})
            continue
        ok.append({"box": box, "score": float(p["score"]),
                   "keypoints": [[float(x), float(y)] for x, y in kps], "keypoint_scores": [float(s) for s in ks]})
    return ok, errors


# ---------------------------------------------------------------- torch providers

def _torch_load(weights):
    import torch
    return torch.load(weights, map_location="cpu", weights_only=True)


def _unload(prov):
    """Drop the model and return its CUDA memory to the driver (safe release between runs)."""
    dev = prov.device
    prov.model = None
    release_input()
    if dev != "cpu":
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()


class TorchDetector:
    name = "torch_detector"

    def __init__(self, weights: str, sha256: str, min_score: float):
        self.weights, self.sha256, self.min_score = weights, sha256, min_score
        self.model = None
        self.device = "cpu"

    def describe(self):
        import torchvision
        return {"provider": self.name, "model": "torchvision.models.detection.maskrcnn_resnet50_fpn_v2",
                "classes": "COCO (person = label 1)", "weights": self.weights, "weights_sha256": self.sha256,
                "torchvision": torchvision.__version__}

    def load(self, device):
        import torch
        from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
        m = maskrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, num_classes=91,
                                     box_score_thresh=self.min_score)
        m.load_state_dict(_torch_load(self.weights))
        m.eval()
        try:
            self.model = m.to(device)
        except Exception as exc:  # noqa: BLE001
            raise DeviceError(f"cannot move the detector to {device}: {exc}",
                              kind="oom" if "out of memory" in str(exc).lower() else "device") from None
        self.device = device
        torch.set_grad_enabled(False)

    def unload(self):
        _unload(self)

    def infer(self, rgb, frame):
        out = _run_model(self.model, self.device, rgb)
        res = []
        for box, label, score, mask in zip(out["boxes"].cpu().numpy(), out["labels"].cpu().numpy(),
                                           out["scores"].cpu().numpy(), out["masks"].cpu().numpy()):
            if int(label) == PERSON_LABEL:
                res.append({"box": box.tolist(), "score": float(score), "mask_prob": mask[0]})
        return res


class TorchPose:
    name = "torch_pose"

    def __init__(self, weights: str, sha256: str, min_score: float):
        self.weights, self.sha256, self.min_score = weights, sha256, min_score
        self.model = None
        self.device = "cpu"

    def describe(self):
        import torchvision
        return {"provider": self.name, "model": "torchvision.models.detection.keypointrcnn_resnet50_fpn",
                "keypoints": list(COCO_KEYPOINTS), "keypoint_score": "raw heatmap logit (not a calibrated probability)",
                "weights": self.weights, "weights_sha256": self.sha256, "torchvision": torchvision.__version__}

    def load(self, device):
        import torch
        from torchvision.models.detection import keypointrcnn_resnet50_fpn
        m = keypointrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=2, num_keypoints=17,
                                      box_score_thresh=self.min_score)
        m.load_state_dict(_torch_load(self.weights))
        m.eval()
        try:
            self.model = m.to(device)
        except Exception as exc:  # noqa: BLE001
            raise DeviceError(f"cannot move the pose model to {device}: {exc}",
                              kind="oom" if "out of memory" in str(exc).lower() else "device") from None
        self.device = device
        torch.set_grad_enabled(False)

    def unload(self):
        _unload(self)

    def infer(self, rgb, frame):
        out = _run_model(self.model, self.device, rgb)
        res = []
        for box, label, score, kps, ks in zip(out["boxes"].cpu().numpy(), out["labels"].cpu().numpy(),
                                              out["scores"].cpu().numpy(), out["keypoints"].cpu().numpy(),
                                              out["keypoints_scores"].cpu().numpy()):
            if int(label) == PERSON_LABEL:
                res.append({"box": box.tolist(), "score": float(score), "keypoints": kps[:, :2].tolist(),
                            "keypoint_scores": ks.tolist()})
        return res


# ---------------------------------------------------------------- mock providers (tests)

def mock_people(frame, w, h, opts):
    """Deterministic synthetic people: person A walks right, person B walks left (they cross mid-clip);
    `hide` = {person: [frames]} removes a person (occlusion / missed detection)."""
    people = []
    n = max(int(opts.get("frames", 48)), 2)
    for k, (x0, x1) in enumerate(((0.15, 0.75), (0.8, 0.2))):
        if frame in (opts.get("hide") or {}).get(str(k), []):
            continue
        u = min(frame / (n - 1), 1.0)
        cx = (x0 + (x1 - x0) * u) * w
        bw, bh = 0.12 * w, 0.6 * h
        top = 0.25 * h + k * 0.02 * h
        people.append((cx - bw / 2, top, cx + bw / 2, top + bh, 0.95 - 0.1 * k))
    return people


class MockDetector:
    name = "mock_detector"

    def __init__(self, opts):
        self.opts = opts
        self.device = "cpu"

    def describe(self):
        return {"provider": self.name, "model": "synthetic", "weights": None, "weights_sha256": None}

    def load(self, device):
        if device == "cuda" and self.opts.get("cuda_fails"):
            raise DeviceError("mock: CUDA unavailable")
        self.device = device
        self.oom_seen = set()

    def unload(self):
        self.device = "cpu"

    def infer(self, rgb, frame):
        if self.device == "cuda":
            if frame in (self.opts.get("cuda_error_frames") or []):
                raise DeviceError(f"mock: CUDA kernel failed on frame {frame}")
            if frame in (self.opts.get("oom_frames") or []):          # out of memory on every attempt
                raise DeviceError(f"mock: CUDA out of memory on frame {frame}", kind="oom")
            if frame in (self.opts.get("oom_once_frames") or []) and frame not in self.oom_seen:
                self.oom_seen.add(frame)                               # first attempt only: a retry succeeds
                raise DeviceError(f"mock: CUDA out of memory on frame {frame} (transient)", kind="oom")
        if frame in (self.opts.get("fail_frames") or []):
            raise ProviderError(f"mock: inference failed on frame {frame}")
        h, w = rgb.shape[:2]
        out = []
        for x1, y1, x2, y2, s in mock_people(frame, w, h, self.opts):
            m = np.zeros((h, w), dtype=np.float32)
            m[int(y1):int(y2), int(x1):int(x2)] = 0.9
            out.append({"box": [x1, y1, x2, y2], "score": s, "mask_prob": m})
        if frame in (self.opts.get("invalid_frames") or []):
            out.append({"box": [float("nan"), 0, 10, 10], "score": 0.9, "mask_prob": None})
        return out


class MockPose:
    name = "mock_pose"

    def __init__(self, opts):
        self.opts = opts
        self.device = "cpu"

    def describe(self):
        return {"provider": self.name, "model": "synthetic", "keypoints": list(COCO_KEYPOINTS), "weights": None,
                "weights_sha256": None}

    def load(self, device):
        self.device = device

    def unload(self):
        self.device = "cpu"

    def infer(self, rgb, frame):
        h, w = rgb.shape[:2]
        out = []
        for x1, y1, x2, y2, s in mock_people(frame, w, h, self.opts):
            cx, bh = (x1 + x2) / 2, y2 - y1
            ys = [0.05, 0.04, 0.04, 0.05, 0.05, 0.2, 0.2, 0.35, 0.35, 0.5, 0.5, 0.52, 0.52, 0.74, 0.74, 0.97, 0.97]
            xs = [0, 0.01, -0.01, 0.02, -0.02, 0.04, -0.04, 0.05, -0.05, 0.05, -0.05, 0.02, -0.02, 0.02, -0.02,
                  0.02, -0.02]
            kps = [[cx + dx * w, y1 + dy * bh] for dx, dy in zip(xs, ys)]
            scores = [5.0] * 17
            for j in (self.opts.get("low_keypoints") or []):
                scores[j] = -1.0
            out.append({"box": [x1, y1, x2, y2], "score": s, "keypoints": kps, "keypoint_scores": scores})
        return out
