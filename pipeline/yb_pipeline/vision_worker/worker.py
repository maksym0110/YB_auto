"""Vision observation worker (runs in the isolated vision venv, e.g. D:\\YB\\.venv-vision).

Usage: python -I -B worker.py <job.json>

The job JSON is written by the main pipeline (`yb_pipeline.vision`). Modes:
- "doctor":  report interpreter / package / device facts (optionally load the models once, on the job's device).
- "probe":   (v0.5.1) can this interpreter execute CUDA work (real kernels + torchvision nms / roi_align), and the
             runtime fingerprint of the device the main pipeline should use (gpu.py).
- "analyze": decode the source sequentially with FFmpeg (rawvideo rgb24, `-fps_mode passthrough`, so the n-th decoded
             picture is source frame n), run the providers on the requested frame indices and write one JSON record
             per frame into the cache directory (`frames/NNNNNN.json`, atomic tmp + replace). Frames already in the
             cache are skipped (resume); they are still decoded because decoding must stay sequential.
- "preview": decode the requested frames and draw the overlay spec prepared by the main pipeline (draw.py).
The worker never writes next to the source video and never re-encodes it. A final report is written to job["report"].

Devices (v0.5.1): the job names the device the main pipeline selected ("cpu" or "cuda"; "auto" is resolved here
only for direct use) and the runtime fingerprint it expects. The worker never switches devices on its own: when CUDA
fails (load, kernel error, out of memory after the configured retries) it stops with status "device_failed" and
exit code 4, and the frames it already wrote stay in the cache of the CUDA runtime only. The main pipeline then
fails (`cuda`) or starts a separate CPU run with its own cache key (`auto`).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import camera  # noqa: E402
import gpu  # noqa: E402
import providers  # noqa: E402
import rle  # noqa: E402

FRAME_SCHEMA = "yb.vision-frame/1"
EXIT_DEVICE_FAILED = 4


def peak_rss_mb():
    """Peak working set of this process in MB (Windows), or ru_maxrss elsewhere; None if unavailable."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                            ("PeakPagefileUsage", ctypes.c_size_t)]
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return round(pmc.PeakWorkingSetSize / 2**20, 1)
            return None
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    except Exception:  # noqa: BLE001
        return None


def write_json_atomic(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, sort_keys=True, separators=(",", ":"))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def frame_path(cache_dir: Path, idx: int) -> Path:
    return cache_dir / "frames" / f"{idx:06d}.json"


def cached_ok(path: Path, idx: int, cache_key: str) -> bool:
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return rec.get("schema") == FRAME_SCHEMA and rec.get("frame") == idx and rec.get("cache_key") == cache_key


def decode_frames(ffmpeg: str, source: str, w: int, h: int, last: int):
    """Yield (index, rgb uint8 HxWx3) for frames 0..last in decode order. Raises if FFmpeg ends early."""
    cmd = [ffmpeg, "-v", "error", "-nostdin", "-i", source, "-map", "0:v:0", "-fps_mode", "passthrough",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    size = w * h * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL)
    try:
        idx = 0
        while idx <= last:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                err = proc.stderr.read().decode("utf-8", "replace")[-2000:]
                raise RuntimeError(f"FFmpeg ended after {idx} frames (needed frame {last}); {err.strip()}")
            yield idx, np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3).copy()
            idx += 1
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        proc.stdout.close()
        proc.stderr.close()


def prefetched(gen, depth: int):
    """Decode ahead in a thread (bounded queue) so FFmpeg's pipe read overlaps inference. depth 0 = off."""
    if depth <= 0:
        yield from gen
        return
    import queue
    import threading
    q = queue.Queue(maxsize=depth)
    done = object()
    stop = threading.Event()

    def pump():
        try:
            for item in gen:
                while not stop.is_set():
                    try:
                        q.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
                if stop.is_set():
                    return
            q.put(done)
        except BaseException as exc:  # noqa: BLE001 - re-raised in the consumer
            if not stop.is_set():
                q.put(exc)

    th = threading.Thread(target=pump, daemon=True)
    th.start()
    try:
        while True:
            item = q.get()
            if item is done:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()
        try:                                   # unblock a producer waiting on a full queue
            while True:
                q.get_nowait()
        except queue.Empty:
            pass
        th.join(timeout=30)
        if not th.is_alive():
            gen.close()                        # kills FFmpeg if it is still running


def make_providers(job):
    if job.get("provider") == "mock":
        opts = job.get("mock") or {}
        return providers.MockDetector(opts), providers.MockPose(opts)
    d, p = job["detector"], job["pose"]
    return (providers.TorchDetector(d["weights"], d["sha256"], d["min_score"]),
            providers.TorchPose(p["weights"], p["sha256"], p["min_score"]))


class DeviceFailed(Exception):
    def __init__(self, at, kind, reason):
        super().__init__(reason)
        self.at, self.kind, self.reason = at, kind, reason


def resolve_device(job, report):
    """The device this run uses. "cpu"/"cuda" are taken as given (an unusable CUDA fails the run, it does not
    fall back); "auto" (direct worker use only) probes CUDA and falls back to cpu with the reason recorded."""
    requested = job.get("device", "cpu")
    if requested not in ("cpu", "cuda", "auto"):
        raise ValueError(f"device {requested!r}")
    if requested == "cpu":
        return "cpu"
    pr = gpu.probe(provider=job.get("provider", "torch"), mock=job.get("mock"))
    report["probe"] = pr
    if pr["ok"]:
        return "cuda"
    if requested == "cuda":
        raise DeviceFailed("select", "device", f"CUDA cannot execute: {pr['reason']}")
    report["notes"].append(f"auto: CUDA not used: {pr['reason']}")
    report["fallbacks"].append({"from": "cuda", "to": "cpu", "at": "select", "reason": pr["reason"]})
    return "cpu"


def check_runtime(job, device, report):
    fp = gpu.fingerprint(device, provider=job.get("provider", "torch"))
    report["runtime"] = fp
    want = job.get("runtime")
    if want is not None and want != fp:
        raise DeviceFailed("select", "runtime", f"runtime differs from the planned one: planned {want}, actual {fp}")
    return fp


def load_all(provs, device):
    try:
        for pr in provs:
            pr.load(device)
    except providers.DeviceError as exc:
        raise DeviceFailed("load", exc.kind, str(exc)) from None


def boxes_of(dets):
    return [d["box"] for d in dets]


def analyze(job, report):
    src, w, h = job["source"], int(job["width"]), int(job["height"])
    cache_dir = Path(job["cache_dir"])
    key = job["cache_key"]
    wanted = sorted(set(int(i) for i in job["frames"]))
    if not wanted:
        raise ValueError("no frames requested")
    mock = job.get("provider") == "mock"
    mock_opts = job.get("mock") or {}
    threads = int(job.get("threads") or 0)
    if not mock and threads > 0:
        import torch
        torch.set_num_threads(threads)
    if not mock:
        import torch
        torch.backends.cudnn.benchmark = False      # same algorithm choice every run (recorded in the fingerprint)
    oom_retries = int(job.get("cuda_oom_retries", 1))
    det, pose = make_providers(job)
    t0 = time.perf_counter()
    device = resolve_device(job, report)
    report["device"] = device
    check_runtime(job, device, report)
    todo = [i for i in wanted if not cached_ok(frame_path(cache_dir, i), i, key)]
    report["cached"] = len(wanted) - len(todo)
    report["providers"] = {"detector": det.describe(), "pose": pose.describe()}
    if not todo:
        return
    gpu.reset_peaks()
    load_all((det, pose), device)
    report["load_s"] = round(time.perf_counter() - t0, 3)
    report["cuda_memory_after_load"] = gpu.memory() if device == "cuda" else None
    todo_set = set(todo)
    mthr = float(job.get("mask_threshold", 0.5))
    factor = int(job.get("camera_downscale", 4))
    prev = None
    done = 0
    t_dec = time.perf_counter()
    frames_iter = prefetched(decode_frames(job["ffmpeg"], src, w, h, todo[-1]), int(job.get("prefetch", 0)))
    try:
        for idx, rgb in frames_iter:
            dec_ms = (time.perf_counter() - t_dec) * 1000
            if idx in todo_set:
                rec = {"schema": FRAME_SCHEMA, "frame": idx, "cache_key": key, "width": w, "height": h,
                       "errors": [], "timings_ms": {"decode": round(dec_ms, 2)}}
                attempt = 0
                while True:
                    try:
                        rec.update(process_frame(idx, rgb, prev, det, pose, mthr, factor, rec, report))
                        break
                    except providers.DeviceError as exc:
                        if device == "cpu":
                            report["failed"].append({"frame": idx, "error": f"device error: {exc}"})
                            rec = None
                            break
                        if exc.kind == "oom" and attempt < oom_retries:
                            attempt += 1
                            gpu.empty_cache()
                            report.setdefault("oom_retries", []).append({"frame": idx, "attempt": attempt,
                                                                         "reason": str(exc)[:300]})
                            rec["errors"] = []
                            continue
                        raise DeviceFailed(f"frame {idx}", exc.kind, str(exc)) from None
                    except Exception as exc:  # noqa: BLE001 - provider failure: frame not cached, retried next run
                        report["failed"].append({"frame": idx, "error": f"{type(exc).__name__}: {exc}"})
                        rec = None
                        break
                if rec is not None:
                    rec["device"] = device
                    if device == "cuda":
                        mem = gpu.memory()
                        if mem:
                            rec["cuda_memory_mb"] = {k: mem[k] for k in ("allocated_mb", "reserved_mb")}
                    write_json_atomic(frame_path(cache_dir, idx), rec)
                    report["processed"] += 1
                    done += 1
                    print(json.dumps({"progress": idx, "done": done, "todo": len(todo)}), flush=True)
                    if mock_opts.get("crash_after") and done >= int(mock_opts["crash_after"]):
                        sys.stdout.flush()
                        os._exit(3)  # simulated interruption (tests only)
            prev = rgb
            t_dec = time.perf_counter()
    finally:
        if device == "cuda":
            report["cuda_memory"] = gpu.memory()


def process_frame(idx, rgb, prev, det, pose, mthr, factor, rec, report):
    h, w = rgb.shape[:2]
    out = {}
    t = time.perf_counter()
    raw = det.infer(rgb, idx)
    t1 = time.perf_counter()
    dets, errs = providers.check_detections(raw, w, h)
    rec["errors"].extend(errs)
    detections = []
    for i, d in enumerate(sorted(dets, key=lambda d: -d["score"])):
        item = {"id": f"d{i}", "score": round(d["score"], 6), "box": [round(v, 3) for v in d["box"]]}
        m = d.get("mask_prob")
        if m is not None:
            mask = m >= mthr
            enc = rle.encode(mask)
            area = int(mask.sum())
            if area:
                ys, xs = np.nonzero(mask)
                mbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                mscore = float(m[mask].mean())
            else:
                mbox, mscore = None, None
            item.update({"mask": enc, "mask_area": area, "mask_bbox": mbox, "mask_sha256": rle.fingerprint(enc),
                         "mask_mean_prob": None if mscore is None else round(mscore, 6)})
        detections.append(item)
    t2 = time.perf_counter()
    rawp = pose.infer(rgb, idx)
    t3 = time.perf_counter()
    poses, perrs = providers.check_poses(rawp, w, h)
    rec["errors"].extend(perrs)
    out["detections"] = detections
    out["poses"] = [{"id": f"p{i}", "score": round(p["score"], 6), "box": [round(v, 3) for v in p["box"]],
                     "keypoints": [[round(x, 3), round(y, 3)] for x, y in p["keypoints"]],
                     "keypoint_scores": [round(s, 4) for s in p["keypoint_scores"]]}
                    for i, p in enumerate(sorted(poses, key=lambda p: -p["score"]))]
    if prev is not None and prev.shape == rgb.shape:
        try:
            # Person areas of the CURRENT frame mask both images, so the result for frame n depends only on
            # frames n-1 and n (not on which other frames were sampled).
            bx = boxes_of(detections)
            out["camera"] = camera.measure(prev, rgb, bx, bx, factor=factor)
        except Exception as exc:  # noqa: BLE001
            out["camera"] = None
            rec["errors"].append({"stage": "camera", "error": f"{type(exc).__name__}: {exc}"})
    else:
        out["camera"] = None
    t4 = time.perf_counter()
    rec["timings_ms"].update({"detector": round((t1 - t) * 1000, 2), "masks": round((t2 - t1) * 1000, 2),
                              "pose": round((t3 - t2) * 1000, 2), "camera": round((t4 - t3) * 1000, 2)})
    return out


def preview(job, report):
    import draw
    w, h = int(job["width"]), int(job["height"])
    specs = {int(k): v for k, v in job["overlays"].items()}
    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    written, thumbs = [], []
    for idx, rgb in decode_frames(job["ffmpeg"], job["source"], w, h, max(specs)):
        if idx in specs:
            img = draw.overlay(rgb, specs[idx])
            p = out_dir / f"frame_{idx:06d}.png"
            if p.exists():
                raise FileExistsError(p)
            img.save(p)
            written.append(str(p))
            thumbs.append((idx, img))
    if job.get("sheet") and thumbs:
        sheet = out_dir / "contact_sheet.png"
        if sheet.exists():
            raise FileExistsError(sheet)
        draw.contact_sheet(thumbs, int(job.get("sheet_width", 480))).save(sheet)
        written.append(str(sheet))
    report["written"] = written


def doctor(job, report):
    import platform
    info = {"python": sys.version.split()[0], "executable": sys.executable, "platform": platform.platform(),
            "numpy": np.__version__}
    try:
        import PIL
        info["pillow"] = PIL.__version__
    except ImportError as exc:
        info["pillow_error"] = str(exc)
    try:
        import torch
        import torchvision
        info.update({"torch": torch.__version__, "torchvision": torchvision.__version__,
                     "torch_cuda_build": torch.version.cuda, "cuda_available": bool(torch.cuda.is_available()),
                     "torch_threads": torch.get_num_threads()})
        if torch.cuda.is_available():
            info["cuda_device"] = torch.cuda.get_device_name(0)
            info["cuda_capability"] = list(torch.cuda.get_device_capability(0))
    except ImportError as exc:
        info["torch_error"] = str(exc)
    if job.get("probe_cuda"):
        info["cuda_probe"] = gpu.probe(provider=job.get("provider", "torch"), mock=job.get("mock"))
    if job.get("load_models"):
        det, pose = make_providers(job)
        t = time.perf_counter()
        dev = job.get("device", "cpu") if job.get("device") in ("cpu", "cuda") else "cpu"
        info["models_device"] = dev
        for pr in (det, pose):
            try:
                pr.load(dev)
                info.setdefault("models", {})[pr.name] = "loaded"
            except Exception as exc:  # noqa: BLE001
                info.setdefault("models", {})[pr.name] = f"{type(exc).__name__}: {exc}"
        info["load_s"] = round(time.perf_counter() - t, 3)
        if dev == "cuda":
            info["cuda_memory_after_load"] = gpu.memory()
    report["doctor"] = info


def probe(job, report):
    """Resolve the device for job["device"] and return the runtime fingerprint the main pipeline keys caches by."""
    want = job.get("device", "cpu")
    report["requested"] = want
    if want == "cpu":
        report["device"] = "cpu"
    else:
        pr = gpu.probe(provider=job.get("provider", "torch"), mock=job.get("mock"))
        report["probe"] = pr
        report["device"] = "cuda" if pr["ok"] else None
        if not pr["ok"]:
            report["reason"] = pr["reason"]
            return
    report["runtime"] = gpu.fingerprint(report["device"], provider=job.get("provider", "torch"))


def main(argv):
    if len(argv) != 2:
        print("usage: worker.py <job.json>", file=sys.stderr)
        return 2
    job = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    report = {"schema": "yb.vision-worker-report/1", "mode": job.get("mode"), "status": "error", "processed": 0,
              "cached": 0, "failed": [], "fallbacks": [], "notes": [], "error": None}
    t = time.perf_counter()
    code = 1
    try:
        {"analyze": analyze, "preview": preview, "doctor": doctor, "probe": probe}[job["mode"]](job, report)
        report["status"] = "ok" if not report["failed"] else "partial"
        code = 0
    except DeviceFailed as exc:
        report["status"] = "device_failed"
        report["device_failure"] = {"device": report.get("device"), "at": exc.at, "kind": exc.kind,
                                    "reason": exc.reason[:2000]}
        report["error"] = f"DeviceFailed at {exc.at} ({exc.kind}): {exc.reason[:1000]}"
        code = EXIT_DEVICE_FAILED
    except Exception as exc:  # noqa: BLE001
        report["error"] = f"{type(exc).__name__}: {exc}"
    report["wall_s"] = round(time.perf_counter() - t, 3)
    report["peak_rss_mb"] = peak_rss_mb()
    write_json_atomic(Path(job["report"]), report)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv))
