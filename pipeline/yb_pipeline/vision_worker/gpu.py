"""CUDA capability checks and runtime fingerprints for the vision worker (v0.5.1).

`torch.cuda.is_available()` only says that a driver and a CUDA build are present. `probe()` also runs real kernels on
the device and compares them with the CPU: a matmul, a convolution, and the two torchvision operators the R-CNN
models depend on (`nms`, `roi_align`). A wheel without kernels for this GPU's architecture fails here ("no kernel
image is available"), not later in the middle of a run.

`fingerprint()` is what makes results of one runtime distinguishable from another: device, torch / torchvision
versions, CUDA runtime and cuDNN versions, GPU model and compute capability, numerical precision. The main pipeline
puts it into the cache key and the observation provenance, so CPU and GPU records are never mixed in one cache.
"""
from __future__ import annotations

import time

PRECISION = "fp32"          # FP16 / quantisation are not used (output equivalence first)


def _mb(n):
    return round(n / 2**20, 1)


def fingerprint(device: str, *, provider: str = "torch") -> dict:
    """Runtime identity of results computed on `device` ("cpu" or "cuda") in this interpreter."""
    if provider == "mock":
        return {"device": device, "provider": "mock", "precision": PRECISION}
    import torch
    import torchvision
    fp = {"device": device, "torch": torch.__version__, "torchvision": torchvision.__version__,
          "precision": PRECISION}
    if device == "cuda":
        maj, mnr = torch.cuda.get_device_capability(0)
        fp.update(cuda_runtime=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                  gpu=torch.cuda.get_device_name(0), compute_capability=f"{maj}.{mnr}",
                  cudnn_benchmark=bool(torch.backends.cudnn.benchmark))
    else:
        fp["cuda_runtime"] = None
    return fp


def memory() -> dict | None:
    """Current CUDA memory facts in MB (None when CUDA is not initialised)."""
    try:
        import torch
        if not torch.cuda.is_available() or not torch.cuda.is_initialized():
            return None
        free, total = torch.cuda.mem_get_info()
        return {"free_mb": _mb(free), "total_mb": _mb(total), "allocated_mb": _mb(torch.cuda.memory_allocated()),
                "reserved_mb": _mb(torch.cuda.memory_reserved()),
                "peak_allocated_mb": _mb(torch.cuda.max_memory_allocated()),
                "peak_reserved_mb": _mb(torch.cuda.max_memory_reserved())}
    except Exception:  # noqa: BLE001
        return None


def reset_peaks():
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.reset_peak_memory_stats()
    except Exception:  # noqa: BLE001
        pass


def empty_cache():
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def utilisation_pct() -> int | None:
    """GPU utilisation from NVML when torch exposes it (pynvml is not required; None when unavailable)."""
    try:
        import torch
        return int(torch.cuda.utilization(0))
    except Exception:  # noqa: BLE001
        return None


def probe(*, provider: str = "torch", mock: dict | None = None) -> dict:
    """Can this interpreter really execute CUDA work? Returns {"ok": bool, "reason": str|None, "checks": [...],
    "facts": {...}}. Never raises."""
    mock = mock or {}
    if provider == "mock":
        if mock.get("cuda_probe_fails") or mock.get("cuda_fails"):
            return {"ok": False, "reason": "mock: CUDA probe failed", "checks": [], "facts": {"mock": True}}
        return {"ok": True, "reason": None, "checks": [{"name": "mock", "ok": True}], "facts": {"mock": True}}
    checks, facts = [], {}

    def check(name, fn):
        t = time.perf_counter()
        try:
            detail = fn()
            checks.append({"name": name, "ok": True, "detail": detail, "ms": round((time.perf_counter() - t) * 1e3, 1)})
            return True
        except Exception as exc:  # noqa: BLE001
            checks.append({"name": name, "ok": False, "detail": f"{type(exc).__name__}: {exc}"[:600]})
            return False

    try:
        import torch
        import torchvision
        from torchvision.ops import nms, roi_align
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "reason": f"cannot import torch/torchvision: {exc}", "checks": [], "facts": {}}
    facts.update(torch=torch.__version__, torchvision=torchvision.__version__, torch_cuda_build=torch.version.cuda,
                 cuda_available=bool(torch.cuda.is_available()))
    if not torch.version.cuda:
        return {"ok": False, "reason": f"torch {torch.__version__} is a CPU-only build", "checks": checks,
                "facts": facts}
    if not torch.cuda.is_available():
        return {"ok": False, "reason": f"torch {torch.__version__} (CUDA {torch.version.cuda}) reports no usable "
                "CUDA device (driver too old, no GPU, or CUDA_VISIBLE_DEVICES hides it)", "checks": checks,
                "facts": facts}
    maj, mnr = torch.cuda.get_device_capability(0)
    arch = torch.cuda.get_arch_list()
    free, total = torch.cuda.mem_get_info()
    facts.update(gpu=torch.cuda.get_device_name(0), compute_capability=f"{maj}.{mnr}", arch_list=arch,
                 cudnn=torch.backends.cudnn.version(), device_count=torch.cuda.device_count(),
                 vram_total_mb=_mb(total), vram_free_mb=_mb(free))
    sm = f"sm_{maj}{mnr}"
    ptx_ok = any(a.startswith("compute_") and int(a.split("_")[1]) <= maj * 10 + mnr for a in arch)
    same_major = any(a.startswith(f"sm_{maj}") and int(a[3:]) <= maj * 10 + mnr for a in arch)
    facts["arch_supported"] = sm in arch or same_major or ptx_ok
    checks.append({"name": "arch", "ok": facts["arch_supported"],
                   "detail": f"{sm} vs build {' '.join(arch)}"})

    g = torch.Generator().manual_seed(0)

    def matmul():
        a = torch.randn(512, 512, generator=g)
        b = torch.randn(512, 512, generator=g)
        c = (a.cuda() @ b.cuda()).cpu()
        err = float((c - a @ b).abs().max())
        if not err < 1e-2:
            raise AssertionError(f"max |cuda - cpu| = {err}")
        return f"max |cuda - cpu| = {err:.2e}"

    def conv():
        x = torch.randn(1, 3, 128, 128, generator=g)
        w = torch.randn(16, 3, 3, 3, generator=g)
        y = torch.nn.functional.conv2d(x.cuda(), w.cuda(), padding=1).cpu()
        err = float((y - torch.nn.functional.conv2d(x, w, padding=1)).abs().max())
        if not err < 1e-3:
            raise AssertionError(f"max |cuda - cpu| = {err}")
        return f"cudnn conv2d max |cuda - cpu| = {err:.2e}"

    def boxes(n):
        xy = torch.rand(n, 2, generator=g) * 500
        wh = torch.rand(n, 2, generator=g) * 100 + 1
        return torch.cat([xy, xy + wh], 1)

    def op_nms():
        b = boxes(300)
        s = torch.rand(300, generator=g)
        k_cpu = nms(b, s, 0.5)
        k_gpu = nms(b.cuda(), s.cuda(), 0.5).cpu()
        if not torch.equal(k_cpu, k_gpu):
            raise AssertionError(f"kept {len(k_gpu)} on cuda vs {len(k_cpu)} on cpu")
        return f"torchvision.ops.nms on cuda keeps the same {len(k_cpu)} of 300 boxes as the cpu"

    def op_roi():
        feat = torch.randn(1, 8, 64, 64, generator=g)
        rois = torch.cat([torch.zeros(20, 1), boxes(20) / 10], 1)
        r_cpu = roi_align(feat, rois, (7, 7), spatial_scale=1.0, sampling_ratio=2, aligned=True)
        r_gpu = roi_align(feat.cuda(), rois.cuda(), (7, 7), spatial_scale=1.0, sampling_ratio=2, aligned=True).cpu()
        err = float((r_cpu - r_gpu).abs().max())
        if not err < 1e-4:
            raise AssertionError(f"max |cuda - cpu| = {err}")
        return f"torchvision.ops.roi_align max |cuda - cpu| = {err:.2e}"

    ok = facts["arch_supported"]
    for name, fn in (("matmul", matmul), ("conv2d", conv), ("nms", op_nms), ("roi_align", op_roi)):
        ok = check(name, fn) and ok
    try:
        torch.cuda.synchronize()
    except Exception as exc:  # noqa: BLE001
        ok = False
        checks.append({"name": "synchronize", "ok": False, "detail": str(exc)[:600]})
    bad = [c for c in checks if not c["ok"]]
    reason = None if ok else "; ".join(f"{c['name']}: {c['detail']}" for c in bad)[:1200]
    return {"ok": bool(ok), "reason": reason, "checks": checks, "facts": facts}
