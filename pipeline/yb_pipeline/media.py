"""Video metadata (FFprobe), black-bar detection and reference-frame extraction (FFmpeg).

Frame indices are 0-based positions in the source clip, the same basis as meta.json `source_frames_0based`.
Extraction uses `-fps_mode passthrough` (FFmpeg 5.1+); the removed `-vsync` option is never used.
"""
from __future__ import annotations

import json
import re
from fractions import Fraction
from pathlib import Path

from .errors import ToolError, ValidationError
from .proc import run_tool

CROP_RE = re.compile(r"crop=(\d+):(\d+):(\d+):(\d+)")
VERSION_RE = re.compile(r"version\s+n?(\d+)\.(\d+)")


def tool_version(exe: Path, *, timeout: float = 60, runner=None) -> str:
    run = run_tool([exe, "-version"], timeout=timeout, runner=runner)
    return (run.stdout or run.stderr).splitlines()[0].strip() if (run.stdout or run.stderr) else "unknown"


def version_tuple(version_line: str) -> tuple[int, int] | None:
    m = VERSION_RE.search(version_line or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


# ---------------------------------------------------------------- probing

def probe(ffprobe: Path, path: Path, *, count_frames: bool, timeout: float, runner=None) -> dict:
    argv = [ffprobe, "-v", "error", "-hide_banner", "-of", "json", "-show_format", "-show_streams"]
    if count_frames:
        argv.append("-count_frames")
    argv.append(path)
    run = run_tool(argv, timeout=timeout, runner=runner)
    try:
        data = json.loads(run.stdout)
    except ValueError:
        raise ToolError("ffprobe did not return JSON", detail={"stdout_tail": run.stdout[-500:]}) from None
    if not isinstance(data, dict):
        raise ToolError("ffprobe returned unexpected JSON")
    return data


def _fraction(text) -> Fraction | None:
    try:
        value = Fraction(str(text))
    except (ValueError, ZeroDivisionError):
        return None
    return value if value > 0 else None


def _ratio(text) -> Fraction | None:
    if not isinstance(text, str) or ":" not in text:
        return None
    a, _, b = text.partition(":")
    try:
        a, b = int(a), int(b)
    except ValueError:
        return None
    return Fraction(a, b) if a > 0 and b > 0 else None


def _float(value) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if result == result else None  # NaN -> None


def _int(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


HASH_RE = re.compile(r"SHA256=([0-9a-f]{64})")


def video_packet_sha256(ffmpeg: Path, path: Path, *, timeout: float, runner=None) -> str:
    """SHA-256 over the first video stream's encoded packets (no decoding, container ignored). The kit remuxes a
    supplied white model with `-c:v copy`, so the packaged video has the same packet hash as our render."""
    run = run_tool([ffmpeg, "-hide_banner", "-nostdin", "-v", "error", "-i", path, "-map", "0:v:0", "-c", "copy",
                    "-f", "hash", "-hash", "sha256", "-"], timeout=timeout, runner=runner)
    m = HASH_RE.search(run.stdout)
    if not m:
        raise ToolError(f"ffmpeg gave no packet hash for {path}")
    return m.group(1)


def encode_white_command(ffmpeg: Path, frames_dir: Path, output: Path, *, fps: Fraction, frame_start: int,
                         frames: int, sar: Fraction) -> list:
    """The packing kit's own white-model encode (white-model-reference-pack/scripts/run.py, step 06), unchanged:
    PNG sequence -> H.264 CRF 18, yuv420p, constant rate, the source's SAR, `-n` (never overwrite)."""
    return [ffmpeg, "-v", "error", "-nostdin", "-threads", "1", "-framerate", str(fps),
            "-start_number", str(frame_start), "-i", Path(frames_dir) / "frame-%04d.png",
            "-frames:v", str(frames), "-c:v", "libx264", "-threads", "1", "-crf", "18",
            "-vf", f"setsar={sar.numerator}/{sar.denominator}", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", "-n", output]


def source_match(expected: dict, actual: dict) -> dict:
    """Compare two `summarize()['video']` records on what the kit and QC require to be identical."""
    def sar(v):
        return _ratio(v.get("sample_aspect_ratio")) or Fraction(1)
    checks = {
        "width": (expected.get("width"), actual.get("width")),
        "height": (expected.get("height"), actual.get("height")),
        "frame_count": (expected.get("frame_count"), actual.get("frame_count")),
        "fps_fraction": (expected.get("fps_fraction"), actual.get("fps_fraction")),
        "sample_aspect_ratio": (str(sar(expected)), str(sar(actual))),
        "constant_frame_rate": (True, actual.get("constant_frame_rate")),
    }
    result = {k: {"expected": e, "actual": a, "ok": e == a} for k, (e, a) in checks.items()}
    return {"ok": all(c["ok"] for c in result.values()), "checks": result}


def summarize(data: dict) -> dict:
    """Normalise ffprobe JSON into the values the task state records."""
    streams = data.get("streams") or []
    videos = [s for s in streams if s.get("codec_type") == "video"
              and not (s.get("disposition") or {}).get("attached_pic")]
    if not videos:
        raise ValidationError("The source file has no video stream")
    v = videos[0]
    fmt = data.get("format") or {}
    r_rate, avg_rate = _fraction(v.get("r_frame_rate")), _fraction(v.get("avg_frame_rate"))
    fps = avg_rate or r_rate
    duration = _float(v.get("duration")) or _float(fmt.get("duration"))
    nb_read, nb_container = _int(v.get("nb_read_frames")), _int(v.get("nb_frames"))
    if nb_read:
        frames, method = nb_read, "decoded"
    elif nb_container:
        frames, method = nb_container, "container"
    elif duration and fps:
        frames, method = round(duration * fps), "estimated"
    else:
        frames, method = None, "unknown"
    sar = _ratio(v.get("sample_aspect_ratio"))
    video = {
        "codec": v.get("codec_name"), "profile": v.get("profile"), "pix_fmt": v.get("pix_fmt"),
        "width": _int(v.get("width")), "height": _int(v.get("height")),
        "sample_aspect_ratio": v.get("sample_aspect_ratio"), "sar_declared": sar is not None,
        "sar_is_square": sar is None or sar == 1,
        "display_aspect_ratio": v.get("display_aspect_ratio"),
        "fps": round(float(fps), 6) if fps else None,
        "fps_fraction": f"{fps.numerator}/{fps.denominator}" if fps else None,
        "r_frame_rate": v.get("r_frame_rate"), "avg_frame_rate": v.get("avg_frame_rate"),
        "constant_frame_rate": bool(r_rate and avg_rate and r_rate == avg_rate),
        "frame_count": frames, "frame_count_method": method, "container_frame_count": nb_container,
        "duration_s": duration, "bit_rate": _int(v.get("bit_rate")),
        "stream_index": v.get("index"), "video_stream_count": len(videos),
    }
    audio_streams = [{
        "index": s.get("index"), "codec": s.get("codec_name"), "sample_rate": _int(s.get("sample_rate")),
        "channels": _int(s.get("channels")), "channel_layout": s.get("channel_layout"),
        "bit_rate": _int(s.get("bit_rate")), "duration_s": _float(s.get("duration")),
    } for s in streams if s.get("codec_type") == "audio"]
    container = {"format_name": fmt.get("format_name"), "duration_s": _float(fmt.get("duration")),
                 "size": _int(fmt.get("size")), "bit_rate": _int(fmt.get("bit_rate"))}
    return {"video": video, "audio": {"present": bool(audio_streams), "streams": audio_streams},
            "container": container}


def detect_black_bars(ffmpeg: Path, path: Path, *, width: int, height: int, timeout: float, runner=None) -> dict:
    argv = [ffmpeg, "-hide_banner", "-nostdin", "-i", path, "-map", "0:v:0",
            "-vf", "cropdetect=limit=16:round=2:reset=0", "-an", "-f", "null", "-"]
    run = run_tool(argv, timeout=timeout, runner=runner)
    matches = CROP_RE.findall(run.stderr)
    if not matches:
        raise ToolError("ffmpeg cropdetect reported no crop values")
    w, h, x, y = map(int, matches[-1])
    return {"method": "ffmpeg cropdetect limit=16 round=2 reset=0 (whole clip)",
            "content": {"width": w, "height": h, "x": x, "y": y},
            "bars": {"left": x, "right": width - w - x, "top": y, "bottom": height - h - y},
            "full_frame": (w, h, x, y) == (width, height, 0, 0)}


def preflight_warnings(summary: dict, black_bars: dict | None = None) -> list[dict]:
    """Facts about the source that matter to the official QC (rule ids from docs/QC_REQUIREMENTS.md)."""
    v, notes = summary["video"], []

    def note(code, rule, message):
        notes.append({"code": code, "qc_rule": rule, "message": message})

    if not v["constant_frame_rate"]:
        note("variable_frame_rate", "vfr", f"r_frame_rate {v['r_frame_rate']} differs from avg_frame_rate "
                                           f"{v['avg_frame_rate']}")
    if not v["sar_is_square"]:
        note("non_square_pixels", "footage_stretched", f"sample aspect ratio is {v['sample_aspect_ratio']}")
    if not summary["audio"]["present"]:
        note("no_audio", "no_audio", "the source has no audio stream")
    if (v["frame_count_method"] == "decoded" and v["container_frame_count"]
            and v["container_frame_count"] != v["frame_count"]):
        note("frame_count_disagrees", "frames_mismatch",
             f"container says {v['container_frame_count']} frames, decoding found {v['frame_count']}")
    if v["width"] and v["height"] and (v["width"] % 2 or v["height"] % 2):
        note("odd_dimensions", None, f"{v['width']}x{v['height']} cannot be encoded as yuv420p by the kit")
    if v["video_stream_count"] > 1:
        note("several_video_streams", None, "only the first video stream is used")
    if black_bars and not black_bars["full_frame"]:
        note("black_bars", "mapping_undeclared",
             f"picture content is {black_bars['content']}; bars {black_bars['bars']} must be declared "
             f"(letterbox/padding) and matched by the white model")
    return notes


# ---------------------------------------------------------------- frame extraction

def plan_frames(mode: str, total: int, *, every_n: int = 10, count: int = 12,
                frames: list[int] | None = None) -> list[int]:
    if not isinstance(total, int) or total < 1:
        raise ValidationError("The source frame count is unknown; run analyze first")
    if mode == "every_n":
        if every_n < 1:
            raise ValidationError("every_n must be at least 1")
        return list(range(0, total, every_n))
    if mode == "count":
        if count < 1:
            raise ValidationError("count must be at least 1")
        if count >= total:
            return list(range(total))
        if count == 1:
            return [0]
        return sorted({round(i * (total - 1) / (count - 1)) for i in range(count)})
    if mode == "list":
        if not frames:
            raise ValidationError("mode 'list' needs frame indices (--frames)")
        bad = [f for f in frames if not isinstance(f, int) or f < 0 or f >= total]
        if bad:
            raise ValidationError(f"Frame indices out of range 0..{total - 1}: {bad}")
        return sorted(set(frames))
    raise ValidationError(f"Unknown extraction mode {mode!r}")


def extract_command(ffmpeg: Path, source: Path, pattern: Path, indices: list[int], *, mode: str,
                    every_n: int, fmt: str, width: int, jpeg_quality: int) -> list[str]:
    if mode == "every_n":
        expr = f"not(mod(n\\,{every_n}))"
    else:
        expr = "+".join(f"eq(n\\,{i})" for i in indices)
    vf = f"select='{expr}'"
    if width:
        vf += f",scale={width}:-2:flags=lanczos"
    argv = [str(ffmpeg), "-hide_banner", "-nostdin", "-v", "error", "-n", "-i", str(source), "-map", "0:v:0",
            "-vf", vf, "-fps_mode", "passthrough", "-frames:v", str(len(indices)), "-start_number", "0"]
    if fmt == "jpg":
        argv += ["-q:v", str(jpeg_quality)]
    argv.append(str(pattern))
    return argv
