"""Camera initialisation for reconstruction (v0.5). Pure Python. No automatic environment reconstruction.

Modes (constraints.camera.mode):
    static  one camera for the whole clip (location / rotation or look_at / lens from the constraints)
    pan     the static camera rotated per frame from the v0.4 image-plane background motion, ASSUMING a pure rotation
            about the optical centre with the assumed focal length and distant background (`invert_pan`): the
            rotation (yaw about world Z, tilt about the camera's X) that moves the previous image centre by the
            measured (dx, dy). Small-angle form: d_yaw ~ atan(dx / fx) (background moving right -> camera turns
            left = +yaw), d_tilt ~ atan(dy / fy) (background moving down -> camera tilts up = +X).
            v0.4 displacement is image-plane motion, NOT metric translation: a dolly or zoom would be misread as a
            pan; the focal length scales every angle (a 2x longer lens halves the pan).
    keys    camera keyframes from the constraints (per source frame), linear in between.
Frames whose measurement is unreliable (`unknown`) use the mean of the neighbouring measured increments and are
flagged. A cut candidate stops the chain (flagged; the clip should be split).
"""
from __future__ import annotations

import math

from .projection import Camera, Raster, intrinsics, look_at_rotation, panned, project, ray

DEFAULT_TILT_DEG = 8.0


def base_camera(constraints: dict, raster: Raster) -> tuple[Camera, list[str]]:
    c = constraints["camera"]
    notes = []
    loc = tuple(c["location"]["value"])
    if c.get("rotation_deg"):
        rot = tuple(c["rotation_deg"]["value"])
    elif c.get("look_at"):
        rot = tuple(look_at_rotation(loc, c["look_at"]["value"]))
    else:
        rot = (90.0 - DEFAULT_TILT_DEG, 0.0, 0.0)
        notes.append(f"camera orientation assumed: looking along +Y, tilted {DEFAULT_TILT_DEG} deg down")
    cam = Camera(location=loc, rotation_deg=rot, lens=float(c["lens"]["value"]),
                 sensor_width=float(c["sensor_width"]["value"]), sensor_fit=c.get("sensor_fit", "AUTO"))
    return cam, notes


def _increments(observations: dict, use_tilt: bool):
    """Per analysed frame: (dx, dy, state) relative to the previous source frame."""
    out = {}
    for f in observations["frames"]:
        cam = f.get("camera") or {}
        if f["status"] != "analyzed" or f["frame"] == observations["frames"][0]["frame"]:
            continue
        st = cam.get("state")
        if st in ("moving", "static") and cam.get("background_motion_px") is not None:
            dx, dy = cam["background_motion_px"]
            out[f["frame"]] = (float(dx), float(dy) if use_tilt else 0.0, "measured", bool(cam.get("cut_candidate")))
        else:
            out[f["frame"]] = (None, None, "unknown", bool(cam.get("cut_candidate")))
    return out


def camera_track(constraints: dict, observations: dict, raster: Raster, frames: list[int]) -> dict:
    """{source frame: Camera} for every requested frame, with per-frame provenance and diagnostics."""
    cam0, notes = base_camera(constraints, raster)
    c = constraints["camera"]
    mode = c["mode"]
    per = {}
    status = {}
    first = min(frames)
    last = max(frames)
    diag = {"mode": mode, "notes": notes, "flags": []}
    if mode == "static":
        for f in range(first, last + 1):
            per[f] = cam0
            status[f] = "static (assumed)" if c["location"]["status"] != "confirmed" else "static"
    elif mode == "keys":
        keys = sorted(c["keys"], key=lambda k: k["frame"])
        state = {"location": list(cam0.location), "rotation_deg": list(cam0.rotation_deg), "lens": cam0.lens}
        pts = []
        for k in keys:
            for fld in ("location", "rotation_deg", "lens"):
                if fld in k:
                    state[fld] = k[fld]
            pts.append((k["frame"], dict(state)))
        for f in range(first, last + 1):
            if f <= pts[0][0]:
                s = pts[0][1]
            elif f >= pts[-1][0]:
                s = pts[-1][1]
            else:
                for (fa, sa), (fb, sb) in zip(pts, pts[1:]):
                    if fa <= f <= fb:
                        u = (f - fa) / (fb - fa)
                        s = {"location": [a + (b - a) * u for a, b in zip(sa["location"], sb["location"])],
                             "rotation_deg": [a + (b - a) * u for a, b in zip(sa["rotation_deg"], sb["rotation_deg"])],
                             "lens": sa["lens"] + (sb["lens"] - sa["lens"]) * u}
                        break
            per[f] = Camera(location=tuple(s["location"]), rotation_deg=tuple(s["rotation_deg"]), lens=s["lens"],
                            sensor_width=cam0.sensor_width, sensor_fit=cam0.sensor_fit)
            kf = next((k for k in keys if k["frame"] == f), None)
            status[f] = ("keyed" + (f" ({kf['note']})" if kf.get("note") else "")) if kf else "interpolated between keys"
    else:  # pan
        k = intrinsics(cam0, raster)
        inc = _increments(observations, c["pan"]["tilt"])
        measured = {f: v for f, v in inc.items() if v[2] == "measured"}
        yaw, tilt = 0.0, 0.0
        per[first] = cam0
        status[first] = "reference (assumed orientation)"
        steps = {}
        for f in range(first + 1, last + 1):
            v = inc.get(f)
            if v and v[3]:
                diag["flags"].append({"frame": f, "flag": "cut_candidate", "detail": "camera chain continues across a "
                                      "possible cut; split the clip if it is a real cut"})
            if v and v[2] == "measured":
                dx, dy = v[0], v[1]
                how = "measured"
            else:
                near = [measured[g] for g in (f - 1, f + 1, f - 2, f + 2) if g in measured]
                dx = sum(n[0] for n in near) / len(near) if near else 0.0
                dy = sum(n[1] for n in near) / len(near) if near else 0.0
                how = "interpolated (no reliable measurement)" if near else "assumed zero (no measurement)"
                diag["flags"].append({"frame": f, "flag": "camera_increment_" + ("interpolated" if near else "zero")})
            steps[f] = (dx, dy, how)
        n = max(1, int(c["pan"].get("smooth_frames", 1)))
        if n > 1:
            keys_ = sorted(steps)
            sm = {}
            for i, f in enumerate(keys_):
                win = keys_[max(0, i - n // 2): i + n // 2 + 1]
                sm[f] = (sum(steps[g][0] for g in win) / len(win), sum(steps[g][1] for g in win) / len(win),
                         steps[f][2])
            steps = sm
        residual = 0.0
        for f in range(first + 1, last + 1):
            per[f], dyaw, dtilt, err = invert_pan(per[f - 1], raster, steps[f][0], steps[f][1])
            residual = max(residual, err)
            yaw += dyaw
            tilt += dtilt
            status[f] = f"pan {steps[f][2]}"
        diag["pan_total_deg"] = round(yaw, 3)
        diag["tilt_total_deg"] = round(tilt, 3)
        diag["focal_px"] = round(k["fx"], 2)
        diag["inversion_max_residual_px"] = round(residual, 6)
        diag["sensitivity"] = ("pan/tilt angles scale with 1/focal length: the assumed lens "
                               f"{cam0.lens} mm gives {round(yaw, 2)} deg total; a 2x lens would give about half")
    unknown = sum(1 for s in status.values() if "interpolated (no" in s or "assumed zero" in s)
    diag["frames_without_measurement"] = unknown
    return {"cameras": per, "status": status, "diagnostics": diag, "base": cam0}


def invert_pan(prev: Camera, raster: Raster, dx: float, dy: float, *, iterations: int = 6):
    """The camera rotated about its optical centre (yaw about world Z, tilt about its own X) so that distant
    background seen at the previous image centre appears displaced by (dx, dy) pixels - the v0.4 measurement model.
    Newton iterations from the small-angle guess; returns (camera, d_yaw, d_tilt, residual px)."""
    k = intrinsics(prev, raster)
    o, d = ray(prev, raster, k["cx"], k["cy"], k)
    far = [o[i] + d[i] * 1e4 for i in range(3)]
    target = (k["cx"] + dx, k["cy"] + dy)

    def err(a, b):
        u, v, _ = project(panned(prev, a, b), raster, [far], k)[0]
        return u - target[0], v - target[1]
    a = math.degrees(math.atan(dx / k["fx"]))
    b = math.degrees(math.atan(dy / k["fy"]))
    e = err(a, b)
    for _ in range(iterations):
        if math.hypot(*e) < 1e-6:
            break
        h = 1e-4
        ea, eb = err(a + h, b), err(a, b + h)
        j = ((ea[0] - e[0]) / h, (eb[0] - e[0]) / h, (ea[1] - e[1]) / h, (eb[1] - e[1]) / h)
        det = j[0] * j[3] - j[1] * j[2]
        if abs(det) < 1e-12:
            break
        a -= (j[3] * e[0] - j[1] * e[1]) / det
        b -= (-j[2] * e[0] + j[0] * e[1]) / det
        e = err(a, b)
    return panned(prev, a, b), a, b, math.hypot(*e)


def sensitivity(objective, value: float, rel: float = 0.1) -> dict:
    """Relative cost change for +-rel of a camera parameter: < 2 % = underconstrained by the evidence."""
    c0 = objective(value)
    lo, hi = objective(value * (1 - rel)), objective(value * (1 + rel))
    change = (min(lo, hi) - c0) / max(abs(c0), 1e-9)
    return {"cost": round(c0, 4), "cost_minus": round(lo, 4), "cost_plus": round(hi, 4),
            "relative_change": round(change, 4), "underconstrained": change < 0.02}
