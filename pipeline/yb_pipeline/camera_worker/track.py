"""Long-lived background tracks over one shot (v0.7 R5-B). numpy only, deterministic.

`ShotTracker.add(frame, rgb, exclude)` is called once per source frame of ONE shot, in order; nothing is carried
between shots. `exclude` (bool, source size) marks pixels that are not static background: people (their masks or
boxes, enlarged by a margin) and black bars. A track ends when it is lost, fails the forward-backward or appearance
check, or enters an excluded region; new corners are added in empty grid cells of the valid region on every frame.
Re-acquisition: when fewer than `min_live` tracks survive a step (the background is covered, e.g. by a person close
to the camera), the last frame that still had enough tracks is kept as an anchor; on each later frame (up to
`max_gap` frames) its points are tracked from the anchor directly (same forward-backward checks), and the points
found again continue their old tracks after the gap. The gap frames have no observation of those tracks.

Output (`result()`): tracks with their frames and source-pixel positions, the reason each one ended, and per frame
the number of live tracks and how many were started, kept and dropped (by reason).
"""
from __future__ import annotations

import numpy as np

import klt


class ShotTracker:
    def __init__(self, width: int, height: int, *, factor: int = 2, levels: int = 4, half: int = 7, cell: int = 16,
                 fb_max: float = 0.5, ncc_min: float = 0.8, border: int = 10, target: int = 400,
                 min_live: int = 24, max_gap: int = 48):
        self.w, self.h, self.factor = width, height, factor
        self.levels, self.half, self.cell = levels, half, cell
        self.fb_max, self.ncc_min, self.border, self.target = fb_max, ncc_min, border, target
        self.prev = None
        self.prev_frame = None
        self.ids = np.zeros(0, dtype=np.int64)
        self.pts = np.zeros((0, 2))
        self.next_id = 0
        self.tracks = {}            # id -> {"obs": [[frame, x, y], ...], "fb": [...], "end": reason}
        self.per_frame = []
        self.min_live, self.max_gap = min_live, max_gap
        self.anchor = None          # (frame, Frame, ids, pts) of the last frame with enough tracks

    def _valid(self, exclude_small):
        v = ~exclude_small
        b = max(self.border, self.half + 2)
        v[:b, :] = False
        v[-b:, :] = False
        v[:, :b] = False
        v[:, -b:] = False
        return v

    def add(self, frame: int, rgb, exclude):
        img = klt.normalise(klt.reduce(klt.gray(rgb), self.factor))
        cur = klt.Frame(img, self.levels)
        ex = klt.reduce_mask(exclude, self.factor)[:img.shape[0], :img.shape[1]]
        valid = self._valid(ex)
        stats = {"frame": frame, "tracked": 0, "started": 0, "ended": {}}
        if self.prev is not None and len(self.pts):
            if frame != self.prev_frame + 1:
                raise ValueError("frames of a shot must be consecutive")
            new, keep, fb, ncc, reason = klt.track_pair(self.prev, cur, self.pts, half=self.half, fb_max=self.fb_max,
                                                        ncc_min=self.ncc_min)
            ix = np.clip(np.round(new[:, 0]).astype(int), 0, img.shape[1] - 1)
            iy = np.clip(np.round(new[:, 1]).astype(int), 0, img.shape[0] - 1)
            entered = keep & ~valid[iy, ix]
            reason[entered] = "excluded_region"
            keep &= ~entered
            if keep.sum() < self.min_live and len(self.ids) >= self.min_live and self.anchor is None:
                self.anchor = (self.prev_frame, self.prev, self.ids.copy(), self.pts.copy())
            for k, tid in enumerate(self.ids):
                t = self.tracks[int(tid)]
                if keep[k]:
                    t["obs"].append([frame] + [float(v) for v in klt.to_source(new[k], self.factor)])
                    t["fb"].append(float(fb[k]) * self.factor)
                else:
                    t["end"] = str(reason[k])
                    stats["ended"][str(reason[k])] = stats["ended"].get(str(reason[k]), 0) + 1
            self.ids, self.pts = self.ids[keep], new[keep]
            stats["tracked"] = int(keep.sum())
        if self.anchor is not None and frame - self.anchor[0] > 1:
            af, aframe, aids, apts = self.anchor
            live = set(int(i) for i in self.ids)
            sel = np.array([int(i) not in live for i in aids], bool)
            if sel.any():
                new, keep, fb, ncc, reason = klt.track_pair(aframe, cur, apts[sel], half=self.half,
                                                            fb_max=self.fb_max, ncc_min=self.ncc_min)
                ix = np.clip(np.round(new[:, 0]).astype(int), 0, img.shape[1] - 1)
                iy = np.clip(np.round(new[:, 1]).astype(int), 0, img.shape[0] - 1)
                keep &= valid[iy, ix]
                if keep.sum() >= max(8, self.min_live // 3):
                    back = aids[sel][keep]
                    for tid, p, e in zip(back, new[keep], fb[keep]):
                        t = self.tracks[int(tid)]
                        t["obs"].append([frame] + [float(v) for v in klt.to_source(p, self.factor)])
                        t["fb"].append(float(e) * self.factor)
                        t["end"] = None
                        t["reacquired"] = t.get("reacquired", 0) + 1
                    self.ids = np.concatenate([self.ids, back])
                    self.pts = np.concatenate([self.pts, new[keep]])
                    stats["reacquired"] = int(keep.sum())
                    self.anchor = None
            if self.anchor is not None and frame - self.anchor[0] >= self.max_gap:
                self.anchor = None
        # new corners in empty cells
        occ = {(int(y) // self.cell, int(x) // self.cell) for x, y in self.pts}
        if len(self.pts) < self.target:
            c = klt.corners(img, valid, cell=self.cell, occupied=occ, max_n=self.target - len(self.pts))
            if len(c):
                nid = np.arange(self.next_id, self.next_id + len(c))
                self.next_id += len(c)
                for tid, p in zip(nid, c):
                    self.tracks[int(tid)] = {"obs": [[frame] + [float(v) for v in klt.to_source(p, self.factor)]],
                                             "fb": [0.0], "end": None}
                self.ids = np.concatenate([self.ids, nid])
                self.pts = np.concatenate([self.pts, c])
                stats["started"] = len(c)
        stats["live"] = int(len(self.ids))
        self.per_frame.append(stats)
        self.prev, self.prev_frame = cur, frame

    def result(self, min_length: int = 2) -> dict:
        tracks = []
        for tid, t in sorted(self.tracks.items()):
            if len(t["obs"]) < min_length:
                continue
            tracks.append({"id": tid, "obs": [[int(f), round(x, 3), round(y, 3)] for f, x, y in t["obs"]],
                           "fb_median_px": round(float(np.median(t["fb"][1:])) if len(t["fb"]) > 1 else 0.0, 4),
                           "reacquired": int(t.get("reacquired", 0)), "end": t["end"] or "shot_end"})
        return {"tracks": tracks, "per_frame": self.per_frame,
                "settings": {"factor": self.factor, "levels": self.levels, "window": 2 * self.half + 1,
                             "cell": self.cell, "fb_max_px": self.fb_max * self.factor, "ncc_min": self.ncc_min,
                             "border": self.border, "target": self.target, "min_live": self.min_live,
                             "max_gap": self.max_gap}}
