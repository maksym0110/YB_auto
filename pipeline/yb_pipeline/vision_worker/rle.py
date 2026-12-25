"""Binary mask run-length encoding `yb-rle-rowmajor/1` (numpy side; the pure-Python reader is observations.py).

{"format": "yb-rle-rowmajor/1", "size": [height, width], "counts": [n0, n1, n2, ...]}
Pixels are read row by row (row-major, y then x). Runs alternate background / foreground and always start with a
background run (possibly 0). The sum of the counts is height * width. Fingerprint: SHA-256 of the canonical JSON.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

FORMAT = "yb-rle-rowmajor/1"


def encode(mask) -> dict:
    flat = np.asarray(mask, dtype=bool).reshape(-1)
    h, w = np.asarray(mask).shape
    if flat.size == 0:
        return {"format": FORMAT, "size": [h, w], "counts": [0]}
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    bounds = np.concatenate(([0], change, [flat.size]))
    runs = np.diff(bounds).tolist()
    if flat[0]:
        runs = [0] + runs
    return {"format": FORMAT, "size": [int(h), int(w)], "counts": [int(r) for r in runs]}


def decode(rle: dict):
    h, w = rle["size"]
    counts = np.asarray(rle["counts"], dtype=np.int64)
    values = np.zeros(len(counts), dtype=bool)
    values[1::2] = True
    flat = np.repeat(values, counts)
    if flat.size != h * w:
        raise ValueError("RLE counts do not cover the mask")
    return flat.reshape(h, w)


def canonical(rle: dict) -> str:
    return json.dumps(rle, sort_keys=True, separators=(",", ":"))


def fingerprint(rle: dict) -> str:
    return hashlib.sha256(canonical(rle).encode("ascii")).hexdigest()
