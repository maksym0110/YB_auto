"""(v0.6.1) Orientation (root yaw) hypothesis search: pure helpers, no solver state.

The first key frame of a character is fitted from several evenly spaced headings. v0.5/v0.6 ("legacy") kept the
two cheapest COARSE fits (root and torso only) and compared those two for ambiguity, so a basin whose coarse cost
was slightly worse was never fully optimised, and two starts that converged to the same heading could be reported
as competing solutions. Here (docs/RECONSTRUCTION_SPEC.md §14.1):

1. every start gets a coarse fit;
2. the CONVERGED coarse yaws are clustered into solution basins by circular distance (`basin_deg`);
3. a bounded number of distinct basins is fully optimised: always the best `finalists` by coarse cost, plus any
   basin whose coarse cost is within `coarse_ratio` x the best, never more than `max_finalists`;
4. the fully optimised results are clustered AGAIN (two finalists may still converge together);
5. ambiguity is judged after convergence, between DISTINCT final basins only: second-best / best cost below
   `ambiguity_ratio` = ambiguous. Alternatives are kept (yaw, costs) so they can be reviewed or refitted.
"""
from __future__ import annotations


def circ(a: float, b: float) -> float:
    """Circular distance of two headings in degrees, 0..180."""
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def wrap(a: float) -> float:
    """Heading in (-180, 180]."""
    a = ((a + 180.0) % 360.0) - 180.0
    return 180.0 if a == -180.0 else a


def start_headings(base: float, n: int, first: list | None = None) -> list:
    """`n` evenly spaced headings starting at `base` (deg); headings in `first` (e.g. the shoulder-order guess) are
    tried first. Duplicates (within 1 deg) are dropped."""
    n = max(1, int(n))
    out = []
    for y in list(first or []) + [base + 360.0 * i / n for i in range(n)]:
        if all(circ(y, z) > 1.0 for z in out):
            out.append(y)
    return out


def cluster(items: list, *, yaw, cost, tol: float) -> list:
    """Greedy clustering by circular distance of the converged yaw, cheapest first. Returns a list of basins:
    {"yaw": representative yaw, "cost": best cost, "members": [items...]} sorted by cost."""
    basins = []
    for it in sorted(items, key=cost):
        y = yaw(it)
        for b in basins:
            if circ(y, b["yaw"]) < tol:
                b["members"].append(it)
                break
        else:
            basins.append({"yaw": y, "cost": cost(it), "members": [it]})
    return basins


def finalists(basins: list, *, n: int, coarse_ratio: float, max_n: int) -> list:
    """Basins (sorted by coarse cost) that are fully optimised: the best `n`, plus any within `coarse_ratio` x the
    best coarse cost, at most `max_n`."""
    if not basins:
        return []
    best = max(basins[0]["cost"], 1e-12)
    out = [b for i, b in enumerate(basins) if i < n or b["cost"] <= coarse_ratio * best]
    return out[:max(1, max_n)]


def ambiguity(final_basins: list, ratio_threshold: float) -> dict:
    """Judged after convergence between distinct final basins (sorted by cost)."""
    if len(final_basins) < 2:
        return {"ambiguous": False, "second_best_ratio": None, "distinct_solutions": len(final_basins)}
    r = final_basins[1]["cost"] / max(final_basins[0]["cost"], 1e-12)
    return {"ambiguous": r < ratio_threshold, "second_best_ratio": round(r, 3),
            "distinct_solutions": len(final_basins)}
