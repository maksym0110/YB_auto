"""Outline of the posed model from the character's real geometry (v0.7 R4). Pure Python, no Blender.

`silhouette.model_grid` and `posefit.FrameProblem.extent` draw and measure every part as its bounding box. For the
character model 基础L2.blend that outline is larger than the rendered figure, almost all of it at the head: the box of
the sphere-like head mesh has 1.3 to 2.2 times the projected area of the mesh, and the arms are a few percent
narrower than their boxes (numbers and cases: docs, v0.7 R4 report, outline part). The functions here do the same
work from the points of each part's convex hull (`kinematics.Model.hull`: the hull sidecar of the spec,
`specs/base-model-hull-*.json`, or `hull_vertices` in the spec itself), so that what the optimiser compares with a
mask or a box is the shape Blender renders. `kinematics.hull_source(spec)` says which points a spec gives.

Every function takes `geometry`:
    "hull"  the part's outline points (`Model.hull`): the corners of the real mesh, the head as 98 support points of
            its mesh. A model whose spec has no outline points (the old rigid template, a spec without a sidecar)
            has the box corners there, so "hull" then equals "bbox".
    "bbox"  the eight corners of the part's bounding box (`Model.box_corners`): the solver before R4.
`model_grid(problem, x, factor, geometry=g)` returns exactly the cells of `silhouette.model_grid(problem, x, factor)`
and `problem_extent(problem, world, geometry=g)` exactly `FrameProblem.extent(world)` for a problem whose solver
setting `outline_geometry` is g: the same points, the same calls in the same order, the same filler.

Conventions are those of silhouette.py and projection.py: image points are (u, v) in pixels, origin top-left, pixel i
spans [i, i + 1); a grid cell (row, col) of `factor` x `factor` pixels is covered when its centre lies inside a
part's projected convex polygon; a part with any outline point at or behind the camera plane is not drawn; cells
outside the frame do not exist; parts in `hidden` are not drawn. Every L2 part is convex (measured), so the hull of
its projected points is its silhouette, and the figure is the union over its parts. Against Blender's ID render at
full resolution the polygon filler and Blender's rasteriser agree without a half-pixel shift.

`project` is a function world point -> (u, v, depth) with depth <= 0 for a point behind the camera:
`FrameProblem.project`, or `projector(cam, raster)` where there is no frame problem.
"""
from __future__ import annotations

from .basemodel import PARTS
from .kinematics import apply, inverse
from .projection import camera_transform, intrinsics, project_camera_space
from .silhouette import _fill_polygon, _hull

GEOMETRIES = ("hull", "bbox")
FEET = ("left_shin", "right_shin")


def _check(geometry: str) -> None:
    if geometry not in GEOMETRIES:
        raise ValueError(f"geometry must be one of {GEOMETRIES}, not {geometry!r}")


# ---------------------------------------------------------------- points

def part_points(model, part: str, geometry: str = "hull") -> list:
    """The part's outline points in its own canonical frame (metres at the model's scale): what a fast evaluation
    transforms once per pose. "bbox": the eight box corners in the order of `Model.box_corners`."""
    _check(geometry)
    if geometry == "hull":
        return list(model.hull[part])
    lo, hi = model.bbox[part]
    return [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]


def world_points(model, world: dict, part: str, geometry: str = "hull") -> list:
    """World positions of the part's outline points for the part transforms `world` (`Model.world_transforms`)."""
    _check(geometry)
    return model.hull_points(world, part) if geometry == "hull" else model.box_corners(world, part)


def projector(cam, raster):
    """World point -> (u, v, depth), the same rule as `FrameProblem.project`: a point at or behind the camera plane
    is projected as if 1 mm in front of it and gets depth -1."""
    k = intrinsics(cam, raster)
    inv = inverse(camera_transform(cam))

    def project(p):
        pc = apply(inv, p)
        r = project_camera_space(pc, k)
        if r is None:
            d = 1e-3
            return (k["cx"] + k["fx"] * pc[0] / d, k["cy"] - k["fy"] * pc[1] / d, -1.0)
        return r
    return project


# ---------------------------------------------------------------- silhouette

def fill_projected(projected, width: int, height: int, factor: int, cells: set | None = None) -> set:
    """Grid cells covered by convex parts given as lists of projected points (u, v, depth): each list is one part,
    drawn as the convex hull of its points; a list holding a point with depth <= 0 is not drawn. Adds to `cells`
    when given. For a solver that already holds the projected points of a pose."""
    cells = set() if cells is None else cells
    gw, gh = width // factor, height // factor
    for pts in projected:
        if pts and all(p[2] > 0 for p in pts):
            _fill_polygon(_hull([(p[0], p[1]) for p in pts]), factor, gw, gh, cells)
    return cells


def grid_cells(model, world: dict, project, width: int, height: int, factor: int, *, hidden=(),
               geometry: str = "hull") -> set:
    """Set of (row, col) grid cells covered by the posed model: `model` with the part transforms `world`, seen
    through `project`, on a frame of `width` x `height` pixels in cells of `factor` pixels."""
    _check(geometry)
    gw, gh = width // factor, height // factor
    points = model.hull_points if geometry == "hull" else model.box_corners
    cells: set = set()
    for p in PARTS:
        if p in hidden:
            continue
        pts = []
        for c in points(world, p):
            u, v, d = project(c)
            if d <= 0:
                pts = []
                break
            pts.append((u, v))
        if pts:
            _fill_polygon(_hull(pts), factor, gw, gh, cells)
    return cells


def model_grid(problem, x, factor: int, *, hidden=(), geometry: str = "hull") -> set:
    """Cells covered by the posed model of a `posefit.FrameProblem` at the parameter vector `x`: the signature of
    `silhouette.model_grid` plus `geometry` (which here is the argument, not the problem's solver setting)."""
    return grid_cells(problem.model, problem.world(x), problem.project, problem.raster.width, problem.raster.height,
                      factor, hidden=hidden, geometry=geometry)


def visible(front_to_back) -> list:
    """Visible region of each figure when whole figures cover each other in a known order: for cell sets listed
    from the nearest figure to the furthest, each set without the cells of the sets before it."""
    out, covered = [], set()
    for cells in front_to_back:
        out.append(cells - covered)
        covered |= cells
    return out


# ---------------------------------------------------------------- extent and floor

def extent(model, world: dict, project, parts, *, geometry: str = "hull") -> tuple:
    """(min u, min v, max u, max v) over the projected outline points of `parts`, in pixels. As in
    `FrameProblem.extent` nothing is clipped to the frame and a point behind the camera is not left out (it is
    projected by the rule of `project`). ValueError when `parts` is empty."""
    _check(geometry)
    points = model.hull_points if geometry == "hull" else model.box_corners
    us, vs = [], []
    for p in parts:
        for c in points(world, p):
            u, v, d = project(c)
            us.append(u)
            vs.append(v)
    return min(us), min(vs), max(us), max(vs)


def problem_extent(problem, world: dict, *, geometry: str = "hull") -> tuple:
    """`FrameProblem.extent(world)` for the chosen geometry: the extent of the problem's `box_parts`."""
    return extent(problem.model, world, problem.project, problem.box_parts, geometry=geometry)


def extent_projected(projected) -> tuple:
    """(min u, min v, max u, max v) of lists of already projected points (u, v[, depth]): for a solver that holds
    the projected points of a pose. ValueError when there is no point."""
    us = [p[0] for pts in projected for p in pts]
    vs = [p[1] for pts in projected for p in pts]
    return min(us), min(vs), max(us), max(vs)


def lowest_point(model, world: dict, *, parts=FEET, geometry: str = "hull") -> float:
    """Lowest world z of the outline points of `parts` (default: both shins). With "bbox" this is
    `Model.lowest_point`; with "hull" it is the lowest point of the real shin meshes."""
    _check(geometry)
    points = model.hull_points if geometry == "hull" else model.box_corners
    return min(min(c[2] for c in points(world, p)) for p in parts)
