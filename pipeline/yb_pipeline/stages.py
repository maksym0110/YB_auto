"""Production stages not implemented yet (animate, review). They are registered so the CLI and state model have a
fixed place for them: running one exits with code 3 and changes nothing. render, pack and qc moved to production.py
in v0.2; build (scene construction from a scene plan) is builder.py in v0.3."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StageCommand:
    name: str
    summary: str
    requires_stage: str
    produces_stage: str
    interfaces: str


FUTURE_COMMANDS = (
    StageCommand("animate", "Animate characters and camera to match the source", "built", "animated",
                 "requirements pending"),
    StageCommand("review", "Record a reviewer's decision (approval only from a named reviewer)", "animated",
                 "reviewed", "state.review; validate_state refuses 'approved' without a reviewer"),
)
# Implemented in v0.2 (yb_pipeline/production.py): scene import, render, actors, pack, qc, release.
IMPLEMENTED_V02 = ("scene", "render", "actors", "pack", "qc", "release")
# Implemented in v0.3 (yb_pipeline/builder.py): build, scene inspect | model-spec | validate-plan | export-plan.
IMPLEMENTED_V03 = ("build", "scene inspect", "scene model-spec", "scene validate-plan", "scene export-plan")
# Implemented in v0.4 (yb_pipeline/vision.py): video observations.
IMPLEMENTED_V04 = ("vision doctor", "vision analyze", "vision inspect", "vision preview")
# Implemented in v0.5 (yb_pipeline/reconstruct.py): constrained 3D reconstruction -> scene plan.
IMPLEMENTED_V05 = ("reconstruct initialize", "reconstruct fit", "reconstruct inspect", "reconstruct preview",
                   "reconstruct export-plan")
FUTURE_BY_NAME = {c.name: c for c in FUTURE_COMMANDS}
