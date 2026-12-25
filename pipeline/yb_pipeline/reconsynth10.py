"""(v0.8 R4B) Synthetic scenes for hands on the own body and for the inspector: every contact is known, the seen person has human arms and a human face
(reconsynth9.person), nothing is taken from a real task.

    SCENES     name -> scene for reconsynth41.generate(name, spec, scene=SCENES[name](), ...)
    TRUTH      name -> [(person index, side, first, last frame, part)] of the real contacts; [] = there is none"""
from __future__ import annotations

from . import reconsynth4 as S4
from . import reconsynth8 as S8
from . import reconsynth9 as S9

HANG = S8.HANG
BELLY = ((0.17, -0.29, -0.04), (-0.21, -0.03, 0.13))               # the wrist about 5 cm in front of the belly
CHEEK = ((0.09, -0.20, 0.20), (-0.10, 0.26, -0.03))                # the hand goes up to the side of the face
FOLD_L, FOLD_R = ((0.07, -0.24, 0.17), (-0.94, -0.02, 0.10)), ((0.08, -0.10, 0.21), (-0.94, 0.05, 0.08))      # reconsynth8.CROSSED
TABLE = ((0.16, -0.22, 0.12), (0.10, -0.06, 0.95))                 # the hand lies on something in front of and beside the body


def two_arms(left=None, right=None):
    """Each arm along its own (frame, arm) points; without points it hangs."""
    mirror = lambda pts: S9.reach_path(*pts)
    l, r = mirror(left) if left else None, mirror(right) if right else None

    def fn(f):
        out = S8._a()
        if r:
            out.update({k: v for k, v in r(f).items() if k.startswith("right_")})
        if l:                                                        # reach_path moves the right arm: the same angles on the left side
            out.update({k.replace("right_", "left_"): v * (1 if k.endswith(".x") else -1) for k, v in l(f).items() if k.startswith("right_")})
        return out
    return fn


def there_and_back(arm, a=6, b=14, c=32, d=40, end=47):
    return ((0, HANG), (a, HANG), (b, arm), (c, arm), (d, HANG), (end, HANG))


def pair(first, second, dx=0.95, n=48, cam=None):
    """Two people side by side, each with an own movement (scene functions)."""
    one, two = first(), second()

    def persons(model_for):
        a, b = one["persons"](model_for)[0], two["persons"](model_for)[0]
        for p, s in ((a, -dx / 2), (b, dx / 2)):
            p["x"] = [[x[0] + s, *x[1:]] for x in p["x"]]
        return [a, b]
    return {**one, "persons": persons, "frames": n}


SCENES = {
    "chest": lambda: S9.scene(S9.turn(20.0, arms=two_arms(right=there_and_back(S9.ON_CHEST))), seed=41, n=48),
    "abdomen": lambda: S9.scene(S9.turn(15.0, arms=two_arms(right=there_and_back(BELLY))), seed=42, n=48),
    "near_face": lambda: S9.scene(S9.turn(10.0, arms=two_arms(right=there_and_back(CHEEK))), seed=43, n=48),
    "folded_arms": lambda: S9.scene(S9.turn(10.0, arms=two_arms(right=there_and_back(FOLD_R), left=there_and_back(FOLD_L, 3, 11, 35, 43))), seed=44, n=48),
    "passing": lambda: S9.SCENES["hand_passes_chest"](),
    "in_front": lambda: S9.scene(S9.turn(10.0, arms=two_arms(right=there_and_back(S9.IN_FRONT))), seed=46, n=48),
    "on_object": lambda: S9.scene(S9.turn(10.0, arms=two_arms(right=there_and_back(TABLE))), seed=47, n=48),
    "two_people": lambda: pair(lambda: S9.scene(S9.turn(15.0, arms=two_arms(right=there_and_back(S9.ON_CHEST))), seed=48, n=48),
                               lambda: S9.scene(S9.turn(-15.0, arms=two_arms(left=there_and_back(BELLY, 2, 10, 26, 34))), seed=49, n=48)),
}
TRUTH = {"chest": [(0, "right", 14, 32, "torso")], "abdomen": [(0, "right", 14, 32, "torso")], "near_face": [(0, "right", 14, 32, "head")],
         "folded_arms": [(0, "right", 14, 32, "torso"), (0, "left", 11, 35, "torso")], "passing": [], "in_front": [], "on_object": [],
         "two_people": [(0, "right", 14, 32, "torso"), (1, "left", 10, 26, "torso")]}
__all__ = ["SCENES", "TRUTH", "S4", "two_arms", "there_and_back", "pair"]
