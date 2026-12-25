"""(v1.0 MVP) The bounded correction loop: inspect -> one candidate -> inspect it -> keep or drop -> next. Stdlib only.

The loop owns nothing that decides about quality. What may be tried is said by the finding (`eligibility`, findinggroups.py), the candidate is made and its
scope checked by correction.make, and whether it is better is decided by correction.judge from two independent inspections.

    SAFE         tried without asking; kept only when judged `accepted`
    TRIAL        tried apart from the chain: an accepted one becomes an OFFER for a person, and is applied only when a person took that offer, stated the
                 contact it rests on, or authorized its defect type beforehand ([workflow] trial_types)
    HUMAN, UNSUPPORTED   never tried; they stay in the inspection and are asked or listed

Bounds: rounds, attempts per finding, trials, seconds. The tools always give the same answer to the same poses, so a finding is tried again only after a
kept repair changed that person in that shot. A round that improves nothing ends the loop. The input plan and the record are never changed;
every candidate, kept or not, is a new folder."""
from __future__ import annotations

import time
from pathlib import Path

from . import correction as C
from .findinggroups import digest
from .fsutil import read_json, write_json_new

SCHEMA = "yb.autocorrection/1"
ORDER = {"body_clipping": 0, "missing_contact": 1, "shaking": 2, "foot_sliding": 3}


def signature(q: dict) -> str:
    """The same finding again, whatever number the inspection gave it."""
    return digest([q["character"], q["shot"], q["body_part"], q["defect_type"], q["source_interval"]])[:12]


def _score(doc) -> tuple:
    return doc["policy"]["blocking_findings"], doc["policy"]["review_findings"]


def statement_for(q: dict, statements) -> dict | None:
    side = (q.get("body_part") or "").split("_")[0]
    return next((s for s in statements or () if s["character"] == q["character"] and s["shot"] == q["shot"] and s["side"] == side and s["status"] in ("confirmed", "assumed")), None) if q["defect_type"] == "missing_contact" else None


def run(plan_path: Path, folder: Path, *, inspect, spec: dict, record: dict | None, observations: dict | None, mapping: dict, statements=(), taken=(), trial_types=(),
        rounds: int = 2, attempts: int = 3, trials: int = 4, budget_s: float = 900, log=None) -> dict:
    """inspect(plan path) -> inspection document (always with the same settings). taken = signatures of offers a person accepted. Writes only into `folder` (new)."""
    log = log or (lambda m: None)
    t0 = time.time()
    folder = Path(folder)
    folder.mkdir(parents=True)
    now_path, now = Path(plan_path), inspect(plan_path)
    first, tried, tests, rows, offers, stopped = now, {}, 0, [], [], None
    poses, tried_on = {}, {}                                                     # kept repairs per person and shot; the count a finding was last tried on
    offered = set()
    for rnd in range(1, rounds + 1):
        start, again = _score(now), True
        while again:                                                             # after a kept candidate the findings are read again: their requests name the new plan
            again = False
            todo = sorted((f["correction"] for f in now["findings"] if f.get("correction") and f["correction"].get("adapter") in C.ADAPTERS), key=lambda q: (q["eligibility"] != "SAFE", q["severity"] != "blocking", ORDER.get(q["defect_type"], 9), q["source_interval"]))
            for q in todo:
                sig, say = signature(q), statement_for(q, statements)
                allowed = q["eligibility"] == "SAFE" or sig in taken or q["defect_type"] in trial_types or bool(say and say["status"] == "confirmed")
                if q["eligibility"] in ("HUMAN", "UNSUPPORTED") and not say or not allowed and (sig in offered or tests >= trials) or tried.get(sig, 0) >= (attempts if allowed else 1):
                    continue
                if q["defect_type"] == "missing_contact" and not say:
                    continue                                                      # no statement, nothing to carry out
                who = (q["character"], q["shot"])
                if tried_on.get(sig) == poses.get(who, 0):
                    continue                                                      # the same poses again: the same answer again
                if time.time() - t0 >= budget_s:
                    stopped = f"the time budget of {budget_s:.0f} s is used up"
                    break
                tried[sig], tried_on[sig] = tried.get(sig, 0) + 1, poses.get(who, 0)
                tests += not allowed
                row = _attempt(len(rows) + 1, rnd, q, sig, allowed, say, now_path, now, folder, inspect, spec, record, observations, mapping, log)
                after = row.pop("_after", None)
                rows.append(row)
                if allowed and (row["state"] == "accepted" or row["state"] == "needs_person" and sig in taken and not (say and say["status"] == "assumed")):
                    row["applied"], now_path, now, again = True, folder / row["folder"] / "plan.json", after, True
                    poses[who] = poses.get(who, 0) + 1
                    break
                if row["state"] in ("accepted", "needs_person") and not (say and say["status"] == "assumed"):    # on an assumption nobody can say yes to the repair alone
                    offered.add(sig)
                    offers.append({k: row[k] for k in ("signature", "candidate", "character", "shot", "part", "interval", "defect_type", "adapter", "reasons", "folder", "finding", "state", "numbers")})
            if stopped:
                break
        if stopped:
            break
        if _score(now) >= start:
            stopped = "nothing got better in this round"
            break
    kept = [r for r in rows if r["applied"]]
    offers = [o for o in offers if o["signature"] not in {r["signature"] for r in kept}]
    out = {"schema": SCHEMA, "input": str(plan_path), "plan": str(now_path), "changed": bool(kept), "rounds_allowed": rounds, "stopped": stopped or "every round was used", "seconds": round(time.time() - t0, 1),
           "limits": {"rounds": rounds, "attempts": attempts, "trials": trials, "budget_s": budget_s, "trial_types": list(trial_types)}, "attempts": rows, "accepted": len(kept),
           "rejected": sum(r["state"] in ("rejected", "failed", "refused") for r in rows), "offers": offers,
           "before": dict(zip(("blocking", "review"), _score(first)), status=first["policy"]["status"]), "after": dict(zip(("blocking", "review"), _score(now)), status=now["policy"]["status"]),
           "open": [{k: f["correction"][k] for k in ("finding_id", "character", "shot", "body_part", "defect_type", "source_interval", "eligibility", "eligibility_reason", "severity")} for f in now["findings"] if f.get("correction")]}
    write_json_new(folder / "corrections.json", out)
    return {**out, "inspection": now, "first_inspection": first}


def _attempt(n, rnd, q, sig, allowed, say, plan_path, before, folder, inspect, spec, record, observations, mapping, log) -> dict:
    t = time.time()
    row = {"n": n, "round": rnd, "finding": q["finding_id"], "signature": sig, "character": q["character"], "shot": q["shot"], "part": q["body_part"], "interval": q["source_interval"], "defect_type": q["defect_type"],
           "eligibility": q["eligibility"], "why": q["eligibility_reason"], "adapter": q["adapter"], "allowed": allowed, "statement": say, "state": None, "reasons": [], "applied": False, "candidate": None, "folder": None, "numbers": None}
    try:
        target = C.Target(read_json(plan_path), spec, record=record, observations=observations, mapping=mapping)
        doc, plan = C.make(q, target, statement=say)
    except C.Refused as e:
        row.update(state="refused", reasons=[str(e)], seconds=round(time.time() - t, 1))
        log(f"correction {n}: {q['defect_type']} {q['character']} {q['body_part']}: not possible ({e})")
        return row
    name = f"{n:02d}-{q['adapter']}-{q['character']}"
    if plan is not None:
        path = write_json_new(folder / f".{name}.plan.json", plan)               # inspected first, stored as a candidate with its verdict
        after = inspect(path)
        path.unlink()
        doc = C.judge(doc, before, after)
        row["_after"] = after
        row["numbers"] = {"before": _score(before), "after": _score(after)}
    C.save(doc, plan, folder / name)
    row.update(state=doc["state"], reasons=doc["reasons"], candidate=doc.get("id"), folder=name, seconds=round(time.time() - t, 1))
    log(f"correction {n}: {q['defect_type']} {q['character']} {q['body_part']} source {q['source_interval'][0]}-{q['source_interval'][1]}: {doc['state']} ({'; '.join(doc['reasons'])[:160]})")
    return row
