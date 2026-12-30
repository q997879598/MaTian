"""Evaluate only independently reviewed horizontal distance references. Inputs described in chapter 5 notes."""

import json, math, argparse
from collections import Counter
from pathlib import Path
import numpy as np
from analysis_261230 import rows


def rate(n, d):
    return None if not d else round(n / d, 6)


def evaluate(records, frames, danger, watch):
    if not 0 < danger < watch:
        raise ValueError("bad fence")

    def zone(d):
        return "危险" if d <= danger else "警戒" if d <= watch else "常规"

    seq = {}
    meta = {}
    for r in frames:
        if r["split"] not in ("test", "calibration"):
            raise ValueError("unknown split")
        if r["frame"] in meta or seq.setdefault(r["sequence"], r["split"]) != r["split"]:
            raise ValueError("duplicate or leaking frame/sequence")
        meta[r["frame"]] = r
    methods = sorted(set(r["method"] for r in records))
    data = {k: {} for k in methods}
    extra = {k: [] for k in methods}
    excluded = Counter()
    truth = {}
    for r in records:
        f = meta[r["frame"]]
        if f["split"] != "test" or f["fully_reviewed"] != "1":
            continue
        m = r["method"]
        if r["kind"] == "extra":
            extra[m].append(r)
            continue
        if r["kind"] != "reference":
            raise ValueError("unknown record kind")
        key = r["frame"], r["id"]
        if r["approved"] != "1":
            excluded[(m, r["reason"])] += 1
            continue
        if any(
            f[k] != "1"
            for k in ("camera_sync", "height_verified", "pose_verified", "horizontal_origin_verified")
        ):
            raise ValueError("unverified geometry")
        d = float(r["reference_m"])
        if not 0 < d < math.inf or key in data[m] or truth.setdefault(key, d) != d:
            raise ValueError("reference mismatch")
        data[m][key] = r
    keys = set(truth)
    if not keys or any(set(d) != keys for d in data.values()):
        raise ValueError("missing reference or method row; keep misses explicit")

    def located(r):
        return r["detected"] == "1" and r["estimate_m"] != "" and 0 < float(r["estimate_m"]) <= 10000

    common = {k for k in keys if all(located(data[m][k]) for m in methods)}
    hazards = {k for k, d in truth.items() if d <= watch}
    empty = {
        f
        for f, r in meta.items()
        if r["split"] == "test" and r["fully_reviewed"] == "1" and r["no_hazard_verified"] == "1"
    }
    if empty & {f for f, _ in hazards}:
        raise ValueError("conflicting no-hazard flag")

    def decision(r, perturb):
        if r["detected"] != "1":
            return "未检出"
        if not located(r):
            return "无法定位"
        d = float(r["estimate_m"])
        if not perturb:
            return zone(d)
        if r["valid_all"] != "1":
            return "无法定位"
        a, b = float(r["lo_m"]), float(r["hi_m"])
        if not 0 < a <= d <= b <= 10000:
            raise ValueError("bad envelope")
        return zone(d) if zone(a) == zone(b) else "待确认"

    report = dict(
        danger_m=danger,
        watch_m=watch,
        n=len(keys),
        common=len(common),
        hazard=len(hazards),
        negative_frames=len(empty),
        excluded={str(k): v for k, v in excluded.items()},
        methods={},
    )
    for m in methods:
        model = data[m]
        result = dict(misses=sum(r["detected"] != "1" for r in model.values()))
        for name, subset in [
            ("all", keys),
            ("common", common),
            ("danger", {k for k in keys if truth[k] <= danger}),
            ("watch", {k for k in keys if danger < truth[k] <= watch}),
            ("regular", keys - hazards),
        ]:
            valid = [k for k in sorted(subset) if located(model[k])]
            errors = np.array([float(model[k]["estimate_m"]) - truth[k] for k in valid])
            dv = [
                abs(float(model[k]["dv_px"]))
                for k in sorted(subset)
                if model[k]["detected"] == "1" and model[k]["dv_px"] != ""
            ]
            result[name] = dict(
                total=len(subset),
                located=len(valid),
                coverage=rate(len(valid), len(subset)),
                contact_n=len(dv),
                contact_mae=float(np.mean(dv)) if dv else None,
                mae=float(abs(errors).mean()) if valid else None,
                bias=float(errors.mean()) if valid else None,
                rmse=float(np.sqrt(np.mean(errors**2))) if valid else None,
            )
        for label, sensitive in [("direct", False), ("joint", True)]:
            confusion = Counter()
            counts = Counter()
            fp = set()
            for k in sorted(keys):
                state = decision(model[k], sensitive)
                confusion[zone(truth[k]) + "→" + state] += 1
                if k in hazards:
                    counts[
                        "明确告警"
                        if state in ("危险", "警戒")
                        else "漏警"
                        if state in ("未检出", "常规")
                        else state
                    ] += 1
                if k[0] in empty and state in ("危险", "警戒"):
                    fp.add(k[0])
            for r in extra[m]:
                if r["frame"] in empty and decision(r, sensitive) in ("危险", "警戒"):
                    fp.add(r["frame"])
            assert sum(counts.values()) == len(hazards)
            result[label] = dict(
                confusion=dict(confusion),
                hazard_outcomes=dict(counts),
                miss_rate=rate(counts["漏警"], len(hazards)),
                conservative_miss=rate(len(hazards) - counts["明确告警"], len(hazards)),
                false_frames=len(fp),
                false_rate=rate(len(fp), len(empty)),
                needs_review=sum(
                    decision(r, sensitive) == "待确认" for r in [*model.values(), *extra[m]]
                ),
            )
        report["methods"][m] = result
    return report


def test():
    # Logic checks only; intentionally not written to the research tables.
    frames = [
        dict(
            frame=str(i),
            sequence="s",
            split="test",
            fully_reviewed="1",
            camera_sync="1",
            height_verified="1",
            pose_verified="1",
            horizontal_origin_verified="1",
            no_hazard_verified=str(int(i == 4)),
        )
        for i in range(5)
    ]
    a = []
    for m in ("manual", "model"):
        for i, d in enumerate([12, 32, 20, 55, 120]):
            a.append(
                dict(
                    frame=str(i),
                    id="1",
                    kind="reference",
                    method=m,
                    approved="1",
                    reference_m=d,
                    estimate_m=(15 if i == 4 else d),
                    dv_px=0,
                    detected=str(int(i != 2 or m == "manual")),
                    valid_all=str(int(i != 1)),
                    lo_m=5 if i == 4 else d - 2,
                    hi_m=16 if i == 4 else d + 2,
                )
            )
    r = evaluate(a, frames, 40, 56)
    z = r["methods"]["model"]["joint"]
    assert (
        r["common"] == 4
        and z["false_rate"] == 1
        and z["miss_rate"] == 0.25
        and z["conservative_miss"] == 0.75
        and z["needs_review"] == 1
    )
    try:
        evaluate(a[:-1], frames, 40, 56)
    except ValueError:
        pass
    else:
        raise AssertionError("missing matches allowed")
    print("reference evaluation logic OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["records", "frames"]:
        p.add_argument("--" + k, type=Path)
    p.add_argument("--danger", type=float)
    p.add_argument("--watch", type=float)
    a = p.parse_args()
    if a.records:
        print(
            json.dumps(
                evaluate(rows(a.records), rows(a.frames), a.danger, a.watch),
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        test()
