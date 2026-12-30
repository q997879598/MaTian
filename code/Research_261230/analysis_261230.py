"""Chapter 4 paired analysis. No model weights or GPU needed."""

from pathlib import Path
import csv, json, argparse, collections
import numpy as np

H = Path(__file__).resolve().parent
S = H.parent / "SegMAN/segmentation"
O = S / "outputs"
N = O / "segman_native_detail_261129"
J = O / "segman_b_joint_maritime_20261124"


def rows(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def save(out, name, data):
    if not data:
        raise ValueError(name)
    out.mkdir(parents=True, exist_ok=True)
    with (out / (name + "_261230.csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def group(n):
    if n.startswith("yt"):
        return n.split("_")[0]
    return n.rsplit("_", 2 if n.startswith("orca_usv_inland_") else 1)[0]


def f1(x):
    t, p, n = np.moveaxis(np.asarray(x), -1, 0)
    return np.divide(
        200.0 * t, 2 * t + p + n, where=(2 * t + p + n) > 0, out=np.full_like(t, np.nan, dtype=float)
    )


def metrics(x):
    t, p, n = x
    return dict(
        tp=t,
        fp=p,
        fn=n,
        precision=round(100 * t / (t + p), 4) if t + p else "",
        recall=round(100 * t / (t + n), 4) if t + n else "",
        F1=round(float(f1(x)), 5) if t + n else "",
    )


def paired(a):
    # A source is swapped as a whole, including empty frames and unequal group sizes.
    r = np.random.default_rng(261230)
    g = len(a)
    obs = np.diff(f1(a.sum(0)))[0]
    if not np.isfinite(obs) or not a[:, 0, ::2].sum():
        return dict(delta="", lo="", hi="", p="", permutations=0, boot_valid=0)
    samples = r.multinomial(g, np.full(g, 1 / g), size=20000) @ a.reshape(g, 6)
    diff = np.diff(f1(samples.reshape(-1, 2, 3)), axis=1).ravel()
    lo, hi = np.nanpercentile(diff, [2.5, 97.5])
    v = a[:, 1] - a[:, 0]
    v = v[np.any(v != 0, axis=1)]
    k = len(v)
    exact = k <= 16
    n = 2**k if exact else 100000
    exceed = 0
    for j in range(0, n, 4096):
        ids = np.arange(j, min(j + 4096, n))
        b = ((ids[:, None] >> np.arange(k)) & 1) if exact else r.integers(0, 2, (len(ids), k))
        change = b @ v
        base, last = a.sum(0)
        exceed += np.sum(abs(f1(last - change) - f1(base + change)) >= abs(obs) - 1e-10)
    return dict(
        delta=round(obs, 5),
        lo=round(lo, 5),
        hi=round(hi, 5),
        p=round((exceed + int(not exact)) / (n + int(not exact)), 6),
        permutations=n,
        boot_valid=int(np.isfinite(diff).sum()),
    )


def main(root, out):
    ann = {
        Path(a["file_name"]).stem: a["labels"]
        for a in read(root / "image_annotations.json")["annotations"]
    }
    train = (S / "data/LaRS_20261119/train/image_list.txt").read_text().splitlines()
    groups = set(map(group, train))
    assert not set(ann).intersection(train)

    def counts(r):
        return [int(r[k]) for k in ("TP", "FP", "FN")]

    native = collections.defaultdict(dict)
    for r in rows(N / "supported_zoom_frames_261129.csv"):
        n = r["image"]
        assert group(n) == r["video"] and (r["fog"] == "True") == ann[n]["special"]["fog"]
        native[n][r["method"]] = counts(r)
    names = sorted(native)
    assert len(names) == len(ann) == 198
    meta = []
    for n in names:
        q = ann[n]
        t, p, f = native[n]["submitted"]
        u, v, g = native[n]["confirmed60"]
        assert t + f == u + g
        meta.append(
            dict(
                image=n,
                group=group(n),
                water=q["scene_type"],
                fog=int(q["special"]["fog"]),
                reflection=q["reflections"],
                glitter=int(q["special"]["glitter"]),
                overlap=int(group(n) in groups),
                targets=t + f,
                TP0=t,
                FP0=p,
                FN0=f,
                TP1=u,
                FP1=v,
                FN1=g,
                dTP=u - t,
                dFP=v - p,
            )
        )
    save(out, "frames", meta)
    cases = {"all": meta}
    for field in ["water", "fog", "overlap", "reflection", "glitter"]:
        for v in sorted(set(r[field] for r in meta), key=str):
            cases[f"{field}={v}"] = [r for r in meta if r[field] == v]
    cases["fog_without_191"] = [r for r in cases["fog=1"] if r["group"] != "inhouse_seq_191"]
    for water in ("sea_like", "river_like", "all"):
        z = cases["water=" + water] if water != "all" else meta
        cases[water + "_empty"] = [r for r in z if not r["targets"]]
        cases[water + "_positive"] = [r for r in z if r["targets"]]
        cases[water + "_fog"] = [r for r in z if r["fog"]]
    table = []
    leave = []
    for label, items in cases.items():
        if not items:
            continue
        gs = sorted(set(r["group"] for r in items))
        a = np.array([[native[r["image"]][m] for m in ("submitted", "confirmed60")] for r in items])
        c = np.stack([a[[r["group"] == g for r in items]].sum(0) for g in gs])
        row = dict(stratum=label, frames=len(items), groups=len(gs), fog=sum(r["fog"] for r in items))
        for i, t in enumerate(c.sum(0)):
            row.update({k + str(i): v for k, v in metrics(t).items()})
            row["fp_frames" + str(i)] = int((a[:, i, 1] > 0).sum())
            row["fp_per_frame" + str(i)] = round(t[1] / len(a), 5)
        row.update(paired(c))
        row.update(
            gainTP=sum(max(0, r["dTP"]) for r in items),
            lostTP=sum(max(0, -r["dTP"]) for r in items),
            gainFP=sum(max(0, r["dFP"]) for r in items),
            lostFP=sum(max(0, -r["dFP"]) for r in items),
        )
        table.append(row)
        if label in ("all", "water=sea_like", "water=river_like", "fog=1"):
            for g, x in zip(gs, c):
                d = np.diff(f1(c.sum(0) - x))[0]
                leave.append(
                    dict(
                        stratum=label,
                        omit=g,
                        netTP=x[1, 0] - x[0, 0],
                        netFP=x[1, 1] - x[0, 1],
                        remaining_delta=round(d, 5) if np.isfinite(d) else "",
                    )
                )
    save(out, "paired", table)
    save(out, "leave_one_source", leave)
    fixed = []
    for m in ["control", "joint"]:
        for line in (J / m / "selection_20261124.jsonl").read_text().splitlines():
            q = json.loads(line)
            fixed.append(
                dict(
                    model=m,
                    **{
                        k: q[k]
                        for k in ("step", "TP", "FP", "FN", "Pr", "Re", "F1", "mIoU", "WE_acc", "Q")
                    },
                )
            )
    save(out, "fixed_step", fixed)
    scores = read(N / "supported_zoom_validation_261129.json")["validation"]
    size = []
    for k, v in scores.items():
        assert np.array_equal(np.sum(v["size_TP_FP_FN"], 0), counts(v))
        for i, b in enumerate(v["size_TP_FP_FN"]):
            size.append(dict(method=k, upper_px=[16, 32, 64, 128, "inf"][i], **metrics(b)))
    save(out, "size", size)
    cal = read(N / "supported_zoom_calibration_261129.json")
    allzoom = read(N / "water_zoom_calibration_261129.json")["scores"]
    assert counts(allzoom["submitted"]) == counts(cal["scores"]["submitted"])
    save(
        out,
        "calibration",
        [
            dict(
                method=k,
                **{
                    f: r[f]
                    for f in (
                        "TP",
                        "FP",
                        "FN",
                        "Pr",
                        "Re",
                        "F1",
                        "mIoU",
                        "WE_acc",
                        "tiny_Re",
                        "tiny_F1",
                        "Q",
                    )
                },
                passed=int(k in cal["eligible"]) if k in cal["scores"] and k != "submitted" else "",
            )
            for k, r in {**cal["scores"], **allzoom}.items()
        ],
    )
    compare = {}
    for m in ["control", "joint"]:
        compare[m] = read(J / m / "scores/all/summary.json")
    for path, prefix in [
        (O / "segman_b_scale_refine_20261127/ablations_20261128.json", "scale"),
        (O / "segman_dino_recall_261129/validation_261129.json", "B14"),
        (N / "validation_native_261129.json", "L14"),
    ]:
        for k, v in read(path)["methods"].items():
            compare[prefix + "_" + k] = v.get("all", v)
    compare.update(scores)
    save(
        out,
        "benchmarks",
        [
            dict(
                model=k,
                **{s: v[s] for s in ("TP", "FP", "FN", "Pr", "Re", "F1", "WE_acc", "mIoU")},
                Q=v["F1"] * v["mIoU"] / 100,
            )
            for k, v in compare.items()
        ],
    )
    assert len(set(map(group, names)) & groups) == 17
    print("source groups", len(set(map(group, names))))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--val", type=Path, default=S / "data/LaRS_20261119/val")
    p.add_argument("--out", type=Path, default=H / "tables_261230")
    a = p.parse_args()
    main(a.val, a.out)
