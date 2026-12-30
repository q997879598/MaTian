"""Pair geometric candidates with visible instance contacts. Distinct from official LaRS matching."""

import json, subprocess, io, base64, struct, argparse
import numpy as np
from scipy.optimize import linear_sum_assignment
from PIL import Image
from analysis_261230 import save, H, S, read, rows
from pathlib import Path
from collections import Counter


def analyze(p, mask, hz=0):
    assert mask.dtype == np.uint8 and mask.max() <= 2 and mask.ndim == 2
    h, w = mask.shape
    p.stdin.write(struct.pack("<III", w, h, hz or 0) + mask.tobytes())
    p.stdin.flush()
    return json.loads(p.stdout.readline())


def gallery(p, out):
    doc = (H.parent / "System1228/System1228_261228.html").read_text()
    scenes = json.loads(doc.split("<script>const scenes=")[1].split(";</script>")[0])
    details = []
    table = []
    for s in scenes:
        m = np.array(Image.open(io.BytesIO(base64.b64decode(s["mask"].split(",")[1]))))
        info = analyze(p, m, s["horizon"])
        for r in info["data"]:
            for method in ["direct", "point", "horizon", "joint"]:
                z = r[method]
                table.append(
                    dict(
                        scene=s["key"],
                        id=r["id"],
                        width=m.shape[1],
                        height=m.shape[0],
                        horizon_pct=info["config"]["horizon"],
                        u=r["u"],
                        v=r["v"],
                        method=method,
                        state=z["state"],
                        zone=z.get("zone", ""),
                        lo=z.get("lo", ""),
                        hi=z.get("hi", ""),
                        reason=z.get("reason", ""),
                    )
                )
            for a in r["joint"]["tests"]:
                details.append(dict(scene=s["key"], id=r["id"], **a))
    save(out, "projections", table)
    save(out, "perturbations", details)
    print(len(scenes), Counter((r["method"], r["state"]) for r in table))


def references(pan, ann):
    # Only non-crowd instances with water immediately below. Same 90th percentile as UI.
    refs = []
    ids = (
        pan[:, :, 0].astype(np.int32)
        + 256 * pan[:, :, 1].astype(np.int32)
        + 65536 * pan[:, :, 2].astype(np.int32)
    )
    for a in ann:
        if a["category_id"] < 11 or a.get("iscrowd"):
            continue
        x, y, w, h = map(int, a["bbox"])
        end = min(y + h, len(ids) - 1)
        yy, xx = np.nonzero(
            (ids[y:end, x : x + w] == a["id"]) & (pan[y + 1 : end + 1, x : x + w, 0] == 3)
        )
        contact = ""
        if yy.size:
            v = yy[int(0.9 * (len(yy) - 1))]
            contact = int(y + v)
        refs.append(dict(instance=a["id"], x=x, y=y, width=w, height=h, v_ref=contact))
    return refs


def associate(refs, points, threshold=0.25):
    targets = [t for t in points if "box" in t]
    iou = np.zeros((len(refs), len(targets)))
    for i, r in enumerate(refs):
        x, y, w, h = [r[k] for k in ["x", "y", "width", "height"]]
        for j, t in enumerate(targets):
            a, b, c, d = t["box"]
            inter = max(0, min(x + w, a + c) - max(x, a)) * max(0, min(y + h, b + d) - max(y, b))
            iou[i, j] = inter / (w * h + c * d - inter)
    matches = {}
    for i, j in zip(*linear_sum_assignment(np.where(iou >= threshold, 1000 + iou, 0), maximize=True)):
        if iou[i, j] >= threshold:
            matches[i] = targets[j]
    return matches, len(targets) - len(matches)


def evaluate(p, seg, recheck, out, subset):
    prefix = "subset_" if subset else ""
    val = seg / "data/LaRS_20261119/val"
    joint = seg / "outputs/segman_b_joint_maritime_20261124"
    predictions = read(val / "panoptic_annotations.json")["annotations"]
    records = []
    summary = []
    counts = []
    methods = ["control", "joint"] + (["confirmed60"] if subset else [])
    check = {r["image"]: r["reference"] for r in read(recheck / "val_rows.json")}
    meta = {r["image"]: r for r in rows(out / "frames_261230.csv")}
    for ann in predictions:
        file = ann["file_name"]
        n = Path(file).stem
        pan = np.array(Image.open(val / "panoptic_masks" / file).convert("RGB"))
        refs = references(pan, ann["segments_info"])
        if subset and not (recheck / (n + ".npz")).exists():
            continue
        masks = [np.array(Image.open(joint / k / "predictions" / file)) for k in methods[:2]]
        if subset:
            with np.load(recheck / (n + ".npz")) as z:
                masks.append(z["base"])
                assert np.array_equal(z["truth"], np.array(Image.open(val / "semantic_masks" / file)))
            assert check[n] == [int(meta[n][k]) for k in ["TP1", "FP1", "FN1"]]
        for m in masks:
            assert m.shape == pan.shape[:2]
        results = [analyze(p, m) for m in masks]
        for threshold in [0.1, 0.25, 0.5]:
            linked = []
            for method, result in zip(methods, results):
                match, extra = associate(refs, result["data"], threshold)
                linked.append(match)
                counts.append(
                    dict(
                        image=n,
                        method=method,
                        iou=threshold,
                        gt=len(refs),
                        matched=len(match),
                        extra=extra,
                        truncated=result["overflow"],
                    )
                )
            for i, r in enumerate(refs):
                row = dict(image=n, iou=threshold, water=meta[n]["water"], **r)
                for k, match in zip(methods, linked):
                    v = match[i]["v"] if i in match else ""
                    row[k] = v
                    row[k + "_dv"] = v - r["v_ref"] if v != "" and r["v_ref"] != "" else ""
                records.append(row)
    assert len(counts) == (24 if subset else 198) * len(methods) * 3
    for threshold in [0.1, 0.25, 0.5]:
        allrows = [r for r in records if r["iou"] == threshold]
        visible = [r for r in allrows if r["v_ref"] != ""]
        common = [r for r in visible if all(r[k] != "" for k in methods)]
        for k in methods:
            for label, subset in [("all_visible", visible), ("common", common)]:
                ds = np.array([r[k + "_dv"] for r in subset if r[k] != ""])
                summary.append(
                    dict(
                        iou=threshold,
                        method=k,
                        scope=label,
                        instances=len(allrows),
                        visible=len(visible),
                        n=len(subset),
                        matched=len(ds),
                        miss=len(subset) - len(ds),
                        coverage=round(len(ds) / len(subset), 5),
                        bias=round(ds.mean(), 4),
                        mae=round(abs(ds).mean(), 4),
                        rmse=round(np.sqrt(np.mean(ds**2)), 4),
                        median=np.median(abs(ds)),
                        p95=np.percentile(abs(ds), 95),
                    )
                )
    print([a for a in summary if a["iou"] == 0.25])
    save(out, prefix + "contacts", [r for r in records if r["iou"] == 0.25])
    save(out, prefix + "association", counts)
    save(out, prefix + "contact_summary", summary)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--seg", type=Path, default=S)
    a.add_argument("--out", type=Path, default=H / "tables_261230")
    a.add_argument("--recheck", type=Path)
    args = a.parse_args()
    with subprocess.Popen(
        ["node", str(H / "zones_261230.js")], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as p:
        try:
            gallery(p, args.out)
            if args.recheck:
                for subset in [False, True]:
                    evaluate(p, args.seg, args.recheck, args.out, subset)
        finally:
            p.stdin.close()
