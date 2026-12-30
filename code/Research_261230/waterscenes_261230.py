"""Re-screen a public WaterScenes mirror. Candidates only, no radar ground-truth claims."""

from pathlib import Path
from zipfile import ZipFile
import csv, hashlib, statistics, json, argparse
from collections import defaultdict, Counter
import numpy as np
from analysis_261230 import save, H, rows


def sha(x):
    return hashlib.sha256(x).hexdigest()


def inspect(key, files):
    calib, det, imu, rad = files

    def load(f, name):
        return f.read(name).decode("utf8").splitlines()

    c = load(calib, "calib/" + key + ".txt")
    t, k = [np.fromstring(s.split(":")[1], sep=" ") for s in c]
    assert t.size == 16 and k.size == 12 and np.isfinite(t).all() and np.isfinite(k).all()
    boxes = [
        list(map(float, s.split())) for s in load(det, "detection/yolo/" + key + ".txt") if s.strip()
    ]
    att = list(csv.DictReader(load(imu, "imu/" + key + ".csv")))
    pts = list(csv.DictReader(load(rad, "radar/" + key + ".csv")))
    times = set(float(p["timestamp"]) for p in pts)
    dt = min((abs(float(a["timestamp"]) - r) * 1000 for r in times for a in att), default=None)
    matched = defaultdict(list)
    errors = []
    for p in pts:
        label = int(p["label"])
        if label not in [1, 3, 4, 5, 6]:
            continue
        # Pre-projected pixel provided by dataset. Reject multiple matching boxes.
        u, v = float(p["u"]), float(p["v"])
        possible = [
            j
            for j, (l, x, y, w, h) in enumerate(boxes)
            if l == label and abs(u / 1920 - x) <= w / 2 and abs(v / 1080 - y) <= h / 2
        ]
        if len(possible) != 1 or int(p["instance"]) <= 0:
            continue
        xyz = np.array([float(p[z]) for z in "xyz"] + [1.0])
        pix = k.reshape(3, 4) @ t.reshape(4, 4) @ xyz
        if pix[2] <= 0:
            continue
        errors.append(np.linalg.norm(pix[:2] / pix[2] - [u, v]))
        matched[(possible[0], label, p["instance"])].append(float(p["range"]))
    by_box = Counter(a[0] for a in matched)
    by_instance = Counter(a[1:] for a in matched)
    picks = []
    for (j, l, i), rs in matched.items():
        if len(rs) < 3 or by_box[j] != 1 or by_instance[l, i] != 1:
            continue
        r = statistics.median(rs)
        if not 0 < r < 250:
            continue
        picks.append((len(rs), r, j, l, i))
    row = dict(
        id=key,
        n_boxes=len(boxes),
        n_radar=len(pts),
        n_candidates=len(picks),
        calib_id=sha("\n".join(c).encode())[:12],
        ts_radar=min(times) if times else "",
        imu_dt_ms=round(dt, 3) if dt is not None else "",
        reproj_median_px=round(float(np.median(errors)), 3) if errors else "",
        box_index="",
        label="",
        instance="",
        support="",
        radial_m="",
        boundary_gap_m="",
        camera_sync="unknown",
        verified_height="unknown",
        eligible=0,
    )
    if picks:
        s, r, b, l, i = max(picks)
        gap = min(abs(r - z) for z in [15 + 6 * 1852 / 3600 * 8, 30 + 6 * 1852 / 3600 * 20])
        row.update(
            box_index=b,
            label=l,
            instance=i,
            support=s,
            radial_m=round(r, 3),
            boundary_gap_m=round(gap, 3),
        )
    return row


def main(d, out):
    paths = ["information_list.csv", "val.txt", "calib.zip", "detection.zip", "imu.zip", "radar.zip"]
    digests = {}
    for f in paths:
        h = hashlib.sha256()
        with (d / f).open("rb") as stream:
            for b in iter(lambda: stream.read(1048576), b""):
                h.update(b)
        digests[f] = h.hexdigest()
    files = [ZipFile(d / f) for f in paths[2:]]
    info = {r["id"]: r for r in rows(d / paths[0])}
    keys = [Path(s.strip()).stem for s in (d / paths[1]).read_text().splitlines()]
    assert len(keys) == len(set(keys))
    eligible = sorted(
        [s for s in keys if info[s]["Position"] == "on-water"],
        key=lambda s: sha(("261230:" + s).encode()),
    )
    pool = []
    for key in eligible:
        try:
            r = inspect(key, files)
        except KeyError:
            continue
        r.update({k: info[key][k] for k in ["weather", "time", "waterway"]})
        pool.append(r)
        if len(pool) == 1600:
            break
    for f in files:
        f.close()
    natural = pool[:200]
    times = {a["ts_radar"] for a in natural}
    cand = [a for a in pool[200:] if a["support"] and a["imu_dt_ms"] != "" and a["imu_dt_ms"] <= 100]
    review = []
    for a in sorted(cand, key=lambda x: x["boundary_gap_m"]):
        if a["ts_radar"] in times:
            continue
        review.append(a)
        times.add(a["ts_radar"])
        if len(review) == 120:
            break
    assert not set(a["id"] for a in natural) & set(a["id"] for a in review)
    stats = dict(
        sha256=digests,
        weather=dict(Counter(r["weather"] for r in info.values())),
        val=len(keys),
        on_water=len(eligible),
        pool=len(pool),
        within_time_candidates=len(cand),
    )
    for name, items in [("natural", natural), ("review", review)]:
        save(out, "waterscenes_" + name, items)
        stats[name] = dict(
            n=len(items),
            unique_radar_times=len(set(r["ts_radar"] for r in items if r["ts_radar"] != "")),
            with_match=sum(bool(r["support"]) for r in items),
            calibrations=len(set(r["calib_id"] for r in items)),
            within_5m=sum(r["boundary_gap_m"] != "" and r["boundary_gap_m"] <= 5 for r in items),
            imu_within_100ms=sum(r["imu_dt_ms"] != "" and r["imu_dt_ms"] <= 100 for r in items),
            reprojection_px=float(
                np.median([r["reproj_median_px"] for r in items if r["reproj_median_px"] != ""])
            ),
        )
    (out / "waterscenes_261230.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--out", type=Path, default=H / "tables_261230")
    a = p.parse_args()
    main(a.data, a.out)
