"""Recreate joint-training sample schedule and aligned visibility stress test. No training."""

from pathlib import Path
from PIL import Image
import numpy as np
from analysis_261230 import save, group, read, rows, H, S
import argparse, collections, hashlib, gzip, io, json


def sha(b):
    return hashlib.sha256(b).hexdigest()


def schedule(s, train, manifest, out):
    # Preserve the short-circuit RNG semantics of MaritimeScenes, including the fog coin.
    js = read(train / "panoptic_annotations.json")
    things = {c["id"] for c in js["categories"] if c["isthing"]}
    records = {Path(a["file_name"]).stem: a["segments_info"] for a in js["annotations"]}
    sizes = {Path(a["file_name"]).stem: (a["width"], a["height"]) for a in js["images"]}
    fogs = {
        Path(a["file_name"]).stem
        for a in read(train / "image_annotations.json")["annotations"]
        if a["labels"]["special"]["fog"]
    }
    fit = sorted(n for n in records if int(sha(n.rsplit("_", 1)[0].encode())[:8], 16) % 8)
    objects = {
        n: [
            r
            for r in records[n]
            if r["category_id"] in things and not r.get("iscrowd") and r["area"] > 0
        ]
        for n in fit
    }
    pool = [
        [a["id"] for a in manifest if a["source"] == "ADE20K"],
        [n for n in fit if objects[n]],
        sorted(set(fit) & fogs),
        fit,
    ]
    paired = {Path(a["image"]).stem for a in manifest if a["source"] == "LaRS" and a["fog"]}
    records_out = io.StringIO()
    records_out.write("index,pool,id,paired_fog_on,paired_fog_off,x,y,width,height,flip\n")
    count = collections.Counter()
    for i in range(24000):
        rng = np.random.default_rng(20261124 + i)
        kind = rng.random()
        j = int(np.searchsorted([0.12, 0.47, 0.62], kind, side="right"))
        n = pool[j][rng.integers(len(pool[j]))]
        fog = int(j != 0 and n in paired and rng.random() < 0.5)
        if j == 0 and n not in sizes:
            with Image.open(s / "data/MaTianTrain/masks" / (n + ".png")) as im:
                sizes[n] = im.size
        w, h = sizes[n]
        x, y, sw, sh = 0, 0, w, h
        if not (j != 1 and rng.random() < 0.70):
            zoom = rng.uniform(0.75, 1.65)
            sw, sh = min(w, round(704 / zoom)), min(h, round(512 / zoom))
            x, y = int(rng.integers(w - sw + 1)), int(rng.integers(h - sh + 1))
            if j == 1:
                objs = objects[n]
                weights = np.array([max(o["area"], 16) ** (-0.4) for o in objs])
                bx, by, bw, bh = objs[rng.choice(len(objs), p=weights / weights.sum())]["bbox"]
                x = int(np.clip(bx + bw / 2 - rng.uniform(0.15, 0.85) * sw, 0, w - sw))
                y = int(np.clip(by + bh / 2 - rng.uniform(0.15, 0.85) * sh, 0, h - sh))
        flip = int(rng.random() < 0.5)
        records_out.write(f"{i},{j},{n},{fog},0,{x},{y},{sw},{sh},{flip}\n")
        count[["ADE", "positive", "fog", "uniform"][j]] += 1
        count["replace"] += fog
    raw = records_out.getvalue().encode()
    (out / "sampling_csv_261230.gz").write_bytes(gzip.compress(raw, mtime=0))
    return dict(
        counts=dict(count),
        sha256=sha(raw),
        fit=len(fit),
        paired=len(paired),
        paired_fit=len(paired & set(fit)),
        numpy=np.__version__,
    )


def build(s, out, dest):
    out.mkdir(exist_ok=True, parents=True)
    dest.mkdir(exist_ok=True, parents=True)
    val = s / "data/LaRS_20261119/val"
    train = val.parent / "train"
    manifest = rows(s / "data/MaTianTrain/manifest_20261120.csv")
    stats = schedule(s, train, manifest, out)
    train_groups = {group(n) for n in (train / "image_list.txt").read_text().splitlines()}
    known = {a["sha256"] for a in manifest}
    ann = {
        Path(a["file_name"]).stem: a["labels"]
        for a in read(val / "image_annotations.json")["annotations"]
    }
    pan = read(val / "panoptic_annotations.json")
    objects = {
        Path(a["file_name"]).stem: [
            r for r in a["segments_info"] if r["category_id"] >= 11 and not r.get("iscrowd")
        ]
        for a in pan["annotations"]
    }
    seen = set()
    pairs = []
    audit = []
    for n in sorted(ann, key=lambda n: sha(("261230" + n).encode())):
        g = group(n)
        src = val / "images" / (n + ".jpg")
        dig = sha(src.read_bytes())
        reason = (
            "hash"
            if dig in known
            else "train_group"
            if g in train_groups
            else "fog"
            if ann[n]["special"]["fog"]
            else "repeat_group"
            if g in seen
            else "included"
        )
        audit.append(dict(image=n, group=g, sha256=dig, train_hash=int(dig in known), reason=reason))
        if reason != "included":
            continue
        seen.add(g)
        lab = val / "semantic_masks" / (n + ".png")
        im = Image.open(src).convert("RGB")
        with Image.open(lab) as mask:
            assert mask.size == im.size
        labsha = sha(lab.read_bytes())
        for t in [100, 80, 60, 40]:
            # Integer sRGB stress test, no depth or meteorological interpretation.
            lut = [(i * t + 240 * (100 - t) + 50) // 100 for i in range(256)] * 3
            outimg = im.point(lut)
            fn = f"{n}_t{t}_261230.png"
            path = dest / fn
            outimg.save(path, compress_level=2)
            with Image.open(path) as back:
                assert back.size == im.size and back.tobytes() == outimg.tobytes()
            pairs.append(
                dict(
                    file=fn,
                    source=n,
                    group=g,
                    water=ann[n]["scene_type"],
                    targets=len(objects[n]),
                    width=im.width,
                    height=im.height,
                    t=t / 100,
                    A=240,
                    mask_sha256=labsha,
                    rgb_sha256=sha(outimg.tobytes()),
                    file_sha256=sha(path.read_bytes()),
                )
            )
    assert len(pairs) == 4 * len(seen)
    save(out, "fog_views", pairs)
    save(out, "split_audit", audit)
    stats.update(
        groups=len(seen),
        images=len(pairs),
        reasons=dict(collections.Counter(r["reason"] for r in audit)),
        train_hash_overlap=sum(r["train_hash"] for r in audit),
    )
    (out / "fog_261230.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seg", type=Path, default=S)
    p.add_argument("--out", type=Path, default=H / "tables_261230")
    p.add_argument("--images", type=Path, required=True)
    a = p.parse_args()
    build(a.seg, a.out, a.images)
