"""Controlled branch/zoom experiments. CPU policy self-test by default; explicit GPU runs only."""

import os, sys, argparse, json, hashlib
from pathlib import Path
import numpy as np
import cv2
from analysis_261230 import save, group

baseline = (3, 48.0, 0.80, 0.25)
grid = {"full": baseline}
for i, levels in enumerate(
    [(1, 5, 9), (24, 36, 64), (0.70, 0.75, 0.85, 0.90), (0.15, 0.20, 0.30, 0.35)]
):
    for v in levels:
        t = list(baseline)
        t[i] = v
        grid[["area", "diagonal", "subtype", "original"][i] + str(v)] = tuple(t)


def select(base, proposal, old, dyn, thresholds):
    add = ((base == 1) & (proposal == 0)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(add, connectivity=8)
    border = cv2.dilate((base == 0).astype(np.uint8), np.ones((3, 3), np.uint8))
    near = np.bincount(labels[border != 0], minlength=n) > 0
    near[0] = False
    area = stats[:, cv2.CC_STAT_AREA].clip(min=1)
    diag = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    active = add != 0

    def mean(v):
        return np.bincount(labels[active], weights=v[active], minlength=n) / area

    orig, sub = mean(old), mean(dyn)

    def apply(ok):
        ok[0] = False
        result = base.copy()
        result[ok[labels]] = 0
        return result

    yield "all_add", apply(np.ones(n, bool))
    yield "growth", apply(near.copy())
    for key, (a, d, s, o) in thresholds.items():
        ok = (area >= a) & (diag <= d) & (sub >= s) & (orig >= o)
        if key == "full":
            yield "isolated", apply(ok & ~near)
        yield key, apply(near | ok)


def test():
    x = np.ones((40, 60), np.uint8)
    x[10:15, 20:25] = 0
    x[:4] = 2
    y = x.copy()
    y[14:17, 23:26] = 0
    y[30:32, 20:22] = 0
    y[28, 5] = 0
    y[0, 0] = 0
    p = np.ones_like(x, dtype=float)
    p[14:17, 23:26] = 0
    z = dict(select(x, y, p, p, grid))
    assert z["full"][16, 25] == 0 and z["growth"][30, 20] == 1 and z["isolated"][16, 25] == 1
    assert z["full"][30, 20] == 0 and z["full"][28, 5] == 1 and z["all_add"][28, 5] == 0
    assert z["area5"][30, 20] == 1 and z["full"][0, 0] == 2
    assert all(np.array_equal(mask, x) for _, mask in select(x, x, p, p, grid))
    print("CPU component checks passed", len(grid))


def run(split, out):
    os.environ["MPLBACKEND"] = "Agg"
    sys.path[:0] = [str(Path.cwd()), str(Path("tools").resolve())]
    import torch
    from torch.nn import functional as F
    from eval_water_zoom_261129 import evaluator, score, annotations, ROOT, RUN
    from native_inference_261129 import NativeEnsemble, native_views, merge4
    from supported_zoom_261129 import supports
    from water_zoom_261129 import WaterZoom, tile_evidence

    assert torch.cuda.is_available()
    cal = split == "calibration"
    root = ROOT / ("train" if cal else "val")
    data = json.loads((RUN / "split_native_261129.json").read_text())
    assert not set(map(group, data["fit"] + data["probe"])) & set(map(group, data["fusion"]))
    names = data["fusion"] if cal else (root / "image_list.txt").read_text().splitlines()
    assert cal or len(names) == 198
    weights = json.loads((RUN / "coarse_blind_manifest_261129.json").read_text())["model"]["weights"]
    for f, expected in weights.items():
        h = hashlib.sha256()
        with open(f, "rb") as stream:
            for b in iter(lambda: stream.read(1048576), b""):
                h.update(b)
        assert h.hexdigest() == expected, f
    net = NativeEnsemble()
    engines = {}
    traces = []
    out = out / (split + "_261230")
    out.mkdir(exist_ok=False, parents=True)
    with torch.inference_mode():
        import time

        tick = time.monotonic()
        for idx, n in enumerate(names, 1):
            if idx == 1 or idx % 10 == 0:
                print(
                    split, idx, "/", len(names), "elapsed", round(time.monotonic() - tick, 1), flush=True
                )
            bgr = cv2.imread(str(root / "images" / (n + ".jpg")))
            size = bgr.shape[:2]
            if max(size) > 2800:
                ratio = 2800 / max(size)
                bgr = cv2.resize(
                    bgr, (round(size[1] * ratio), round(size[0] * ratio)), interpolation=cv2.INTER_AREA
                )
            seg, b = net.old.evidence(bgr)
            b = merge4(b)
            l = merge4(native_views(net.large, bgr[:, :, ::-1])[0])
            detail = tile_evidence(net.large, bgr)
            sem, pan = annotations(root, n)

            def record(method, mask):
                if method not in engines:
                    engines[method] = evaluator(root)
                e = engines[method]
                r, _ = e.evaluate_image(mask, sem, pan, e.annotations[n], n)
                traces.append(
                    dict(
                        image=n,
                        group=group(n),
                        method=method,
                        **{k: int(r[k]) for k in ("TP", "FP", "FN")},
                    )
                )

            # Preserve historical interpolation order for the reference.
            mix = {"SBL": seg.lerp(b, 0.56).lerp(l, 0.35)}
            if not cal:
                mix.update(
                    S=seg,
                    B=b,
                    L=l,
                    SB=seg.lerp(b, 0.56),
                    BL=b.lerp(l, 0.35 / (0.364 + 0.35)),
                    SL=seg.lerp(l, 0.35 / (0.286 + 0.35)),
                )
            for key, base in mix.items():
                ev = base, detail, size
                initial = WaterZoom.mask(ev, "submitted")
                record(key, initial)
                if key not in ("SBL", "BL"):
                    continue
                pair = torch.stack([base[0], detail[1]])
                if tuple(pair.shape[1:]) != size:
                    pair = F.interpolate(pair[None], size, mode="bilinear", align_corners=False)[0]
                old, dyn = pair.float().cpu().numpy()
                for strength in ["35", "60"] if cal else ["60"]:
                    proposed = WaterZoom.mask(ev, "zoom" + strength)
                    ref = supports(initial, proposed, old, dyn)[1]
                    for name, mask in select(
                        initial,
                        proposed,
                        old,
                        dyn,
                        grid if cal and strength == "60" else {"full": baseline},
                    ):
                        if name == "full":
                            assert np.array_equal(mask, ref)
                        if key == "BL" and name != "full":
                            continue
                        record(key + "_" + strength + "_" + name, mask)
                        if not cal and key == "SBL" and name == "full":
                            np.savez_compressed(out / (n + "_261230.npz"), before=initial, after=mask)
    results = {k: score(e) for k, e in engines.items()}
    for k, expected in [
        ("SBL", (293, 33, 44) if cal else (984, 128, 123)),
        ("SBL_60_full", (323, 51, 14) if cal else (1033, 149, 74)),
    ]:
        if tuple(results[k][i] for i in ("TP", "FP", "FN")) != expected:
            raise RuntimeError("Reference replay differs: " + k)
    save(out, "predictions", traces)
    tmp = out / "finished_261230.tmp"
    tmp.write_text(json.dumps(results, indent=2, default=lambda v: v.tolist()))
    tmp.replace(out / "scores_261230.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", choices=["calibration", "validation"])
    p.add_argument("--out", type=Path, default=Path(__file__).parent / "runs_261230")
    a = p.parse_args()
    test()
    if a.gpu:
        run(a.gpu, a.out)
