"""Chapter 4 fixed-step and controlled fog evaluation. Read-only inputs, separate outputs."""

import argparse, os, hashlib, sys, json, zipfile
from pathlib import Path
import numpy as np
import cv2
from analysis_261230 import H, rows, save


def verify(path):
    table = rows(H / "tables_261230/fog_views_261230.csv")
    pairs = {}
    with zipfile.ZipFile(path) as z:
        for r in table:
            raw = z.read("views_261230/" + r["file"])
            assert hashlib.sha256(raw).hexdigest() == r["file_sha256"]
            pairs.setdefault(r["source"], set()).add(r["t"])
    assert (
        len(pairs) == 49
        and len(table) == 196
        and all(v == {"1.0", "0.8", "0.6", "0.4"} for v in pairs.values())
    )
    return table


def run(mode, archive, output):
    os.environ["MPLBACKEND"] = "Agg"
    sys.path[:0] = [str(Path.cwd()), str(Path("tools").resolve())]
    import torch
    import train_joint_maritime_20261124 as old
    from eval_water_zoom_261129 import annotations, evaluator, score
    from supported_zoom_261129 import SupportedZoom

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required for model inference")
    assert old.ROOT.is_dir()
    val = old.ROOT / "val"
    root = output / (mode + "_261230")
    root.mkdir(parents=True, exist_ok=False)
    engines = {}
    results = []

    def add(k, n, mask):
        if k not in engines:
            engines[k] = evaluator(val)
        sem, pan = annotations(val, n)
        if len(results) % 20 == 0:
            print(mode, "predictions", len(results), k, n, flush=True)
        e = engines[k]
        f, _ = e.evaluate_image(mask, sem, pan, e.annotations[n], n)
        results.append(dict(method=k, image=n, **{field: int(f[field]) for field in ["TP", "FP", "FN"]}))

    with torch.no_grad():
        if mode == "fog":
            table = verify(archive)
            net = SupportedZoom()
            with zipfile.ZipFile(archive) as z:
                for r in table:
                    im = cv2.imdecode(
                        np.frombuffer(z.read("views_261230/" + r["file"]), np.uint8), cv2.IMREAD_COLOR
                    )
                    assert hashlib.sha256(im[:, :, ::-1].tobytes()).hexdigest() == r["rgb_sha256"]
                    n = r["source"]
                    assert (
                        hashlib.sha256((val / "semantic_masks" / (n + ".png")).read_bytes()).hexdigest()
                        == r["mask_sha256"]
                    )
                    ev = net.evidence(im)
                    for k in ("submitted", "confirmed60"):
                        add(k + "_t" + r["t"], n, ev[k])
        else:
            for m in ["control", "joint"]:
                ck = old.RUN / m / "latest_20261124.pth"
                state = torch.load(ck, map_location="cpu")
                assert state["step"] == 12000
                net = old.init_segmentor(old.model_cfg(m), None)
                net.load_state_dict(state["state_dict"], strict=True)
                del state
                net.eval()
                for n in (val / "image_list.txt").read_text().splitlines():
                    pred = old.inference_segmentor(net, str(val / "images" / (n + ".jpg")))[0]
                    add(m, n, pred.astype("uint8"))
                del net
    summary = {k: score(e) for k, e in engines.items()}
    if mode == "fixed":
        assert [summary["control"][k] for k in ("TP", "FP", "FN")] == [807, 457, 300]
    tmp = root / "finished_261230.tmp"
    tmp.write_text(json.dumps(summary, indent=2, default=lambda a: a.tolist()))
    save(root, "frames", results)
    tmp.replace(root / "results_261230.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", choices=["fixed", "fog"])
    p.add_argument("--archive", type=Path, default=H / "雾强度图像_261230.zip")
    p.add_argument("--out", type=Path, default=H / "runs_261230")
    args = p.parse_args()
    if args.gpu:
        run(args.gpu, args.archive, args.out)
    else:
        print("verified images", len(verify(args.archive)))
