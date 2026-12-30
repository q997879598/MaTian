"""Run from SegMAN/segmentation. Train two pixel heads on saved train predictions. CPU only."""

import argparse, sys, json
from pathlib import Path
import torch
import torch.nn.functional as F
import cv2
from PIL import Image
import numpy as np
from torch import nn

vendor = Path("outputs/segman_b_dynamic_detail_20261124/lars_evaluator")
sys.path.insert(0, str(vendor.resolve()))
from lars_eval import SemanticEvaluator, get_cfg

root = Path("data/LaRS_20261119/train")
run = Path("outputs/segman_b_scale_refine_20261127")
seed = 20261127


def engine():
    cfg = get_cfg(str(vendor / "configs/v1.0.0/lars_val_semantic_lbl.yaml")).clone()
    cfg.defrost()
    cfg.PATHS.DATASET_ROOT = str(root.resolve())
    cfg.freeze()
    return SemanticEvaluator(cfg)


def read(n):
    with np.load(run / "cache_20261127" / (n + "_20261127.npz")) as f:
        q = f["q"]
    return (
        q,
        np.array(Image.open(root / "semantic_masks" / (n + ".png"))),
        np.array(Image.open(root / "panoptic_masks" / (n + ".png")).convert("RGB")),
    )


def sample(i, n):
    # Match the five pixel pools and draws in train_scale_refine_20261127.py.
    rng = np.random.default_rng(seed + i)
    q, sem, pan = read(n)
    valid = sem < 3
    edge = cv2.morphologyEx((sem == 1).astype("uint8"), cv2.MORPH_GRADIENT, np.ones((9, 9), "uint8")) > 0
    pools = [
        (valid, 600),
        (valid & edge, 500),
        (valid & (q[:, :3].max(1).min(0) < 210), 260),
        ((pan[:, :, 0] >= 11) & (sem == 0), 160),
        ((sem == 1) & (q[:, 0].max(0) >= 65), 220),
    ]
    ids = []
    for mask, k in pools:
        idx = np.flatnonzero(mask)
        ids.append(rng.choice(idx, min(k, len(idx)), replace=False))
    y, x = np.unravel_index(np.unique(np.concatenate(ids)), sem.shape)
    return q[:, :, y, x].transpose(2, 0, 1), sem[y, x]


class Head(nn.Module):
    def __init__(self, subtype):
        super().__init__()
        self.subtype = subtype
        self.project = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 7))
        nn.init.zeros_(self.project[-1].weight)
        nn.init.zeros_(self.project[-1].bias)

    def forward(self, x):
        if not self.subtype:
            x = x.clone()
            x[:, :, 3] = 0
        out = self.project(x.flatten(1))
        w = out[:, :4].softmax(1)
        scores = (w.unsqueeze(-1) * x[:, :, :3]).sum(1)
        return scores.clamp_min(1e-5).log() + 0.9 * out[:, 4:].tanh(), w


def fit(names, heads):
    arrays = []
    for i, n in enumerate(names):
        arrays.append(sample(i, n))
        if i % 100 == 0:
            print("sample", i, flush=True)
    pix, tar = map(np.concatenate, zip(*arrays))
    assert len(tar) == 1318275
    x, y = torch.from_numpy(pix), torch.from_numpy(tar).long()
    opt = torch.optim.AdamW(
        [p for m in heads.values() for p in m.parameters()], lr=0.002, weight_decay=0.006
    )
    for step in range(1400):
        ids = torch.randint(len(y), (1536,))
        batch = x[ids].float() / 255
        loss = sum(F.cross_entropy(m(batch)[0], y[ids]) for m in heads.values())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step == 999:
            opt.param_groups[0]["lr"] = 0.0006
        if step % 350 == 0:
            print("step", step, loss.item(), flush=True)


@torch.no_grad()
def score(names, heads, out):
    engines = {k: engine() for k in heads}
    for i, n in enumerate(names):
        q, sem, pan = read(n)
        h, w = sem.shape
        x = torch.from_numpy(q.reshape(4, 4, -1)).permute(2, 0, 1)
        for k, m in heads.items():
            mask = torch.empty(h * w, dtype=torch.uint8)
            for offset in range(0, h * w, 65536):
                logits, _ = m(x[offset : offset + 65536].float() / 255)
                mask[offset : offset + 65536] = logits.argmax(1).byte()
            e = engines[k]
            e.evaluate_image(mask.reshape(h, w).numpy(), sem, pan, e.annotations[n], n)
        if i % 20 == 0:
            print("evaluate", i, flush=True)
    stats = {}
    for k, e in engines.items():
        stats[k] = {**e.iou.summary(), **e.maritime_metrics.summary()}
    (out / "pixel_scores_261230.json").write_text(
        json.dumps(
            dict(seed=seed, fit=794, pixels=1318275, calibration=len(names), steps=1400, scores=stats),
            indent=2,
            default=lambda a: a.tolist(),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(seed)
    s = json.loads((run / "split_20261127.json").read_text())
    assert (
        len(s["fit"]) == 794
        and len(s["calibration"]) == 225
        and not set(s["fit"]) & set(s["calibration"])
    )
    heads = {"all16": Head(True), "no_subtype": Head(False)}
    heads["no_subtype"].load_state_dict(heads["all16"].state_dict())
    ck = args.output / "heads_261230.npz"
    if args.resume:
        with np.load(ck) as f:
            for k, m in heads.items():
                m.load_state_dict({a: torch.from_numpy(f[k + "." + a]) for a in m.state_dict()})
    else:
        fit(s["fit"], heads)
        np.savez(
            ck, **{k + "." + a: t.numpy() for k, m in heads.items() for a, t in m.state_dict().items()}
        )
    score(s["calibration"], heads, args.output)
