"""Chapter 4 controlled runs. Defaults to CPU checks only. Run from SegMAN/segmentation."""

from pathlib import Path
import os

os.environ["MPLBACKEND"] = "Agg"
import csv, gzip, json, sys, argparse, hashlib
from types import MethodType
import torch, cv2
from torch import nn
from torch.nn import functional as F

sys.path[:0] = [str(Path.cwd()), str(Path("tools").resolve())]
import train_joint_maritime_20261124 as old
from mmseg.models.segmentors.joint_maritime_20261124 import ContrastAdapter, JointMaritime20261124

H = Path(__file__).resolve().parent
# contrast, four-logit head, subtype losses, synthetic pairs
ARMS = dict(
    A=(0, 0, 0, 1), B=(1, 0, 0, 1), C=(0, 1, 1, 1), D=(1, 1, 1, 1), E=(1, 1, 0, 1), Dclear=(1, 1, 1, 0)
)


class Matched(old.MaritimeScenes):
    def __init__(self, count, with_fog):
        super().__init__(count)
        # Keep the set of keys and the random draw. Change only the file opened.
        if not with_fog:
            self.fog_paths = {n: old.ROOT / "train/images" / (n + ".jpg") for n in self.fog_paths}


def configure(model, arm):
    contrast, four, aux, _ = ARMS[arm]
    if arm == "B":
        model.backbone.contrast_adapters = nn.ModuleList(
            [ContrastAdapter(c) for c in model.decode_head.in_channels[:2]]
        ).to(next(model.parameters()).device)
        model.extract_feat = MethodType(JointMaritime20261124.extract_feat, model)
    if arm == "C":
        model.backbone.contrast_adapters = nn.ModuleList([nn.Identity(), nn.Identity()])
    assert bool(
        sum(
            p.numel() for p in getattr(model.backbone, "contrast_adapters", nn.ModuleList()).parameters()
        )
    ) == bool(contrast)
    assert hasattr(model.decode_head, "four_logits") == bool(four)
    return model


def loss(model, x, t, arm):
    if arm != "E":
        return old.compute_loss(model, x, t, ARMS[arm][2])
    # Keep identical order of interpolation and logaddexp; only remove both auxiliaries.
    y = t[:, 0].long()
    raw = model.decode_head.four_logits(model.extract_feat(x))
    logits = model.decode_head.merge(
        F.interpolate(raw, y.shape[-2:], mode="bilinear", align_corners=False)
    )
    ce = F.cross_entropy(logits, y, ignore_index=255, reduction="none")
    w = (y != 255).float() * (1 + 2 * (t[:, 1] == 1).float())
    return (ce * w).sum() / w.sum().clamp_min(1)


def verify(out):
    from mmseg.models import build_segmentor

    pairs = Matched(24000, True)
    clear = Matched(24000, False)
    raw = gzip.decompress((out / "sampling_csv_261230.gz").read_bytes())
    assert hashlib.sha256(raw).hexdigest() == json.loads((out / "fog_261230.json").read_text())["sha256"]
    data = list(csv.DictReader(raw.decode().splitlines()))
    seen = set()
    changed = 0
    for r in data:
        group = (r["pool"], r["paired_fog_on"])
        if group in seen:
            continue
        seen.add(group)
        i = int(r["index"])
        a, b = pairs[i]
        c, d = clear[i]
        assert torch.equal(b, d)
        assert torch.equal(a, c) == (r["paired_fog_on"] == "0")
        changed += int(not torch.equal(a, c))
    assert changed
    import gc

    del pairs, clear, a, b, c, d, data
    gc.collect()
    report = {}
    for arm in ARMS:
        torch.manual_seed(old.SEED)
        cfg = old.model_cfg("joint" if ARMS[arm][1] else "control")
        cfg.model.backbone.pretrained = None
        m = configure(build_segmentor(cfg.model), arm)
        new = [
            p.numel()
            for k, p in m.named_parameters()
            if any(x in k for x in ["contrast_adapters", "detail_fusion", "refine."])
        ]
        report[arm] = dict(parameters=sum(p.numel() for p in m.parameters()), new=sum(new))
        del m
        gc.collect()
        print(arm, report[arm], flush=True)
    assert report["B"]["new"] + report["C"]["new"] == report["D"]["new"] == 121892
    (out / "factorial_check_261230.json").write_text(
        json.dumps(
            dict(arms=report, sampled=len(seen), changed=changed, labels_identical=True), indent=2
        )
    )
    print(report)


def train(arm, out):
    import math, time, datetime
    from torch.utils.data import DataLoader

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required, use --check for CPU validation")
    run = out / (arm + "_261230")
    run.mkdir(parents=True, exist_ok=True)
    if (run / "validation_261230.json").exists():
        raise SystemExit("Existing result, use another output path.")
    resume = run / "resume_261230.pth"
    source_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    def store(value, dest):
        tmp = dest.with_suffix(".tmp")
        torch.save(value, tmp)
        tmp.replace(dest)

    torch.manual_seed(old.SEED)
    cfg = old.model_cfg("joint" if ARMS[arm][1] else "control")
    m = configure(old.init_segmentor(cfg, old.INIT), arm)
    parent = torch.load(old.INIT, map_location="cpu")["state_dict"]
    fresh = lambda n: any(x in n for x in ("contrast_adapters", "detail_fusion", "refine."))
    assert all(torch.equal(t.cpu(), parent[k]) for k, t in m.state_dict().items() if not fresh(k))
    del parent
    groups = [[], [], []]
    for k, t in m.named_parameters():
        groups[2 if fresh(k) else int(not k.startswith("backbone."))].append(t)
    lrs = [8e-6, 3e-5, 1.5e-4]
    opt = torch.optim.AdamW([dict(params=g, lr=lr) for g, lr in zip(groups, lrs)], weight_decay=0.01)
    ds = Matched(24000, ARMS[arm][3])
    start = 0
    history = []
    if resume.is_file():
        state = torch.load(resume, map_location="cpu")
        if (state["arm"], state["code"]) != (arm, source_hash):
            raise RuntimeError("resume provenance mismatch")
        m.load_state_dict(state["state_dict"], strict=True)
        opt.load_state_dict(state["optimizer"])
        start = state["step"]
        history = state["history"]
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        del state
        print("restored", arm, start, flush=True)
    loader = DataLoader(
        torch.utils.data.Subset(ds, range(2 * start, 24000)),
        batch_size=2,
        num_workers=4,
        pin_memory=True,
        generator=torch.Generator().manual_seed(old.SEED),
    )
    selection = old.calibration_sample()
    tic = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    m.train()
    for step, (images, labels) in enumerate(loader, start + 1):
        factor = min(1.0, step / 250) * (0.05 + 0.95 * (1 + math.cos(math.pi * step / 12000)) / 2)
        for g, lr in zip(opt.param_groups, lrs):
            g["lr"] = lr * factor
        opt.zero_grad(set_to_none=True)
        value = loss(m, images.cuda(), labels.cuda(), arm)
        value.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 5.0, error_if_nonfinite=True)
        opt.step()
        if step == start + 1 or step % 100 == 0:
            torch.cuda.synchronize()
            per_step = (time.monotonic() - tic) / (step - start)
            finish = datetime.datetime.now(
                datetime.timezone(datetime.timedelta(hours=8))
            ) + datetime.timedelta(seconds=per_step * (12000 - step))
            print(
                arm,
                step,
                "/12000",
                "loss",
                round(value.item(), 5),
                "seconds/step",
                round(per_step, 4),
                "ETA CST (before validation)",
                finish.isoformat(timespec="seconds"),
                "peak MiB",
                round(torch.cuda.max_memory_allocated() / 2**20),
                flush=True,
            )
        if step % 4000 == 0:
            scores = old.assess(m, old.ROOT / "train", selection)
            history.append(dict(step=step, **scores))
            store(dict(state_dict=m.state_dict(), arm=arm, step=step), run / f"step{step}_261230.pth")
            (run / "selection_261230.json").write_text(json.dumps(history, indent=2))
            print("selection", step, scores, flush=True)
            m.train()
        if step % 500 == 0:
            store(
                dict(
                    state_dict=m.state_dict(),
                    optimizer=opt.state_dict(),
                    arm=arm,
                    code=source_hash,
                    history=history,
                    step=step,
                    cpu_rng=torch.get_rng_state(),
                    gpu_rng=torch.cuda.get_rng_state(),
                ),
                resume,
            )
    chosen = max(history, key=lambda s: s["Q"])["step"]
    root = old.ROOT / "val"
    names = (root / "image_list.txt").read_text().splitlines()
    fog = old.fog_names(root)
    stats = {}
    for step in sorted({chosen, 12000}):
        m.load_state_dict(torch.load(run / f"step{step}_261230.pth", map_location="cpu")["state_dict"])
        stats[step] = {
            k: old.assess(m, root, [n for n in names if test(n)])
            for k, test in [
                ("all", lambda n: True),
                ("fog", lambda n: n in fog),
                ("unmarked", lambda n: n not in fog),
            ]
        }
    tmp = run / "finished_261230.tmp"
    tmp.write_text(json.dumps(dict(selected=chosen, scores=stats), indent=2))

    tmp.replace(run / "validation_261230.json")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    g = a.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--train", choices=ARMS)
    a.add_argument("--out", type=Path, default=H / "tables_261230")
    args = a.parse_args()
    cv2.setNumThreads(1)
    if args.check:
        verify(args.out)
    else:
        train(args.train, args.out)
