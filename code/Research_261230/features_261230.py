"""Shallow layer CPU diagnostic, original checkpoint, no CUDA calls. Run under segmentation/."""

from pathlib import Path
import torch, json, numpy as np, sys
from PIL import Image
from torch.nn import functional as F
from mmseg.models.backbones.segman_encoder import BasicLayer, stem, VSSM
from mmseg.models.segmentors.joint_maritime_20261124 import ContrastAdapter


# CPU reference operations for the four raster scans in csm_triton.py, d_state=1.
def cross(self, x):
    a, b = x.flatten(2), x.transpose(2, 3).flatten(2)
    return torch.stack((a, b, a.flip(2), b.flip(2)), 1), None, None, None, None


def merge(self, x, *unused):
    b, k, d, h, w = x.shape
    a = x.flatten(3)
    u = a[:, :2] + a[:, 2:].flip(-1)
    return u[:, 0] + u[:, 1].reshape(b, d, w, h).transpose(2, 3).flatten(2)


def scan(self, u, delta, A, B, C, D, bias, **kw):
    assert A.size(1) == B.size(2) == C.size(2) == 1
    dt = F.softplus(delta + bias[None, :, None])
    a = (dt * A[:, 0][None, :, None]).exp()
    b, c = [t[:, :, 0].repeat_interleave(u.size(1) // t.size(1), dim=1) for t in (B, C)]
    z = dt * b * u
    state = torch.zeros_like(z[:, :, 0])
    y = torch.empty_like(u)
    for j in range(u.size(2)):
        state = state * a[:, :, j] + z[:, :, j]
        y[:, :, j] = c[:, :, j] * state + D * u[:, :, j]
    return y


def setup(net, sd, prefix):
    net.load_state_dict(
        {k[len(prefix) :]: v for k, v in sd.items() if k.startswith(prefix)}, strict=True
    )
    return net.eval()


@torch.no_grad()
def main(out):
    torch.set_num_threads(1)
    VSSM._cross_scan = cross
    VSSM._cross_merge = merge
    VSSM._selective_scan = scan
    test = torch.randn(1, 3, 5, 7)
    torch.testing.assert_close(
        merge(None, cross(None, test)[0].reshape(1, 4, 3, 5, 7)), 4 * test.flatten(2)
    )
    sd = torch.load(
        "outputs/segman_b_pixel_maritime_20261128/best_pixel_maritime_20261128.pth",
        map_location="cpu",
        mmap=True,
    )["state_dict"]
    print("loaded", flush=True)
    emb = setup(stem(embed_dim=96), sd, "backbone.patch_embed.")
    layer = setup(
        BasicLayer(
            embed_dim=96,
            depth=4,
            num_heads=4,
            window_size=11,
            ffn_dim=384,
            use_rpb=True,
            layerscale=True,
            drop_path=[0.0] * 4,
            image_size=(32, 32),
        ),
        sd,
        "backbone.layers.0.",
    )
    adapter = setup(ContrastAdapter(96), sd, "backbone.contrast_adapters.0.")
    root = Path("data/LaRS_20261119")
    xy = (55, 273, 183, 401)
    raw = Image.open(root / "val/images/inhouse_seq_191_00399.jpg").convert("RGB").crop(xy)
    x = (np.array(raw, dtype=np.float32) - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]
    before = layer(emb(torch.tensor(x, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)))
    after = adapter(before)
    data = {
        k: t.square().mean(1).sqrt()[0].numpy()
        for k, t in [("before", before), ("after", after), ("residual", after - before)]
    }
    assert np.isfinite(data["after"]).all() and data["residual"].max() > 0
    print("features", data["residual"].max())
    # Display the highest-instance-area annotated boat among the first 20 calibration frames.
    folder = Path("outputs/segman_b_scale_refine_20261127")
    ids = set(json.loads((folder / "split_20261127.json").read_text())["calibration"][:20])
    pan = json.loads((root / "train/panoptic_annotations.json").read_text())
    _, n, box = max(
        (a["area"], Path(r["file_name"]).stem, a["bbox"])
        for r in pan["annotations"]
        if Path(r["file_name"]).stem in ids
        for a in r["segments_info"]
        if a["category_id"] == 11 and not a.get("iscrowd")
    )
    q = np.load(folder / "cache_20261127" / (n + "_20261127.npz"))["q"]
    a, b, w, h = box
    crop = (slice(max(0, b - 80), b + h + 80, 2), slice(max(0, a - 80), a + w + 80, 2))
    batch = torch.tensor(q[:, :, crop[0], crop[1]].copy()).flatten(2).permute(2, 0, 1).float() / 255
    mlp = setup(
        torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.GELU(), torch.nn.Linear(32, 7)),
        sd,
        "pixel_fusion.project.",
    )
    weights = mlp(batch.flatten(1))[:, :4].softmax(1)
    assert torch.allclose(weights.sum(1), torch.ones(len(batch)), atol=1e-6)
    labels = np.array(Image.open(root / "train/semantic_masks" / (n + ".png")))[crop]
    data.update(
        weights=weights.T.reshape(4, *labels.shape).numpy(),
        obstacle=q[:, 0, crop[0], crop[1]],
        scene=n,
        box=box,
    )
    np.savez_compressed(out / "features_261230.npz", **data)
    print(n, box)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
