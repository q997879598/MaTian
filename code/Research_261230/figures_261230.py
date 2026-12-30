"""Chapter figures. Render using Graphviz and matplotlib with Noto Sans CJK SC."""

from analysis_261230 import H, rows
import numpy as np, subprocess
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

D = H / "figures_261230"
T = H / "tables_261230"
D.mkdir(exist_ok=True)
blue, teal, orange, grey = "#224967", "#027B78", "#C05C26", "#657b8c"
plt.rcParams.update(
    {
        "font.family": ["Noto Sans CJK JP", "DejaVu Sans"],
        "font.size": 10,
        "text.color": blue,
        "axes.labelcolor": blue,
        "axes.titlecolor": blue,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#bccbd4",
        "xtick.color": blue,
        "ytick.color": blue,
    }
)


def graph(file, nodes, edges, vertical=False):
    a = (
        "digraph G {graph [rankdir="
        + ("TB" if vertical else "LR")
        + ', pad=.22, nodesep=.27,ranksep=.38,bgcolor="white"]; node [shape=box,style="filled,rounded",fontname="Noto Sans CJK SC",fontsize=13,margin=".17,.13",color="#B7CDD6",fillcolor="#F2F7FA",fontcolor="#173B53"]; edge [color="#527588",arrowsize=.62,penwidth=1.3];'
    )
    for i, t in enumerate(nodes):
        style = ""
        if t.startswith("+"):
            style = ',color="#5CB4AE",fillcolor="#DEF4EE",fontcolor="#005F57"'
        if t.startswith("!"):
            style = ',color="#D59F72",fillcolor="#FFF3E4",fontcolor="#874310"'
        a += 'n%d [label="%s"%s];' % (i, t.lstrip("+!").replace("|", r"\n"), style)
    for chain in edges:
        a += " -> ".join("n" + str(i) for i in chain) + ";"
    subprocess.run(
        ["dot", "-Tpng", "-Gdpi=210", "-o", str(D / (file + "_261230.png"))],
        input=(a + "}").encode(),
        check=True,
    )


graph(
    "route",
    [
        "单幅 RGB 图像|雾天低对比度 · 水面小目标",
        "训练数据|LaRS + ADE 水域子集|同场景配对雾视图",
        "+改进 SegMAN-B|浅层增强与细节解码",
        "+多尺度与三分支|水面候选局部复核",
        "三类掩膜|障碍物 · 水面 · 天空",
        "接水点与水面投影|外部标定 · 航速围栏",
        "+联合扰动|稳定 · 跨区 · 无法定位",
        "!分割层验证|来源组配对 · 尺度误差",
        "!系统层验证|像素偏差 · 采样时延|独立距离参考待补",
    ],
    [[0, 2, 3, 4, 5, 6, 8], [1, 2], [4, 7, 8]],
    True,
)
graph(
    "chapters",
    [
        "第1章|问题与假设",
        "第2章|联合单分支模型",
        "第3章|融合与局部复核",
        "第4章|分割实验与失败分析",
        "第5章|单帧定位与可靠性",
        "+第6章|结论与适用边界",
    ],
    [[0, 1, 2, 3, 5], [2, 4, 5], [1, 3]],
)
graph(
    "network",
    [
        "RGB|H × W × 3",
        "+阶段 1 · 增强|1/4 · 96 通道",
        "+阶段 2 · 增强|1/8 · 160 通道",
        "阶段 3|1/16 · 364 通道",
        "阶段 4|1/32 · 560 通道",
        "语义上下文|1/8 · 180 通道",
        "+细节解码|1/4 · 4 通道",
        "合并障碍物子类|恢复原图 · 3 类",
        "!训练期|三类监督 + 条件子类 CE|+ 实例类 Dice",
    ],
    [[0, 1, 2, 3, 4, 5, 6, 7], [1, 6], [2, 6], [2, 5], [3, 5], [6, 8]],
    True,
)
graph(
    "contrast",
    [
        "输入 X|C = 96 或 160",
        "1 × 1 降维|C → 32",
        "+局部标准化|5 × 5 均值与方差|标准差分母加 0.1",
        "逐通道卷积|3 × 3 · GELU",
        "1 × 1 升维|32 → C · 零初始化",
        "+残差相加|空间分辨率不变",
    ],
    [[0, 1, 2, 3, 4, 5], [0, 5]],
)
graph(
    "decoder",
    [
        "C1 · 96 通道",
        "C2 · 160 通道",
        "上下文 · 180 通道",
        "+分别投影 48 通道|1 × 1 · GN · GELU|双线性对齐至 1/4",
        "拼接 144 通道|3 × 3 → 64 · GN · GELU|1 × 1 → 4",
        "三类粗预测|障碍物分为两份|各减 ln 2",
        "+逐点相加|背景障碍 · 水 · 天 · 实例障碍",
        "障碍物 logaddexp|输出三类",
        "!LaRS 子类监督|ADE 只参与语义监督",
    ],
    [[0, 3, 4, 6, 7], [1, 3], [2, 3], [2, 5, 6, 8]],
    True,
)
graph(
    "fusion",
    [
        "原图",
        "改进 SegMAN-B|四个尺度 × 四维",
        "+16 → 32 → 7|四个尺度权重与三项校正",
        "DINOv2-B/14|合并为三类",
        "DINOv2-L/14|全图与四角视图",
        "+概率合成|0.286 / 0.364 / 0.350",
        "L/14 九块局部证据|38% 宽高 · 加窗",
        "+水面新增连通域|相邻补全或孤立筛选",
        "原图三类标签",
    ],
    [[0, 1, 2, 5, 7, 8], [0, 3, 5], [0, 4, 5], [4, 6, 7]],
    True,
)


def finish(fig, name):
    fig.savefig(D / (name + "_261230.png"), dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)


f = np.load(T / "features_261230.npz")
fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), layout="constrained")
a, b = f["before"], f["after"]
for ax, arr, title in zip(axes, [a, b, f["residual"]], ["增强前", "增强后", "残差幅度（单独色标）"]):
    kw = dict(vmin=min(a.min(), b.min()), vmax=max(a.max(), b.max())) if ax != axes[2] else dict(vmin=0)
    im = ax.imshow(arr, cmap="viridis", **kw)
    ax.set_title(title)
    ax.axis("off")
    if ax != axes[2]:
        ax.add_patch(plt.Rectangle((10.5, 14), 9.75, 3, fill=False, edgecolor="white", lw=1.2))
    fig.colorbar(im, ax=ax, shrink=0.69)
fig.suptitle("第一阶段输出的通道均方根  ·  同一雾景船体局部，白框为标注框")
finish(fig, "feature")
fig, axes = plt.subplots(2, 3, figsize=(11, 4.1), layout="constrained")
for i, ax in enumerate(axes.flat):
    if i < 4:
        arr = f["weights"][i]
        kw = dict(cmap="viridis", vmin=0, vmax=0.55)
    elif i == 4:
        arr = np.ptp(f["obstacle"].astype(float) / 255, axis=0)
        kw = dict(cmap="inferno", vmin=0, vmax=1)
    else:
        arr = np.argmax(f["weights"], axis=0)
        kw = dict(cmap="Set2", vmin=0, vmax=3)
    im = ax.imshow(arr, **kw)
    ax.set_title(
        [
            "512 × 384",
            "768 × 576",
            "1280 × 960",
            "1664 × 1248",
            "四尺度障碍物概率极差",
            "权重最大尺度（序号 1 至 4）",
        ][i]
    )
    ax.axis("off")
    cb = fig.colorbar(im, ax=ax, shrink=0.72)
    if i == 5:
        cb.set_ticks([0, 1, 2, 3], labels=[1, 2, 3, 4])
fig.suptitle("像素级融合权重与尺度分歧  ·  " + str(f["scene"]) + "  ·  训练内校准样例")
finish(fig, "weights")
fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9), layout="constrained")
base = rows(T / "paired_261230.csv")
for i, (n, title) in enumerate(
    [
        ("all", "全部"),
        ("water=sea_like", "海湖型"),
        ("water=river_like", "河道型"),
        ("fog=1", "标记雾景"),
    ]
):
    row = next(r for r in base if r["stratum"] == n)
    l, x, u = [float(row[k]) for k in ["lo", "delta", "hi"]]
    axes[0].plot([l, u], [3 - i] * 2, color=teal, lw=3)
    axes[0].scatter(x, 3 - i, s=48, c=blue, zorder=4)
    axes[0].text(u + 0.12, 3 - i, f"{x:+.2f}", va="center")
axes[0].set(
    yticks=[3, 2, 1, 0],
    yticklabels=["全部", "海湖型", "河道型", "标记雾景"],
    xlabel="F1 变化（百分点）",
    xlim=(-2, 7.3),
    ylim=(-0.6, 3.6),
    title="来源组配对差值与 95% 自助区间",
)
axes[0].axvline(0, color=grey, ls=":", lw=1)
s = rows(T / "size_261230.csv")
for j, (k, label, col) in enumerate([("tp", "正确检出净增", teal), ("fp", "误报净增", orange)]):
    bars = axes[1].bar(
        np.arange(5) + (j - 0.5) * 0.38,
        [int(s[i + 5][k]) - int(s[i][k]) for i in range(5)],
        0.38,
        label=label,
        color=col,
    )
    axes[1].bar_label(bars, padding=2)
axes[1].set(
    xticks=np.arange(5),
    xticklabels=["≤16", "16–32", "32–64", "64–128", ">128"],
    ylim=(0, 38),
    title="局部复核引起的目标计数变化",
    xlabel="外接框对角线（px，右端点计入本组）",
)
axes[1].legend(frameon=False)
finish(fig, "effect")
fig, axes = plt.subplots(2, 2, figsize=(9, 5.7), layout="constrained")
scores = {r["method"]: r for r in rows(T / "calibration_261230.csv")}
for ax, metric, title in zip(
    axes.flat, ["Pr", "Re", "F1", "FP"], ["精确率（%）", "召回率（%）", "F1（%）", "误报数"]
):
    for k, label, c in [
        ("zoom", "原始放大", grey),
        ("growth", "仅相邻补全", orange),
        ("confirmed", "相邻及筛选", teal),
    ]:
        ax.plot(
            [0, 0.35, 0.6],
            [float(scores[m][metric]) for m in ["submitted", k + "35", k + "60"]],
            "-o",
            color=c,
            label=label,
        )
    ax.set(xticks=[0, 0.35, 0.6], title=title, xlabel="复核强度")
    ax.grid(axis="y", alpha=0.2)
fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside upper center", frameon=False, ncol=3)
finish(fig, "strength")
fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.7), layout="constrained")
sel = sorted(
    [r for r in rows(T / "frames_261230.csv") if int(r["dFP"]) > 0], key=lambda r: -int(r["dFP"])
)[:6]
axes[0].barh(np.arange(6) + 0.18, [int(r["FP0"]) for r in sel], 0.34, color=grey, label="复核前")
axes[0].barh(np.arange(6) - 0.18, [int(r["FP1"]) for r in sel], 0.34, color=orange, label="复核后")
axes[0].set(
    yticks=np.arange(6),
    yticklabels=[r["image"] for r in sel],
    title="误报净增帧（按增量排序，取前六）",
    xlabel="FP（个）",
)
axes[0].invert_yaxis()
axes[0].legend(frameon=False)
contact = [r for r in rows(T / "contacts_261230.csv") if r["control_dv"] and r["joint_dv"]]
axes[1].scatter(
    [abs(int(r["control_dv"])) for r in contact],
    [abs(int(r["joint_dv"])) for r in contact],
    alpha=0.42,
    c=teal,
)
axes[1].plot([0, 31], [0, 31], ":", color=grey)
axes[1].annotate(
    "yt095_00_00138\n0 → 10 px",
    xy=(0, 10),
    xytext=(4, 19),
    arrowprops={"arrowstyle": "->", "color": orange},
    color=orange,
)
axes[1].set(title="共同匹配目标的纵向绝对偏差", xlabel="原始对照（px）", ylabel="联合模型（px）")
finish(fig, "failures")
fig, ax = plt.subplots(figsize=(8.8, 3), layout="constrained")
table = rows(T / "projections_261230.csv")
left = np.zeros(4)
for state, c in [("分区稳定", teal), ("可能跨区", orange), ("无法可靠定位", grey)]:
    counts = np.array(
        [
            sum(r["method"] == m and r["state"] == state for r in table)
            for m in ["direct", "point", "horizon", "joint"]
        ]
    )
    bars = ax.barh(range(4), counts, left=left, color=c, label=state, height=0.66)
    ax.bar_label(
        bars, labels=[str(int(i)) if i else "" for i in counts], label_type="center", color="white"
    )
    left += counts
ax.set(
    yticks=np.arange(4),
    yticklabels=["基准投影", "接水点 ±2 px", "地平线 ±1% 图高", "联合扰动"],
    xlabel="代表点数（28 帧，示例标定）",
)
ax.invert_yaxis()
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.21), ncol=3, frameon=False)
finish(fig, "zones")


def contact_shape(seg):
    from PIL import Image

    frame = "yt095_00_00138"
    r = next(
        r for r in rows(T / "contacts_261230.csv") if r["image"] == frame and r["instance"] == "65547"
    )
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.25), layout="constrained")
    x, y, w, h = [int(r[k]) for k in ("x", "y", "width", "height")]
    v = int(r["v_ref"])
    for ax, k, label in zip(axes, ["control", "joint"], ["原始对照", "联合模型"]):
        m = np.array(
            Image.open(
                seg / "outputs/segman_b_joint_maritime_20261124" / k / "predictions" / (frame + ".png")
            )
        )
        xx = np.arange(x - 30, x + w + 30)
        yy = np.arange(y - 26, y + h + 32)
        ax.contour(xx, yy, (m[yy[:, None], xx] == 0).astype(float), [0.5], colors=blue, linewidths=1.4)
        ax.axhline(v, color=teal, ls="--", label="参考纵坐标")
        ax.axhline(int(r[k]), color=orange, ls=":", lw=2, label="预测纵坐标")
        ax.set_ylim(yy[-1], yy[0])
        ax.set_aspect("equal")
        ax.set(title=label + "   v = " + r[k] + " px", xlabel="u（px）", ylabel="v（px）")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", frameon=False, ncol=2)
    finish(fig, "contact_failure")


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser()
    p.add_argument("--seg", type=Path)
    args = p.parse_args()
    if args.seg:
        contact_shape(args.seg)
