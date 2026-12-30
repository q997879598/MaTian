"""AutoDL GPU experiment queue. Plan/status never import the model or start training."""

from pathlib import Path
import argparse, sys, subprocess as sp, os, json, time, datetime, shutil, fcntl, hashlib, csv

H = Path(__file__).resolve().parent
SEG = H.parent / "SegMAN/segmentation"
OUT = H / "runs_261230"
PY = Path("/root/miniconda3/envs/segman/bin/python")
if not os.access(PY, os.X_OK):
    PY = Path(sys.executable)
SCRIPT = Path(__file__).resolve()
P0 = ["calibration", "validation", "fixed", "fog"]
P1 = ["D", "Dclear", "B", "C"]
P2 = ["E", "A"]
STAGES = {"core": P0 + P1, "eval": P0, "train": P1, "extra": P2, **{k: [k] for k in P0 + P1 + P2}}
ENV = dict(
    os.environ,
    CUDA_DEVICE_ORDER="PCI_BUS_ID",
    MPLBACKEND="Agg",
    PYTHONDONTWRITEBYTECODE="1",
    PYTHONUNBUFFERED="1",
    PYTHONPATH=str(SEG)
    + os.pathsep
    + str(SEG / "tools")
    + os.pathsep
    + os.environ.get("PYTHONPATH", ""),
    OMP_NUM_THREADS="2",
    OPENBLAS_NUM_THREADS="1",
    MPLCONFIGDIR=str(OUT / "mpl_261230"),
)


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(
        timespec="seconds"
    )


def result(j):
    return (
        OUT
        / (j + "_261230")
        / (
            "scores_261230.json"
            if j in P0[:2]
            else "results_261230.json"
            if j in P0
            else "validation_261230.json"
        )
    )


def complete(j):
    f = result(j)
    if not f.is_file():
        return False
    a = json.loads(f.read_text())
    if j in P0[:2]:
        return "SBL" in a and "SBL_60_full" in a
    if j in P0:
        return len(a) == (2 if j == "fixed" else 8)
    return "12000" in a["scores"] and str(a["selected"]) in a["scores"]


def command(j):
    name = "branches" if j in P0[:2] else "replay_eval" if j in P0 else "factorial"
    return [
        str(PY),
        "-Bu",
        str(H / (name + "_261230.py")),
        "--gpu" if j in P0 else "--train",
        j,
        "--out",
        str(OUT),
    ]


def paths(todo):
    need = [SEG / "outputs/segman_b_dynamic_detail_20261124/lars_evaluator/lars_eval/evaluator.py"]
    for part in ["val", "train"]:
        data = SEG / "data/LaRS_20261119" / part
        need.extend(
            data / z
            for z in [
                "image_list.txt",
                "images",
                "semantic_masks",
                "panoptic_masks",
                "panoptic_annotations.json",
                "image_annotations.json",
            ]
        )
    if any(j in todo for j in ["calibration", "validation", "fog"]):
        m = SEG / "outputs/segman_native_detail_261129/coarse_blind_manifest_261129.json"
        need.extend([m, m.parent / "split_native_261129.json"])
        if m.exists():
            need.extend(SEG / f for f in json.loads(m.read_text())["model"]["weights"])
    if "fixed" in todo:
        need.extend(
            SEG / "outputs/segman_b_joint_maritime_20261124" / a / "latest_20261124.pth"
            for a in ["control", "joint"]
        )
    if "fog" in todo:
        need.extend([H / "雾强度图像_261230.zip", H / "tables_261230/fog_views_261230.csv"])
    if any(j in todo for j in P1 + P2):
        need.extend(
            SEG / f
            for f in [
                "data/MaTianTrain/manifest_20261120.csv",
                "data/MaTianTrain/images",
                "data/MaTianTrain/masks",
                "data/MaSTr1325_Fog/images",
                "outputs/segman_b_matian_control_20261120/best_mIoU_iter_1200.pth",
                "outputs/segman_b_dynamic_detail_20261124/split_20261124.json",
            ]
        )
    return need


def check(todo, gpu):
    missing = [str(p) for p in paths(todo) if not p.exists()]
    if missing:
        raise SystemExit("缺少实验输入\n" + "\n".join(missing))
    for split, n in [("val", 198), ("train", 2605)]:
        ids = (SEG / "data/LaRS_20261119" / split / "image_list.txt").read_text().splitlines()
        if len(ids) != n or len(set(ids)) != n:
            raise SystemExit("划分数量异常 " + split)
    free = shutil.disk_usage(H).free / 2**30
    print(
        "可用空间 %.2f GiB。每个 12,000 步训练组预计保留约 1.2 GiB，另需临时写入空间。" % free,
        flush=True,
    )
    if gpu:
        probe = """import torch,sys
if not torch.cuda.is_available():sys.exit('未检测到 CUDA，已停止。不会改用 CPU 跑实验。')
print(torch.__version__,torch.cuda.get_device_name(0),torch.cuda.get_device_capability(0))
if not torch.cuda.is_bf16_supported():sys.exit('原分支需要 BF16。')
import mmcv,mmseg,natten,selective_scan_cuda_oflex,cv2
from train_joint_maritime_20261124 import model_cfg
from supported_zoom_261129 import SupportedZoom
print('imports ok')"""
        rc = sp.call([str(PY), "-Bc", probe], cwd=SEG, env=ENV)
        if rc:
            raise SystemExit(rc)
    print("输入路径与列表检查通过", flush=True)


def report():
    values = []
    for j in P0 + P1 + P2:
        if not complete(j):
            continue
        a = json.loads(result(j).read_text())
        if j in P0:
            items = a.items()
        else:
            items = [
                (str(step) + "_" + part, m)
                for step, parts in a["scores"].items()
                for part, m in parts.items()
            ]
        for k, r in items:
            values.append(
                dict(
                    task=j,
                    method=k,
                    selected_step=a.get("selected", ""),
                    **{
                        f: r.get(f, "")
                        for f in (
                            "TP",
                            "FP",
                            "FN",
                            "Pr",
                            "Re",
                            "F1",
                            "mIoU",
                            "WE_acc",
                            "Q",
                            "tiny_Re",
                            "tiny_F1",
                        )
                    },
                )
            )
    if values:
        tmp = OUT / "summary_261230.tmp"
        with tmp.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(values[0]))
            w.writeheader()
            w.writerows(values)
        tmp.replace(OUT / "summary_261230.csv")


def state(stage, j, status, **more):
    tmp = OUT / "state_261230.tmp"
    tmp.write_text(
        json.dumps(
            dict(stage=stage, task=j, state=status, time=now(), pid=os.getpid(), **more),
            ensure_ascii=False,
            indent=2,
        )
    )
    tmp.replace(OUT / "state_261230.json")


def run(stage):
    with (OUT / "queue_261230.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("已有实验队列在运行")
        for j in STAGES[stage]:
            if complete(j):
                print("跳过已完成实验", j, flush=True)
                continue
            f = result(j)
            if j in P0 and f.parent.exists():
                # Never remove results from a partial evaluation. Re-evaluate the current split.
                f.parent.rename(OUT / (j + "_partial_" + str(time.time_ns()) + "_261230"))
            state(
                stage,
                j,
                "running",
                script_sha256=hashlib.sha256(Path(command(j)[2]).read_bytes()).hexdigest(),
            )
            print(now(), "开始", j, flush=True)
            rc = sp.call(command(j), cwd=SEG, env=ENV, pass_fds=(lock.fileno(),))
            if rc or not complete(j):
                state(stage, j, "failed", returncode=rc)
                raise SystemExit("任务未完成 " + j + "，已停止队列，请查看日志")
            report()
            print(now(), "完成", j, flush=True)
        state(stage, "", "completed")
        print(now(), "队列结束，未执行关机", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "action",
        choices=["plan", "files", "check", "start", "status", "worker"],
        nargs="?",
        default="plan",
    )
    p.add_argument("--stage", choices=STAGES, default="core")
    a = p.parse_args()
    js = STAGES[a.stage]
    if a.action == "status":
        f = OUT / "state_261230.json"
        print(f.read_text() if f.exists() else "未启动")
        log = OUT / "queue_261230.log"
        if log.exists():
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 8192))
                print("\n".join(stream.read().decode(errors="replace").splitlines()[-12:]))
        return
    if a.action == "worker":
        run(a.stage)
        return
    todo = [j for j in js if not complete(j)]
    print("队列", a.stage, " → ".join(todo) or "已全部完成", flush=True)
    if a.action == "plan":
        for j in todo:
            print(" ".join(command(j)))
        return
    if not todo:
        return
    check(todo, a.action != "files")
    if a.action != "start":
        return
    OUT.mkdir(exist_ok=True, parents=True)
    log = OUT / "queue_261230.log"
    with log.open("ab") as f:
        proc = sp.Popen(
            [str(PY), "-Bu", str(SCRIPT), "worker", "--stage", a.stage],
            stdin=sp.DEVNULL,
            stdout=f,
            stderr=sp.STDOUT,
            cwd=SEG,
            env=ENV,
            start_new_session=True,
        )
    time.sleep(1)
    if proc.poll() not in (None, 0):
        raise SystemExit("启动失败或已有队列，请查看 " + str(log))
    print("后台队列 PID", proc.pid, "日志", log)


if __name__ == "__main__":
    main()
