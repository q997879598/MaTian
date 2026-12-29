# MaTian · 船舶雾航图像分割与环境感知

本项目按单张照片处理船载视角的水域场景。模型将每个像素分成障碍物、水面和天空，网页在原图上叠加颜色，再根据水面接触点与相机参数估算方位、距离和风险。系统面向论文实验及演示，未经实船安全验证，不能用于实际避碰决策。

**第一次使用**，克隆仓库并在 Chrome 或 Edge 中打开本地的 [System1228_261228.html](code/System1228/System1228_261228.html)。页面内置 28 张预览图和对应的原尺寸预测掩膜，无需 Python、GPU、数据集或网络。请从本地文件夹打开，GitHub 文件预览页不会执行网页脚本。

```bash
git clone https://github.com/q997879598/MaTian.git
cd MaTian
```

| 用途 | 需要准备 | 入口 |
|---|---|---|
| 查看样例、测距、调整预警、导出结果 | 浏览器 | [网页操作](#网页操作) |
| 导入自备图片及同尺寸标签 | 浏览器、原图、灰度 PNG | [网页操作](#网页操作) |
| 运行本地回放服务或核验历史结果 | Python 3.10、NumPy、Pillow | [无卡验证](#无卡验证) |
| 对新照片实际分割 | NVIDIA GPU、CUDA 扩展、五份权重 | [安装推理环境](#安装推理环境) → [恢复模型](#恢复模型) → [新照片推理](#新照片推理) |
| 重新验证或训练分支 | 推理环境、LaRS 数据 | [实验复现](#实验复现) |
| 查找历史文件 | [Release 附件](code/项目资料/发布清单/release_261229.md) · [大文件清单](code/项目资料/发布清单/large_files_261229.tsv) | [文件范围](#文件范围) |

除明确切换路径的步骤外，下文命令均在克隆后的 `MaTian` 根目录执行。示例使用 Bash。以下代码和实验记录对应 2026-12-29 归档。

## 仓库目录

| 目录 | 内容 |
|---|---|
| [code](code/) | [SegMAN 模型](code/SegMAN/)、[单图感知系统](code/System1228/)和[项目资料](code/项目资料/) |
| [proposal](proposal/) | 开题报告 |
| [thesis](thesis/) | [临时论文大纲与研究进度](thesis/船舶雾航环境感知_论文详细大纲与研究进度.md) |

## 网页操作

1. 默认场景为第 03 张“雾中多船”。切换“原图”“叠加”“掩膜”，点击目标或表格里的 T02 查看对应接触点与鸟瞰位置。黄色表示障碍物，蓝色表示水面，紫色表示天空。大块岸线也属于障碍物，不能按船只计数。
2. 在“参数设置”中填写相机安装高度、视场角、地平线和横滚。示例值用于演示。单幅图像无法直接提供真实航向和航速，只有输入外部运动参数后才可解释 DCPA 和 TCPA。没有真值时无法报告真实测距误差。
3. 有现成标签时，点“导入影像”，选择照片和与校正方向后的照片等尺寸的单通道灰度 PNG，像素值必须为 `0=障碍物、1=水面、2=天空`。彩色效果图不能作为标签。预览用缩略图和原尺寸掩膜的分辨率可能不同，网页会按原尺寸定位。
4. 使用导出功能保存标签、叠加图、分析 JSON 或打印为 PDF。手工补点或排除误点只影响态势层。刷新前请导出重要记录。

完整界面说明见 [System1228 原型说明](code/System1228/README_261228.md)。其中的 AutoDL 绝对路径记录了开发机布局，其他电脑请使用下列相对路径。内置照片用于展示，部分场景与训练参考图相似，不作为独立测试集。

## 无卡验证

仅双击 HTML 时可跳过本节。需要本地 HTTP 访问或自检时，在有 Python 3.10 的环境下运行以下命令。Windows 可用 `py -3.10 -m venv .venv` 并在 PowerShell 中执行 `.\.venv\Scripts\Activate.ps1`。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r code/System1228/requirements_replay_261229.txt
python code/System1228/replay_261229.py
python code/System1228/serve_261228.py
```

访问 <http://127.0.0.1:8728/>。访问 [/status](http://127.0.0.1:8728/status) 应看到 `"gpu": false`。按 Ctrl+C 停止。无卡服务只接受回放和已有标签，新图自动分割需开启 GPU 服务。

自检会解码 28 组图像与标签，核对 HTML 与界面源码、本机 HTTP 接口、验证集 CSV 逐帧计数。预期 198 张图汇总为 TP 1033、FP 149、FN 74，其中 12 张雾图为 TP 62、FP 7、FN 12。这一步无需下载模型，也不会运行网络推理。

修改 JS、CSS 或 HTML 模板后，可复用原页面里的图库生成一份新页面。原始构建工具 `build_261228.py` 所用的全分辨率 `gallery.zip` 不随仓库提供。使用下列命令无需该压缩包。第二行是可选的 Node.js 几何测试。

```bash
python code/System1228/replay_261229.py --rebuild demo_261229.html
node code/System1228/test_261228.js
```

## 安装推理环境

推荐 Linux x86_64、Python 3.10、CUDA Toolkit 12.1 和支持 BF16 的 NVIDIA GPU。参考设备为 RTX 3090 24 GB。Windows 可使用配置好 CUDA 的 WSL2 或 Linux 服务器。下列预编译轮子限定 CPython 3.10 和 Linux x86_64。原生 Windows、macOS、CPU 环境可使用回放功能。

先安装 NVIDIA 驱动、含 `nvcc` 的 CUDA Toolkit 12.1、Conda 或 Miniforge。Ubuntu 缺少编译器或 OpenCV 运行库时可安装 `build-essential libgl1 libglib2.0-0`。PyTorch 附带的 CUDA 运行库不含本项目编译扩展所需的完整工具链。

```bash
conda create -n matian19580 python=3.10 -y
conda activate matian19580
export CUDA_HOME=/usr/local/cuda-12.1
export PATH="$CUDA_HOME/bin:$PATH"
nvidia-smi
nvcc --version
python -m pip install "pip<25" setuptools==69.5.1 wheel==0.45.1
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r code/System1228/requirements_gpu_261229.txt
```

若 Toolkit 安装位置不同，请修改 `CUDA_HOME`。使用仓库内的定制 MMSegmentation 0.30.0。启动器自动加入搜索路径，无需安装另一个 `mmseg`。GPU 依赖文件指定 MMCV-full 1.7.2 和 NATTEN 0.17.3 的对应轮子。不要将原始 SegMAN 的其他环境清单叠加安装。

为避免复用旧机器的编译产物，复制算子源文件到临时目录构建。内存紧张时可把 `MAX_JOBS` 改为 1。

```bash
BUILD_DIR=$(mktemp -d)
cp -R code/SegMAN/kernels/selective_scan/{setup.py,csrc} "$BUILD_DIR/"
MAX_JOBS=2 python -m pip install --no-build-isolation --no-deps "$BUILD_DIR"
python -m pip check
python code/System1228/model_261229.py env
```

预期看到 `PixelMaritime20261128`、`CUDA True`、`BF16 True`，且 `mmseg` 指向当前仓库。看到 `CUDA False` 时，可检查路径和模块，无法启用新图推理。

## 恢复模型

当前默认模型为 **SegMAN-B Pixel Fusion，MaCVi #19580，confirmed60**。下载器按原始实验清单核验五份文件和两个推理脚本。模型合计约 1.71 GiB，安装时建议另预留 4 GiB 空间。推理无需训练集、历史优化器状态或初始编码器权重。

```bash
python code/System1228/model_261229.py download
python code/System1228/model_261229.py check
```

看到 `PASS | #19580 confirmed60 | 5 weights, 2 source files` 即校验通过。重复下载会复用已通过校验的文件。哈希不符时脚本会退出，请先把异常文件移到备份目录，再重新执行。只加载可信来源且通过校验的权重。

以下位置均相对于 `code/SegMAN/segmentation/outputs/`。[权重及源码校验值](code/SegMAN/segmentation/outputs/segman_native_detail_261129/supported_zoom_blind_manifest_261129.json)保留实验时的原始记录。

| 目标路径 | 下载地址 |
|---|---|
| `segman_b_pixel_maritime_20261128/best_pixel_maritime_20261128.pth` | [项目 Release](https://github.com/q997879598/MaTian/releases/download/segman-19580-261229/best_pixel_maritime_20261128.pth) |
| `segman_dino_recall_261129/expert_261129.pth` | [项目 Release](https://github.com/q997879598/MaTian/releases/download/segman-19580-261229/expert_261129.pth) |
| `segman_native_detail_261129/best_native_261129.pth` | [项目 Release](https://github.com/q997879598/MaTian/releases/download/segman-19580-261229/best_native_261129.pth) |
| `segman_dino_recall_261129/dinov2_vitb14_261129.pth` | [DINOv2 ViT-B/14 官方权重](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth) |
| `segman_native_detail_261129/dinov2_vitl14_261129.pth` | [DINOv2 ViT-L/14 官方权重](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth) |

离线部署可在联网机器下载这五个文件，按左栏的**文件名**重命名并平放到同一目录。例如把 `dinov2_vitl14_pretrain.pth` 改为 `dinov2_vitl14_261129.pth`，再运行 `python code/System1228/model_261229.py download --from-dir /path/to/weights`。

## 新照片推理

方式一，在命令行传入一张照片。把示例路径换成自己的 JPEG 或 PNG 文件。

```bash
python code/System1228/model_261229.py predict "/path/to/ship.jpg" --out results_261229
```

输出的 `ship_mask.png` 是单通道类别编号，普通图片查看器里会接近全黑。`ship_overlay.png` 是原图上的半透明叠加，默认色彩强度 28%。同名结果存在时请改用新的输出目录。

方式二，开启本地服务。在浏览器中访问 <http://127.0.0.1:8728/>，点“导入影像”，只选一张新照片，留空掩膜。页面会调用本机 `/predict`。首次请求才加载网络，加载时间长于后续请求。`/status` 中的 `gpu` 只说明启动模式，实际预测成功应以收到正确尺寸的标签为准。

```bash
python code/System1228/model_261229.py check && python code/System1228/serve_261228.py --gpu
```

单次处理一张静态图像。输入限制为 20 MiB、每边 32 至 8192 像素、总计不超过 1600 万像素，长宽比不超过 5。服务按 EXIF 方向校正，串行处理，不把请求照片写到服务器磁盘。服务只监听本机回环地址。远程部署时可从个人电脑做 SSH 转发，替换端口、用户名和主机，保持终端开启。

```bash
ssh -N -L 8728:127.0.0.1:8728 -p 远端SSH端口 用户名@主机
```

## 实验复现

### 先确定要复现的结果

| 记录 | Q | F1 (%) | mIoU (%) | 范围 |
|---|---:|---:|---:|---|
| [LaRS 验证记录](code/SegMAN/segmentation/outputs/segman_native_detail_261129/supported_zoom_validation_261129.json) | 88.64 | 90.26 | 98.21 | 198 张，有公开标注 |
| [MaCVi LaRS 语义分割榜](https://macvi.org/dashboard/surface/lars/semantic-segmentation) #19580 | 86.4 | 88.0 | 98.1 | 项目留存的 2026-11-30 隐藏测试结果，1203 张 |

#19580 的公开记录为 μ 77.7、精确率 84.9%、召回率 91.4%。原始导出清单在提交前写入，`submitted: false` 和 `eligible: false` 分别记录当时的提交状态和内部筛选结果。保留原记录便于追溯。压缩包名称中的 Q88_64 只指本地验证。隐藏测试集无公开真值，不能在本地重算榜单指标。完整流程在原 RTX 3090 导出记录中约 0.81 帧/秒，样例回放速度不代表推理性能。请在目标机器上重新计时。

### 数据准备

仅对新图推理时可跳过此节。以下路径相对于 `code/SegMAN/segmentation/data/`。按对应数据集的授权条件自行获取图像及标注。仓库提供划分、筛选记录和实验清单。复制数据时保留源数据的文件名与官方划分，切勿把验证集或隐藏测试图像加入训练。

| 数据 | 放置位置 | 用法 |
|---|---|---|
| [LaRS v1.0.0](https://lojzezust.github.io/lars-dataset/) | `LaRS_20261119/{train,val,test}/` | 训练 2605 张、验证 198 张、测试 1203 张。只验证时准备 val 即可 |
| [MaSTr1325](https://www.vicos.si/resources/mastr1325/) | `MaSTr1325/{images,masks}/` | 早期对照与配对原图 |
| 项目生成的合成雾图 | `MaSTr1325_Fog/images/0001.jpg` 等 | 原实验使用 1256 对。需要同一批文件才能复现原配对训练 |
| [ADE20K 场景解析](https://ade20k.csail.mit.edu/) | `ADEChallengeData2016/{images,annotations}/{training,validation}/` | 早期多源水域训练与对照实验 |
| 多源训练索引 | [MaTianTrain](code/SegMAN/segmentation/data/MaTianTrain/README_20261120.md) | 含逐条来源、雾图对应关系、排除记录与标签约定 |

解压后应得到如下层级。官方图像与标注分包时请合并到同一划分。每个文件名的主干与 `image_list.txt` 对齐。

```text
code/SegMAN/segmentation/data/LaRS_20261119/
├── train/
│   ├── images/*.jpg
│   ├── semantic_masks/*.png
│   ├── panoptic_masks/*.png
│   ├── image_list.txt
│   ├── image_annotations.json
│   └── panoptic_annotations.json
├── val/    （与 train 同结构）
└── test/   （无公开真值，推理与本地验证不依赖此目录）
```

多源训练清单共有 3489 条基础样本，其中 LaRS 2605 张、ADE 水域子集 884 张。配对雾图是附加视图。三类语义标签统一为 0、1、2，255 表示忽略。后期两个 DINOv2 分支读取 LaRS 训练集、全景标注和雾图映射，按来源与序列划分，训练时另区分动态障碍物，输出时并入障碍物。它们不会把整个 ADE20K 再训练一遍。

### 用模型重新跑验证

准备好五份权重和 LaRS val 后，在 GPU 环境中执行。第一行只检查数据，第二行会重新推理并写出 `results_261229/val.json`。已有同名结果时请指定新的 `--out`。验证器源码和配置随仓库提供，位于 [lars_evaluator](code/SegMAN/segmentation/outputs/segman_b_dynamic_detail_20261124/lars_evaluator)。

```bash
python code/System1228/experiment_261229.py val --prepare-only
python code/System1228/experiment_261229.py val --out results_261229/val.json
```

### 独立训练两个 DINOv2 分支

先执行模型下载，再准备 LaRS train。新入口把每次训练的清单和检查点放入独立目录，不会覆盖 #19580。只具备 LaRS 时可直接运行下列命令。该设置保留真实雾景，关闭额外的合成雾配对，结果需要另行验证。

```bash
python code/System1228/experiment_261229.py train base --out experiments_261229/base --prepare-only
python code/System1228/experiment_261229.py train base --out experiments_261229/base
python code/System1228/experiment_261229.py train large --out experiments_261229/large
```

如已恢复原配对雾图，可用以下命令。脚本逐一检查映射，缺图会报出文件名。同目录、同参数重复执行会使用原训练脚本的续训逻辑。不要同时启动同一目录的两个任务。

```bash
python code/System1228/experiment_261229.py train base --paired-fog --out experiments_261229/base_fog
python code/System1228/experiment_261229.py train large --paired-fog --out experiments_261229/large_fog
```

- `base` 调用 [train_maritime_261129.py](code/SegMAN/segmentation/tools/train_maritime_261129.py)，3200 步，批大小 4，输出 `outputs/segman_dino_recall_261129/expert_261129.pth`。
- `large` 调用 [train_native_261129.py](code/SegMAN/segmentation/tools/train_native_261129.py)，32000 步，批大小 3，每 3200 步在训练集留出序列上选择模型。历史实验选中第 16000 步，输出 `outputs/segman_native_detail_261129/best_native_261129.pth`。

两条路径均相对于各自的 `--out` 目录。新训练结果不会自动替换默认模型，也不应改写原始哈希清单。新入口复现的是两条分支的训练过程。早期 SegMAN 训练涉及额外数据、旧路径和历史检查点，不能仅凭公开仓库逐步重现全部历史实验。

### 源码与论文

- [临时论文大纲与进度](thesis/船舶雾航环境感知_论文详细大纲与研究进度.md) · [开题报告](proposal/) · [架构图及论文附件](code/项目资料/论文附件/)。大纲中未勾选的功能或实验属于后续计划。
- [网页代码](code/System1228/) 负责图像导入、标签叠加、单目几何、风险计算及结果导出。[serve_261228.py](code/System1228/serve_261228.py) 将新照片转换为 BGR，调用 `SupportedZoom().predict(bgr, "confirmed60")`。
- [SegMAN-B 像素融合配置](code/SegMAN/segmentation/local_configs/segman/base/segman_b_pixel_maritime_20261128.py) 与 [像素融合实现](code/SegMAN/segmentation/mmseg/models/segmentors/pixel_maritime_20261128.py) 使用四个尺度。两条 DINOv2 分支提供上下文和局部信息。[分块推理](code/SegMAN/segmentation/tools/water_zoom_261129.py) 与 [候选判定](code/SegMAN/segmentation/tools/supported_zoom_261129.py) 处理水域小目标及孤立响应。
- [训练、校准、导出脚本](code/SegMAN/segmentation/tools/) 和 [原始实验记录](code/SegMAN/segmentation/outputs/) 保留日期后缀。261212 复核版未通过筛选，261222 岸线复核为研究分支。旧脚本可能写入固定输出目录或开发机的 PROJECT_MEMORY，运行前检查路径，建议在独立副本中实验。[早期源码](code/项目资料/早期源码_261229/) 从两个历史结果包中恢复，仅作追溯。
- 上游代码及数据请遵守各自许可和引用要求，参见 [SegMAN](https://github.com/yunxiangfu2001/SegMAN)、[上游许可证](code/SegMAN/LICENSE)、[DINOv2](https://github.com/facebookresearch/dinov2) 和 [LaRS 评测器](https://github.com/lojzezust/lars_evaluator)。

仅在复用开发机的旧归档流程时，才需要把[备份工具](code/项目资料/备份工具/续写_20261128.py)复制到本机的 `PROJECT_MEMORY/` 并创建 `PROJECT_MEMORY/证据/`。该目录由 Git 忽略。回放、推理和独立训练均不依赖私人备份。

## 文件范围

Git 主分支保留源码、配置、网页样例、论文材料、数据索引、训练日志及评测记录。权重、批量预测和报告由 [Release](https://github.com/q997879598/MaTian/releases/tag/segman-19580-261229) 单独分发。[附件位置表](code/项目资料/发布清单/release_261229.md) 列出了 10 个附件的用途与恢复路径，[SHA-256](code/项目资料/发布清单/SHA256SUMS_261229.txt) 可用于核验下载。以下内容未直接放入 Git 工作树。

- 共 59 个文件超过 100 MiB。3 个已作为 Release 附件发布，分别为主模型 `best_pixel_maritime_20261128.pth`、联合训练模型 `joint/best_20261124.pth` 和 `best_scale_refine_20261127.pth`。其余 56 个见下表，包括 2 个可自动下载的 DINOv2 文件、51 个历史训练权重或优化器快照、1 个 SegMAN 初始权重和 2 个数据压缩包。初始权重可从上游 SegMAN 获取。
- 不打包第三方数据集及其派生副本、MODD2 样例、个人原图、原始图库、私人对话和登录信息。网页保留缩小的演示图和标签。实验图片及报告限授权范围使用。若需要严格复现配对训练，应从原实验存储恢复 `MaSTr1325_Fog`。公开数据无法保证生成逐像素一致的雾图。
- 忽略重复图片压缩包、第三方临时包与字体、旧日志事件文件、锁文件、半成品、缓存和符号链接。历史 `cache_20261127` 的 1019 个特征缓存可用 Release 的 `joint/best_20261124.pth` 与 LaRS 训练集在独立副本中重建。切换到 `code/SegMAN/segmentation`，执行 `PYTHONPATH="$PWD:$PWD/tools" python tools/cache_evidence_20261127.py --cache outputs/segman_b_scale_refine_20261127/cache_20261127`。
- [完整大文件清单](code/项目资料/发布清单/large_files_261229.tsv) 包括原始路径、字节数与分发方式。下表路径相对于 `code/SegMAN/`。大文件缺失不影响离线演示。

<details>
<summary>展开查看未托管在本项目 GitHub Release 的 56 个大文件</summary>

| 路径 | MiB | 类别或获取方式 |
|---|---:|---|
| `pretrained/SegMAN_Encoder_b.pth.tar` | 688.7 | SegMAN 预训练文件 |
| `segmentation/data/LaRS_20261119/images_verified.zip` | 966.3 | 数据归档 |
| `segmentation/data/MaTianTrain_20261120.zip` | 585.5 | 数据归档 |
| `segmentation/outputs/segman_b_appearance_refine_20261127/best_appearance_refine_20261127.pth` | 198.6 | 历史检查点 |
| `segmentation/outputs/segman_b_context_refine_20261128/best_context_refine_20261128.pth` | 198.7 | 历史检查点 |
| `segmentation/outputs/segman_b_dynamic_detail_20261124/SegMAN_B_dynamic_detail_20261124.pth` | 198.2 | 历史检查点 |
| `segmentation/outputs/segman_b_dynamic_detail_20261124/SegMAN_B_dynamic_regions_20261124.pth` | 198.2 | 历史检查点 |
| `segmentation/outputs/segman_b_dynamic_detail_20261124/trained_20261124.pth` | 198.2 | 历史检查点 |
| `segmentation/outputs/segman_b_joint_maritime_20261124/control/best_20261124.pth` | 198.0 | 历史检查点 |
| `segmentation/outputs/segman_b_joint_maritime_20261124/control/latest_20261124.pth` | 594.0 | 历史检查点 |
| `segmentation/outputs/segman_b_joint_maritime_20261124/joint/latest_20261124.pth` | 595.4 | 历史检查点 |
| `segmentation/outputs/segman_b_lars_base_20261119/best_mIoU_iter_16000.pth` | 594.0 | 历史检查点 |
| `segmentation/outputs/segman_b_lars_base_20261119/iter_16000.pth` | 594.0 | 历史检查点 |
| `segmentation/outputs/segman_b_lars_improved_20261119/best_mIoU_iter_16000.pth` | 594.1 | 历史检查点 |
| `segmentation/outputs/segman_b_lars_improved_20261119/iter_16000.pth` | 594.1 | 历史检查点 |
| `segmentation/outputs/segman_b_matian_20261120/MaTianTrain_SegMAN_B_20261120.pth` | 198.1 | 历史检查点 |
| `segmentation/outputs/segman_b_matian_20261120/best_mIoU_iter_1800.pth` | 594.1 | 历史检查点 |
| `segmentation/outputs/segman_b_matian_20261120/iter_1800.pth` | 594.1 | 历史检查点 |
| `segmentation/outputs/segman_b_matian_control_20261120/best_mIoU_iter_1200.pth` | 594.0 | 历史检查点 |
| `segmentation/outputs/segman_b_matian_control_20261120/iter_1800.pth` | 594.0 | 历史检查点 |
| `segmentation/outputs/segman_b_obstacle_fusion_20261120/SegMAN_B_fusion_20261120.pth` | 198.1 | 历史检查点 |
| `segmentation/outputs/segman_b_paired_fog_20261118/best_fog_mIoU_iter_28100.pth` | 594.1 | 历史检查点 |
| `segmentation/outputs/segman_b_paired_fog_20261118/iter_30000.pth` | 594.1 | 历史检查点 |
| `segmentation/outputs/segman_b_region_fusion_20261120/SegMAN_B_region_20261120.pth` | 198.1 | 历史检查点 |
| `segmentation/outputs/segman_b_scale_refine_20261127/fitted_scale_refine_20261127.pth` | 198.6 | 历史检查点 |
| `segmentation/outputs/segman_b_shore_detail_20261128/best_shore_detail_20261128.pth` | 198.8 | 历史检查点 |
| `segmentation/outputs/segman_b_shore_detail_20261128/latest_shore_detail_20261128.pth` | 200.0 | 历史检查点 |
| `segmentation/outputs/segman_b_waterline_20261119/best_fog_mIoU_iter_400.pth` | 594.1 | 历史检查点 |
| `segmentation/outputs/segman_b_waterline_20261119/iter_400.pth` | 198.0 | 历史检查点 |
| `segmentation/outputs/segman_b_waterline_control_20261119/best_fog_mIoU_iter_400.pth` | 594.1 | 历史检查点 |
| `segmentation/outputs/segman_b_waterline_control_20261119/iter_400.pth` | 198.0 | 历史检查点 |
| `segmentation/outputs/segman_dino_recall_261129/dinov2_vitb14_261129.pth` | 330.3 | DINOv2 官方下载 |
| `segmentation/outputs/segman_dino_recall_261129/resume_261129.pth` | 168.0 | 历史检查点 |
| `segmentation/outputs/segman_maritime_b/best_mIoU_iter_50000.pth` | 508.0 | 历史检查点 |
| `segmentation/outputs/segman_maritime_v2/best_mIoU_iter_30000.pth` | 516.2 | 历史检查点 |
| `segmentation/outputs/segman_maritime_v3/best_mIoU_iter_4000.pth` | 514.6 | 历史检查点 |
| `segmentation/outputs/segman_maritime_v3/best_mIoU_iter_56000.pth` | 514.6 | 历史检查点 |
| `segmentation/outputs/segman_maritime_v3/iter_60000.pth` | 514.6 | 历史检查点 |
| `segmentation/outputs/segman_mastr/best_mIoU_iter_36000.pth` | 594.0 | 历史检查点 |
| `segmentation/outputs/segman_mastr/iter_44000.pth` | 594.0 | 历史检查点 |
| `segmentation/outputs/segman_mastr_innovated_final/best_mIoU_innovated_final.pth` | 594.8 | 历史检查点 |
| `segmentation/outputs/segman_mastr_mixed_final/best_weighted_final.pth` | 594.9 | 历史检查点 |
| `segmentation/outputs/segman_mastr_universal_robust/best_robust_final.pth` | 594.9 | 历史检查点 |
| `segmentation/outputs/segman_native_detail_261129/dinov2_vitl14_261129.pth` | 1161.2 | DINOv2 官方下载 |
| `segmentation/outputs/v4_final_xiaoguohaiekeyi-20260421/best_mIoU_iter_44000.pth` | 533.9 | 历史检查点 |
| `segmentation/outputs/v4_final_xiaoguohaiekeyi-20260421/iter_60000.pth` | 533.9 | 历史检查点 |
| `segmentation/outputs/v5_betterThanV4_20260429/best_mIoU_iter_52000.pth` | 520.2 | 历史检查点 |
| `segmentation/outputs/v5_betterThanV4_20260429/iter_58000.pth` | 520.2 | 历史检查点 |
| `segmentation/outputs/v6_final/best_mIoU_iter_44000.pth` | 519.1 | 历史检查点 |
| `segmentation/outputs/v6_final/iter_58000.pth` | 519.1 | 历史检查点 |
| `segmentation/work_dirs/segman_b_mastr_realism/best_mIoU_iter_72000.pth` | 603.0 | 历史检查点 |
| `segmentation/work_dirs/segman_b_mastr_realism/iter_80000.pth` | 603.0 | 历史检查点 |
| `segmentation/work_dirs/segman_b_mastr_robust/best_mIoU_iter_48000.pth` | 589.6 | 历史检查点 |
| `segmentation/work_dirs/segman_b_mastr_robust/iter_60000.pth` | 589.6 | 历史检查点 |
| `segmentation/work_dirs/segman_b_mastr_ultimate/best_mIoU_iter_16000.pth` | 532.0 | 历史检查点 |
| `segmentation/work_dirs/segman_b_mastr_ultimate/iter_20000.pth` | 532.0 | 历史检查点 |

</details>

## 排查问题

| 现象 | 处理方法 |
|---|---|
| 网页没有执行脚本 | 下载完整 HTML 后在本地打开，或使用本机 HTTP 服务。Jupyter 与 GitHub 内嵌预览可能禁用脚本 |
| 无法只用照片预测 | 查看 `/status`，确认使用了 `--gpu` 并从本机根地址访问。服务返回 500 时查看终端异常 |
| `mmcv._ext`、`natten` 或 `selective_scan_cuda_oflex` 报错 | 确认 Python 3.10、torch 2.1.2+cu121、CUDA Toolkit 12.1 及轮子架构一致，在当前环境重编译算子，避免加载旧的 build 目录 |
| 下载超时或哈希不匹配 | 依照上方链接离线下载，核对文件名和校验值。不要用网页错误提示文件代替权重 |
| 显存不足 | 关闭其他占用 GPU 的任务，使用单图和更小的输入。缩小图像会影响小目标效果，应记录实际输入尺寸 |
| 标签几乎全黑、尺寸不符 | 灰度标签只含 0、1、2。查看叠加图，核对 EXIF 方向和原图尺寸后再导入 |
