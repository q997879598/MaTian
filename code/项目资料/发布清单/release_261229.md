# Release 文件与恢复位置

本清单对应 [segman-19580-261229](https://github.com/q997879598/MaTian/releases/tag/segman-19580-261229)。仅使用最佳模型时运行根目录 README 的下载命令即可。历史实验包按仓库根目录保存相对路径，建议解压到单独的空目录，避免覆盖在训模型。

| 文件 | MiB | 安装位置或用途 |
|---|---:|---|
| [LaRS_SegMAN_Zoom_Q88_64_261129.zip](https://github.com/q997879598/MaTian/releases/download/segman-19580-261229/LaRS_SegMAN_Zoom_Q88_64_261129.zip) | 11.78 | `code/SegMAN/segmentation/outputs/segman_native_detail_261129/blind_supported_zoom_261129/LaRS_SegMAN_Zoom_Q88_64_261129.zip` |
| [auxiliary_weights_261229.zip](https://github.com/q997879598/MaTian/releases/download/segman-19580-261229/auxiliary_weights_261229.zip) | 23.78 | 历史小型权重和续训状态，共 6 个文件 |
| [best_20261124.pth](https://github.com/q997879598/MaTian/releases/download/segman-19580-261229/best_20261124.pth) | 198.51 | `code/SegMAN/segmentation/outputs/segman_b_joint_maritime_20261124/joint/best_20261124.pth` |
| [best_native_261129.pth](https://github.com/q997879598/MaTian/releases/download/segman-19580-261229/best_native_261129.pth) | 6.01 | `code/SegMAN/segmentation/outputs/segman_native_detail_261129/best_native_261129.pth` |
| [best_pixel_maritime_20261128.pth](https://github.com/q997879598/MaTian/releases/download/segman-19580-261229/best_pixel_maritime_20261128.pth) | 198.49 | `code/SegMAN/segmentation/outputs/segman_b_pixel_maritime_20261128/best_pixel_maritime_20261128.pth` |
| [best_scale_refine_20261127.pth](https://github.com/q997879598/MaTian/releases/download/segman-19580-261229/best_scale_refine_20261127.pth) | 198.56 | `code/SegMAN/segmentation/outputs/segman_b_scale_refine_20261127/best_scale_refine_20261127.pth` |
| [expert_261129.pth](https://github.com/q997879598/MaTian/releases/download/segman-19580-261229/expert_261129.pth) | 56.01 | `code/SegMAN/segmentation/outputs/segman_dino_recall_261129/expert_261129.pth` |
| [historical_exports_261229.zip](https://github.com/q997879598/MaTian/releases/download/segman-19580-261229/historical_exports_261229.zip) | 79.52 | 历史预测与导出包，共 18 个文件 |
| [prediction_masks_261229.zip](https://github.com/q997879598/MaTian/releases/download/segman-19580-261229/prediction_masks_261229.zip) | 45.52 | 历次实验生成的 PNG 掩膜，共 4878 个文件 |
| [visual_reports_261229.zip](https://github.com/q997879598/MaTian/releases/download/segman-19580-261229/visual_reports_261229.zip) | 165.74 | 衍生图片与 PDF 报告，共 395 个文件 |

校验值见 [SHA256SUMS_261229.txt](SHA256SUMS_261229.txt)。在包含全部十个附件的目录运行 `sha256sum -c /path/to/MaTian/code/项目资料/发布清单/SHA256SUMS_261229.txt`。

导出包名称中的 Q88_64 是本地验证集数值。官方隐藏测试结果以 MaCVi 提交记录为准。请勿将已提交的预测当作新结果重复提交。
