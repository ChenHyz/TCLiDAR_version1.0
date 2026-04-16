# Single-Cone GT Format

在 `gt_single_cone.csv` 中每帧填写一行，字段含义如下：

- `source_file`: 原始点云文件名，例如 `000000.pcd`
- `scene_type`: 可选分组，例如 `standing` 或 `lying`
- `center_x`, `center_y`, `center_z`: 交通锥 GT 中心
- `length`, `width`, `height`: GT 几何尺寸

当前评估不再使用 `AABB IoU`。
原因是你的目标几何更接近四棱锥，尤其倒伏交通锥用 AABB 会引入明显形状偏差。

脚本默认输出这些指标：

- `Recall`
- `Center Error`
- `Length / Width / Height Error`
- `Mean Size Error`

运行主程序后，会在 `det_results/` 下生成 `detect_*.json`。
再运行：

```bash
python eval_detection.py
```

脚本会自动按 `source_file` 关联最新的预测结果，并在 `eval_results_detection/` 输出：

- `summary.txt`
- `metrics.csv`
