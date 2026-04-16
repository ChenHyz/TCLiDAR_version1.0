import csv
import io
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np

GT_ROOT = Path('./label_data_ground')
PRED_ROOT = Path('./seg_results')
SAVE_ROOT = Path('./eval_results_ground')

# Predictions are generated from a 0.05 m voxelized cloud in preprocessPointCloud().
VOXEL_SIZE = 0.05
GROUND_LABEL = 2
GROUND_RGB = (150, 255, 10)

# Fill these pairs manually before running the evaluation.
# Example:
# EVAL_PAIRS = [
#     {'gt': '000000.pcd', 'pred': 'seg_357.pcd'},
#     {'gt': '000001.pcd', 'pred': 'seg_358.pcd'},
# ]
EVAL_PAIRS = [
    {'gt': '000000.pcd', 'pred': 'seg_357.pcd'},
    {'gt': '000001.pcd', 'pred': 'seg_358.pcd'},
    {'gt': '000007.pcd', 'pred': 'seg_362.pcd'},
    {'gt': '000008.pcd', 'pred': 'seg_363.pcd'},
    {'gt': '000011.pcd', 'pred': 'seg_366.pcd'},
    {'gt': '000012.pcd', 'pred': 'seg_367.pcd'},
]


def safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den else 0.0


def parse_ascii_pcd(path: Path) -> Tuple[List[str], np.ndarray]:
    lines = path.read_text(encoding='utf-8', errors='ignore').splitlines()
    fields = None
    data_start = None

    for idx, line in enumerate(lines):
        if line.startswith('FIELDS '):
            fields = line.split()[1:]
        if line.strip().lower() == 'data ascii':
            data_start = idx + 1
            break

    if fields is None:
        raise ValueError(f'Missing FIELDS header in {path}')
    if data_start is None:
        raise ValueError(f'Only DATA ascii PCD is supported: {path}')

    raw_data = '\n'.join(lines[data_start:]).strip()
    if not raw_data:
        return fields, np.empty((0, len(fields)), dtype=np.float64)

    data = np.loadtxt(io.StringIO(raw_data), dtype=np.float64)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[1] != len(fields):
        raise ValueError(f'Field/data width mismatch in {path}: {data.shape[1]} vs {len(fields)}')
    return fields, data


def quantize_points(points: np.ndarray) -> np.ndarray:
    return np.floor(points / VOXEL_SIZE).astype(np.int64)


def read_ascii_pcd_labels(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    fields, data = parse_ascii_pcd(path)
    field_to_idx = {name: idx for idx, name in enumerate(fields)}
    required = {'x', 'y', 'z', 'label'}
    missing = required - set(field_to_idx)
    if missing:
        raise ValueError(f'{path} is missing fields: {sorted(missing)}')

    xyz = data[:, [field_to_idx['x'], field_to_idx['y'], field_to_idx['z']]]
    labels = data[:, field_to_idx['label']].astype(np.int32)
    gt_ground = (labels == GROUND_LABEL).astype(np.uint8)
    return xyz, gt_ground


def read_prediction_ground_mask(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    fields, data = parse_ascii_pcd(path)
    field_to_idx = {name: idx for idx, name in enumerate(fields)}
    required = {'x', 'y', 'z', 'rgb'}
    missing = required - set(field_to_idx)
    if missing:
        raise ValueError(f'{path} is missing fields: {sorted(missing)}')

    xyz = data[:, [field_to_idx['x'], field_to_idx['y'], field_to_idx['z']]]
    rgb_packed = data[:, field_to_idx['rgb']].astype(np.uint32)

    r = ((rgb_packed >> 16) & 255).astype(np.uint8)
    g = ((rgb_packed >> 8) & 255).astype(np.uint8)
    b = (rgb_packed & 255).astype(np.uint8)

    pred_ground = ((r == GROUND_RGB[0]) & (g == GROUND_RGB[1]) & (b == GROUND_RGB[2])).astype(np.uint8)
    return xyz, pred_ground


def build_gt_voxel_labels(gt_xyz: np.ndarray, gt_ground: np.ndarray) -> Dict[Tuple[int, int, int], int]:
    gt_keys = quantize_points(gt_xyz)
    unique_keys, inverse = np.unique(gt_keys, axis=0, return_inverse=True)

    ground_counts = np.bincount(inverse, weights=gt_ground.astype(np.int64), minlength=len(unique_keys))
    total_counts = np.bincount(inverse, minlength=len(unique_keys))
    voxel_ground = (ground_counts * 2 >= total_counts).astype(np.uint8)

    return {tuple(key.tolist()): int(label) for key, label in zip(unique_keys, voxel_ground)}


def align_prediction_to_gt(
    gt_xyz: np.ndarray,
    gt_ground: np.ndarray,
    pred_xyz: np.ndarray,
    pred_ground: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, int, float]:
    gt_voxel_labels = build_gt_voxel_labels(gt_xyz, gt_ground)
    pred_keys = quantize_points(pred_xyz)

    matched_gt: List[int] = []
    matched_pred: List[int] = []
    missing = 0

    for key, pred_label in zip(pred_keys, pred_ground):
        gt_label = gt_voxel_labels.get(tuple(key.tolist()))
        if gt_label is None:
            missing += 1
            continue
        matched_gt.append(gt_label)
        matched_pred.append(int(pred_label))

    if not matched_gt:
        raise ValueError('No prediction voxels could be aligned to the GT labels.')

    matched_fraction = len(matched_gt) / max(1, len(pred_ground))
    return (
        np.asarray(matched_gt, dtype=np.uint8),
        np.asarray(matched_pred, dtype=np.uint8),
        missing,
        matched_fraction,
    )


def metrics_from_counts(tp: int, tn: int, fp: int, fn: int) -> Dict[str, float]:
    acc = safe_div(tp + tn, tp + tn + fp + fn)
    recall = safe_div(tp, tp + fn)
    precision = safe_div(tp, tp + fp)
    f1 = safe_div(2 * precision * recall, precision + recall)
    iou = safe_div(tp, tp + fp + fn)
    return {
        'TP': tp,
        'TN': tn,
        'FP': fp,
        'FN': fn,
        'ACC': acc,
        'R': recall,
        'P': precision,
        'F1': f1,
        'IOU': iou,
    }


def evaluate_pair(pair: Dict[str, str]) -> Dict[str, float]:
    gt_path = GT_ROOT / pair['gt']
    pred_path = PRED_ROOT / pair['pred']

    if not gt_path.exists():
        raise FileNotFoundError(f'GT file not found: {gt_path}')
    if not pred_path.exists():
        raise FileNotFoundError(f'Prediction file not found: {pred_path}')

    gt_xyz, gt_ground = read_ascii_pcd_labels(gt_path)
    pred_xyz, pred_ground = read_prediction_ground_mask(pred_path)

    aligned_gt, aligned_pred, missing_voxels, matched_fraction = align_prediction_to_gt(
        gt_xyz, gt_ground, pred_xyz, pred_ground
    )

    metrics = metrics_from_counts(
        int(np.sum((aligned_gt == 1) & (aligned_pred == 1))),
        int(np.sum((aligned_gt == 0) & (aligned_pred == 0))),
        int(np.sum((aligned_gt == 0) & (aligned_pred == 1))),
        int(np.sum((aligned_gt == 1) & (aligned_pred == 0))),
    )
    metrics.update(
        {
            'gt_file': gt_path.name,
            'pred_file': pred_path.name,
            'gt_points': int(gt_xyz.shape[0]),
            'pred_points': int(pred_xyz.shape[0]),
            'matched_points': int(aligned_gt.shape[0]),
            'missing_pred_voxels': int(missing_voxels),
            'matched_fraction': matched_fraction,
        }
    )
    return metrics


def evaluate_pairs(pairs: Iterable[Dict[str, str]]) -> Tuple[List[Dict[str, float]], Dict[str, float]]:
    frame_results = [evaluate_pair(pair) for pair in pairs]

    total_tp = sum(int(result['TP']) for result in frame_results)
    total_tn = sum(int(result['TN']) for result in frame_results)
    total_fp = sum(int(result['FP']) for result in frame_results)
    total_fn = sum(int(result['FN']) for result in frame_results)

    overall = metrics_from_counts(total_tp, total_tn, total_fp, total_fn)
    overall.update(
        {
            'gt_file': 'OVERALL',
            'pred_file': '-',
            'gt_points': sum(int(result['gt_points']) for result in frame_results),
            'pred_points': sum(int(result['pred_points']) for result in frame_results),
            'matched_points': sum(int(result['matched_points']) for result in frame_results),
            'missing_pred_voxels': sum(int(result['missing_pred_voxels']) for result in frame_results),
            'matched_fraction': safe_div(
                sum(int(result['matched_points']) for result in frame_results),
                sum(int(result['pred_points']) for result in frame_results),
            ),
        }
    )
    return frame_results, overall


def format_metric_line(result: Dict[str, float]) -> str:
    return (
        f"{result['gt_file']} <- {result['pred_file']} | "
        f"matched={int(result['matched_points'])}/{int(result['pred_points'])} "
        f"({result['matched_fraction']:.2%}) | "
        f"ACC={result['ACC']:.4f} P={result['P']:.4f} R={result['R']:.4f} "
        f"F1={result['F1']:.4f} IOU={result['IOU']:.4f}"
    )


def save_report(frame_results: List[Dict[str, float]], overall: Dict[str, float], save_root: Path) -> None:
    save_root.mkdir(parents=True, exist_ok=True)

    summary_path = save_root / 'summary.txt'
    metrics_path = save_root / 'metrics.csv'

    with summary_path.open('w', encoding='utf-8', newline='') as f:
        f.write('Ground Segmentation Evaluation\n')
        f.write('Positive class: label=2 (ground)\n')
        f.write(f'Voxel alignment size: {VOXEL_SIZE:.2f} m\n\n')
        f.write('Frame Results\n')
        for result in frame_results:
            f.write(format_metric_line(result) + '\n')
        f.write('\nOverall\n')
        f.write(format_metric_line(overall) + '\n')

    fieldnames = [
        'gt_file',
        'pred_file',
        'gt_points',
        'pred_points',
        'matched_points',
        'missing_pred_voxels',
        'matched_fraction',
        'TP',
        'TN',
        'FP',
        'FN',
        'ACC',
        'P',
        'R',
        'F1',
        'IOU',
    ]
    with metrics_path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for result in frame_results:
            writer.writerow(result)
        writer.writerow(overall)


def print_report(frame_results: List[Dict[str, float]], overall: Dict[str, float]) -> None:
    print('Ground Segmentation Evaluation')
    print(f'Positive class: label={GROUND_LABEL} (ground)')
    print(f'Voxel alignment size: {VOXEL_SIZE:.2f} m')
    print()
    for result in frame_results:
        print(format_metric_line(result))
    print()
    print('Overall')
    print(format_metric_line(overall))


if __name__ == '__main__':
    if not EVAL_PAIRS:
        raise ValueError('EVAL_PAIRS is empty. Please fill the GT/pred file mapping before running eval.py.')

    frame_results, overall = evaluate_pairs(EVAL_PAIRS)
    print_report(frame_results, overall)
    save_report(frame_results, overall, SAVE_ROOT)
    print()
    print(f'Saved summary to: {SAVE_ROOT / "summary.txt"}')
    print(f'Saved csv to: {SAVE_ROOT / "metrics.csv"}')
