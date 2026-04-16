import csv
import json
import math
from pathlib import Path
from statistics import pstdev
from typing import Dict, Iterable, List, Optional, Tuple


LABEL_ROOT = Path("./label_data_detection")
PRED_ROOT = Path("./det_results")
SAVE_ROOT = Path("./eval_results_detection")

# Positive-only cone dataset: a GT cone is counted as detected when the matched
# prediction center lies within this distance.
CENTER_DISTANCE_THRESHOLD = 0.30


def safe_mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def safe_std(values: List[float]) -> float:
    return pstdev(values) if len(values) > 1 else 0.0


def center_distance(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def load_labelcloud_gt(label_root: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []

    for json_path in sorted(label_root.glob("*.json")):
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        source_file = payload.get("filename")
        if not source_file:
            continue

        for object_idx, obj in enumerate(payload.get("objects", [])):
            centroid = obj.get("centroid", {})
            dims = obj.get("dimensions", {})
            rows.append(
                {
                    "source_file": str(source_file),
                    "gt_index": object_idx,
                    "label": str(obj.get("name", "cone")),
                    "center": (
                        float(centroid.get("x", 0.0)),
                        float(centroid.get("y", 0.0)),
                        float(centroid.get("z", 0.0)),
                    ),
                    "dims": (
                        float(dims.get("length", 0.0)),
                        float(dims.get("width", 0.0)),
                        float(dims.get("height", 0.0)),
                    ),
                }
            )

    if not rows:
        raise FileNotFoundError(f"No LabelCloud json labels found in {label_root}")
    return rows


def load_prediction_index(pred_root: Path) -> Dict[str, Dict[str, object]]:
    prediction_index: Dict[str, Dict[str, object]] = {}

    for json_path in sorted(pred_root.glob("detect_*.json")):
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        source_file = payload.get("source_file")
        result_id = int(payload.get("result_id", -1))
        if not source_file:
            continue

        current = prediction_index.get(str(source_file))
        if current is None or result_id > int(current.get("result_id", -1)):
            prediction_index[str(source_file)] = payload

    if not prediction_index:
        raise FileNotFoundError(f"No prediction json files found in {pred_root}")
    return prediction_index


def build_frame_gt_index(gt_rows: Iterable[Dict[str, object]]) -> Dict[str, List[Dict[str, object]]]:
    frame_map: Dict[str, List[Dict[str, object]]] = {}
    for row in gt_rows:
        frame_map.setdefault(str(row["source_file"]), []).append(row)
    return frame_map


def greedy_match(
    gt_rows: List[Dict[str, object]],
    predictions: List[Dict[str, object]],
) -> List[Tuple[Dict[str, object], Optional[Dict[str, object]], float]]:
    candidates: List[Tuple[float, int, int]] = []

    for gt_idx, gt in enumerate(gt_rows):
        gt_center = gt["center"]
        for pred_idx, pred in enumerate(predictions):
            pred_center_values = pred.get("center")
            if not isinstance(pred_center_values, list) or len(pred_center_values) != 3:
                continue
            pred_center = tuple(float(v) for v in pred_center_values)
            dist = center_distance(gt_center, pred_center)
            candidates.append((dist, gt_idx, pred_idx))

    candidates.sort(key=lambda item: item[0])

    matched_gt = set()
    matched_pred = set()
    matched_pairs: Dict[int, Tuple[Dict[str, object], float]] = {}

    for dist, gt_idx, pred_idx in candidates:
        if dist > CENTER_DISTANCE_THRESHOLD:
            break
        if gt_idx in matched_gt or pred_idx in matched_pred:
            continue
        matched_gt.add(gt_idx)
        matched_pred.add(pred_idx)
        matched_pairs[gt_idx] = (predictions[pred_idx], dist)

    results: List[Tuple[Dict[str, object], Optional[Dict[str, object]], float]] = []
    for gt_idx, gt in enumerate(gt_rows):
        if gt_idx in matched_pairs:
            pred, dist = matched_pairs[gt_idx]
            results.append((gt, pred, dist))
        else:
            results.append((gt, None, float("inf")))
    return results


def evaluate_matches(
    gt_rows: List[Dict[str, object]],
    prediction_index: Dict[str, Dict[str, object]],
) -> List[Dict[str, object]]:
    frame_gt_map = build_frame_gt_index(gt_rows)
    frame_results: List[Dict[str, object]] = []

    for source_file, frame_gt_rows in sorted(frame_gt_map.items()):
        pred_payload = prediction_index.get(source_file)
        predictions = list(pred_payload.get("cone_predictions", [])) if pred_payload is not None else []
        pred_result_id = int(pred_payload.get("result_id", -1)) if pred_payload is not None else -1

        for gt, pred, dist in greedy_match(frame_gt_rows, predictions):
            dims = gt["dims"]
            result: Dict[str, object] = {
                "source_file": source_file,
                "gt_index": int(gt["gt_index"]),
                "label": str(gt["label"]),
                "pred_result_id": pred_result_id,
                "num_predictions_in_frame": len(predictions),
                "matched": int(pred is not None),
                "center_distance": "" if pred is None else dist,
                "length_abs_error": "",
                "width_abs_error": "",
                "height_abs_error": "",
                "mean_size_abs_error": "",
                "pred_type": "",
                "gt_length": dims[0],
                "gt_width": dims[1],
                "gt_height": dims[2],
            }

            if pred is not None:
                pred_dims = tuple(float(v) for v in pred.get("dimensions", [0.0, 0.0, 0.0]))
                length_err = abs(pred_dims[0] - dims[0])
                width_err = abs(pred_dims[1] - dims[1])
                height_err = abs(pred_dims[2] - dims[2])
                result["length_abs_error"] = length_err
                result["width_abs_error"] = width_err
                result["height_abs_error"] = height_err
                result["mean_size_abs_error"] = (length_err + width_err + height_err) / 3.0
                result["pred_type"] = str(pred.get("type", ""))

            frame_results.append(result)

    return frame_results


def summarize_results(rows: List[Dict[str, object]]) -> Dict[str, float]:
    matched_rows = [row for row in rows if int(row["matched"]) == 1]

    center_distances = [float(row["center_distance"]) for row in matched_rows]
    length_errors = [float(row["length_abs_error"]) for row in matched_rows]
    width_errors = [float(row["width_abs_error"]) for row in matched_rows]
    height_errors = [float(row["height_abs_error"]) for row in matched_rows]
    mean_size_errors = [float(row["mean_size_abs_error"]) for row in matched_rows]
    unique_frames = {str(row["source_file"]) for row in rows}
    matched_frames = {
        str(row["source_file"])
        for row in rows
        if int(row["matched"]) == 1
    }

    total_objects = len(rows)
    matched_objects = len(matched_rows)

    return {
        "frames": len(unique_frames),
        "frames_with_match": len(matched_frames),
        "total_gt_objects": total_objects,
        "matched_gt_objects": matched_objects,
        "object_recall": matched_objects / total_objects if total_objects else 0.0,
        "frame_recall": len(matched_frames) / len(unique_frames) if unique_frames else 0.0,
        "center_error_mean": safe_mean(center_distances),
        "center_error_std": safe_std(center_distances),
        "length_error_mean": safe_mean(length_errors),
        "length_error_std": safe_std(length_errors),
        "width_error_mean": safe_mean(width_errors),
        "width_error_std": safe_std(width_errors),
        "height_error_mean": safe_mean(height_errors),
        "height_error_std": safe_std(height_errors),
        "mean_size_error_mean": safe_mean(mean_size_errors),
        "mean_size_error_std": safe_std(mean_size_errors),
    }


def save_report(rows: List[Dict[str, object]], summary: Dict[str, float]) -> None:
    SAVE_ROOT.mkdir(parents=True, exist_ok=True)

    summary_path = SAVE_ROOT / "summary.txt"
    metrics_path = SAVE_ROOT / "metrics.csv"

    with summary_path.open("w", encoding="utf-8", newline="") as f:
        f.write("Cone Detection Evaluation\n")
        f.write("GT source: LabelCloud json labels\n")
        f.write("Dataset setting: positive-only cone frames\n")
        f.write(f"Center-distance threshold: {CENTER_DISTANCE_THRESHOLD:.2f} m\n\n")
        f.write("Overall\n")
        f.write(f"Frames: {summary['frames']}\n")
        f.write(f"Frames with at least one matched cone: {summary['frames_with_match']}\n")
        f.write(f"Total GT cones: {summary['total_gt_objects']}\n")
        f.write(f"Matched GT cones: {summary['matched_gt_objects']}\n")
        f.write(f"Object Recall: {summary['object_recall']:.4f}\n")
        f.write(f"Frame Recall: {summary['frame_recall']:.4f}\n")
        f.write(f"Center Error Mean (m): {summary['center_error_mean']:.4f}\n")
        f.write(f"Center Error Std (m): {summary['center_error_std']:.4f}\n")
        f.write(f"Length Error Mean (m): {summary['length_error_mean']:.4f}\n")
        f.write(f"Length Error Std (m): {summary['length_error_std']:.4f}\n")
        f.write(f"Width Error Mean (m): {summary['width_error_mean']:.4f}\n")
        f.write(f"Width Error Std (m): {summary['width_error_std']:.4f}\n")
        f.write(f"Height Error Mean (m): {summary['height_error_mean']:.4f}\n")
        f.write(f"Height Error Std (m): {summary['height_error_std']:.4f}\n")
        f.write(f"Mean Size Error (m): {summary['mean_size_error_mean']:.4f}\n")
        f.write(f"Mean Size Error Std (m): {summary['mean_size_error_std']:.4f}\n\n")
        f.write("Object Results\n")
        for row in rows:
            center_text = row["center_distance"] if row["center_distance"] == "" else f"{float(row['center_distance']):.4f}"
            size_text = row["mean_size_abs_error"] if row["mean_size_abs_error"] == "" else f"{float(row['mean_size_abs_error']):.4f}"
            f.write(
                f"{row['source_file']}#{row['gt_index']} | matched={row['matched']} | "
                f"predictions={row['num_predictions_in_frame']} | "
                f"center_error={center_text} | mean_size_error={size_text} | "
                f"pred_type={row['pred_type']}\n"
            )

    fieldnames = [
        "source_file",
        "gt_index",
        "label",
        "pred_result_id",
        "pred_type",
        "num_predictions_in_frame",
        "matched",
        "center_distance",
        "length_abs_error",
        "width_abs_error",
        "height_abs_error",
        "mean_size_abs_error",
        "gt_length",
        "gt_width",
        "gt_height",
    ]
    with metrics_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_report(summary: Dict[str, float]) -> None:
    print("Cone Detection Evaluation")
    print("GT source: LabelCloud json labels")
    print("Dataset setting: positive-only cone frames")
    print(f"Center-distance threshold: {CENTER_DISTANCE_THRESHOLD:.2f} m")
    print()
    print(f"Frames: {summary['frames']}")
    print(f"Frames with at least one matched cone: {summary['frames_with_match']}")
    print(f"Total GT cones: {summary['total_gt_objects']}")
    print(f"Matched GT cones: {summary['matched_gt_objects']}")
    print(f"Object Recall: {summary['object_recall']:.4f}")
    print(f"Frame Recall: {summary['frame_recall']:.4f}")
    print(f"Center Error Mean (m): {summary['center_error_mean']:.4f}")
    print(f"Center Error Std (m): {summary['center_error_std']:.4f}")
    print(f"Length Error Mean (m): {summary['length_error_mean']:.4f}")
    print(f"Length Error Std (m): {summary['length_error_std']:.4f}")
    print(f"Width Error Mean (m): {summary['width_error_mean']:.4f}")
    print(f"Width Error Std (m): {summary['width_error_std']:.4f}")
    print(f"Height Error Mean (m): {summary['height_error_mean']:.4f}")
    print(f"Height Error Std (m): {summary['height_error_std']:.4f}")
    print(f"Mean Size Error (m): {summary['mean_size_error_mean']:.4f}")
    print(f"Mean Size Error Std (m): {summary['mean_size_error_std']:.4f}")


def main() -> None:
    gt_rows = load_labelcloud_gt(LABEL_ROOT)
    prediction_index = load_prediction_index(PRED_ROOT)
    rows = evaluate_matches(gt_rows, prediction_index)
    summary = summarize_results(rows)
    print_report(summary)
    save_report(rows, summary)
    print()
    print(f"Saved summary to: {SAVE_ROOT / 'summary.txt'}")
    print(f"Saved csv to: {SAVE_ROOT / 'metrics.csv'}")


if __name__ == "__main__":
    main()
