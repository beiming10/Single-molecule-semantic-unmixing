from __future__ import print_function

import argparse
import csv
import json
import os
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from data import BioPointCloud
from model import Pct


def str2bool(value):
    if isinstance(value, bool):
        return value
    return str(value).lower() in ("true", "1", "yes", "y")


def pad_points(data, label, target_num_points):
    actual_points = data.shape[0]
    if actual_points >= target_num_points:
        return data[:target_num_points], label[:target_num_points], target_num_points
    if actual_points == 0:
        raise ValueError("empty point cloud")

    pad_size = target_num_points - actual_points
    pad_data = np.repeat(data[-1:], pad_size, axis=0)
    pad_label = np.repeat(label[-1:], pad_size, axis=0)
    return (
        np.vstack([data, pad_data]),
        np.concatenate([label, pad_label]),
        actual_points,
    )


def update_confusion(confusion, true_labels, pred_labels, num_classes):
    true_labels = np.asarray(true_labels).reshape(-1)
    pred_labels = np.asarray(pred_labels).reshape(-1)
    mask = (true_labels >= 0) & (true_labels < num_classes) & (pred_labels >= 0) & (pred_labels < num_classes)
    encoded = num_classes * true_labels[mask].astype(np.int64) + pred_labels[mask].astype(np.int64)
    counts = np.bincount(encoded, minlength=num_classes * num_classes)
    confusion += counts.reshape(num_classes, num_classes)


def metrics_from_confusion(confusion):
    confusion = confusion.astype(np.float64)
    tp = np.diag(confusion)
    support = confusion.sum(axis=1)
    pred_count = confusion.sum(axis=0)
    total = support.sum()
    precision = np.divide(tp, pred_count, out=np.zeros_like(tp), where=pred_count > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    denom = support + pred_count - tp
    iou = np.divide(tp, denom, out=np.zeros_like(tp), where=denom > 0)
    f1 = np.divide(2.0 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) > 0)
    acc = tp.sum() / total if total > 0 else 0.0
    weighted_iou = (iou * support).sum() / total if total > 0 else 0.0
    macro_iou = iou.mean() if len(iou) > 0 else 0.0
    return {
        "total_points": int(total),
        "accuracy": float(acc),
        "weighted_iou": float(weighted_iou),
        "macro_iou": float(macro_iou),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "support": support.astype(np.int64),
    }


def load_model(args, device):
    model_args = SimpleNamespace(dropout=args.dropout)
    model = Pct(model_args, num_classes=args.num_classes).to(device)
    model = nn.DataParallel(model)
    state = torch.load(args.model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def iter_csv_files(data_dir, max_files=0):
    csv_files = sorted(
        os.path.join(data_dir, name)
        for name in os.listdir(data_dir)
        if name.lower().endswith(".csv")
    )
    if max_files and max_files > 0:
        csv_files = csv_files[:max_files]
    return csv_files


def evaluate_csv(csv_file, model, args, device):
    file_confusion = np.zeros((args.num_classes, args.num_classes), dtype=np.int64)
    point_count = 0
    sample_count = 0
    error = ""

    try:
        dataset = BioPointCloud(
            csv_path=csv_file,
            num_points=args.num_points,
            use_chunk=False,
            spatial_chunk=False,
            augment=False,
            shuffle=False,
            seed=args.seed,
            pixel_size=args.pixel_size,
        )
        raw_points = len(dataset.coords) if hasattr(dataset, "coords") else 0

        for sample_idx in range(args.samples_per_csv):
            if args.seed >= 0:
                np.random.seed(args.seed + sample_idx)
            data, label = dataset[0]
            data_padded, label_padded, valid_points = pad_points(data, label, args.num_points)

            data_tensor = torch.from_numpy(data_padded).float().unsqueeze(0).to(device)
            data_tensor = data_tensor.permute(0, 2, 1)
            with torch.no_grad():
                logits = model(data_tensor)
                preds = logits.max(dim=2)[1].detach().cpu().numpy()[0]

            update_confusion(
                file_confusion,
                label_padded[:valid_points],
                preds[:valid_points],
                args.num_classes,
            )
            point_count += int(valid_points)
            sample_count += 1

    except Exception as exc:
        raw_points = 0
        error = repr(exc)

    metrics = metrics_from_confusion(file_confusion)
    return {
        "csv_file": csv_file,
        "file_name": os.path.basename(csv_file),
        "raw_points": int(raw_points),
        "evaluated_points": int(point_count),
        "samples": int(sample_count),
        "error": error,
        "confusion": file_confusion,
        "metrics": metrics,
    }


def write_outputs(results, total_confusion, args):
    os.makedirs(args.output_dir, exist_ok=True)
    report_path = os.path.join(args.output_dir, "csv_error_report.csv")
    worst_path = os.path.join(args.output_dir, "worst_csv.csv")
    confusion_path = os.path.join(args.output_dir, "confusion_matrix.csv")
    summary_path = os.path.join(args.output_dir, "summary.json")

    metric_rows = []
    for result in results:
        metrics = result["metrics"]
        row = {
            "file_name": result["file_name"],
            "csv_file": result["csv_file"],
            "raw_points": result["raw_points"],
            "evaluated_points": result["evaluated_points"],
            "samples": result["samples"],
            "accuracy": metrics["accuracy"],
            "weighted_iou": metrics["weighted_iou"],
            "macro_iou": metrics["macro_iou"],
            "error": result["error"],
        }
        for class_id in range(args.num_classes):
            row[f"class_{class_id}_support"] = int(metrics["support"][class_id])
            row[f"class_{class_id}_precision"] = float(metrics["precision"][class_id])
            row[f"class_{class_id}_recall"] = float(metrics["recall"][class_id])
            row[f"class_{class_id}_f1"] = float(metrics["f1"][class_id])
            row[f"class_{class_id}_iou"] = float(metrics["iou"][class_id])
        metric_rows.append(row)

    metric_rows.sort(key=lambda row: (row["error"] != "", row["weighted_iou"]))
    fieldnames = list(metric_rows[0].keys()) if metric_rows else []
    with open(report_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metric_rows)

    worst_rows = [row for row in metric_rows if not row["error"]][: args.top_k]
    with open(worst_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(worst_rows)

    np.savetxt(confusion_path, total_confusion, fmt="%d", delimiter=",")

    summary_metrics = metrics_from_confusion(total_confusion)
    summary = {
        "data_dir": args.data_dir,
        "model_path": args.model_path,
        "num_files": len(results),
        "num_errors": sum(1 for r in results if r["error"]),
        "num_points": args.num_points,
        "samples_per_csv": args.samples_per_csv,
        "accuracy": summary_metrics["accuracy"],
        "weighted_iou": summary_metrics["weighted_iou"],
        "macro_iou": summary_metrics["macro_iou"],
        "class_iou": [float(x) for x in summary_metrics["iou"]],
        "class_recall": [float(x) for x in summary_metrics["recall"]],
        "class_precision": [float(x) for x in summary_metrics["precision"]],
        "class_support": [int(x) for x in summary_metrics["support"]],
        "outputs": {
            "csv_error_report": report_path,
            "worst_csv": worst_path,
            "confusion_matrix": confusion_path,
        },
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


def main():
    parser = argparse.ArgumentParser(description="Per-CSV error analysis for StormSeg checkpoints")
    parser.add_argument("--data_dir", type=str, required=True, help="directory containing CSV files to evaluate")
    parser.add_argument("--model_path", type=str, required=True, help="checkpoint path, usually checkpoints/.../models/model.t7")
    parser.add_argument("--output_dir", type=str, default="checkpoints/csv_error_analysis", help="analysis output directory")
    parser.add_argument("--num_points", type=int, default=16384, help="model input point count")
    parser.add_argument("--num_classes", type=int, default=3, help="number of classes")
    parser.add_argument("--dropout", type=float, default=0.35, help="dropout value used by the checkpoint architecture")
    parser.add_argument("--samples_per_csv", type=int, default=1, help="random samples to evaluate from each CSV")
    parser.add_argument("--top_k", type=int, default=100, help="number of lowest-IoU CSVs written to worst_csv.csv")
    parser.add_argument("--max_files", type=int, default=0, help="debug limit; 0 means all files")
    parser.add_argument("--seed", type=int, default=42, help="sampling seed; set negative for non-deterministic sampling")
    parser.add_argument("--pixel_size", type=float, default=160.0, help="pixel size used by BioPointCloud")
    parser.add_argument("--no_cuda", type=str, default="False", help="disable CUDA when True")
    args = parser.parse_args()

    args.cuda = torch.cuda.is_available() and not str2bool(args.no_cuda)
    device = torch.device("cuda" if args.cuda else "cpu")
    print(f"Using device: {device}")
    print(f"Loading model: {args.model_path}")
    model = load_model(args, device)

    csv_files = iter_csv_files(args.data_dir, args.max_files)
    if not csv_files:
        raise ValueError(f"No CSV files found in {args.data_dir}")
    print(f"Found {len(csv_files)} CSV files")

    total_confusion = np.zeros((args.num_classes, args.num_classes), dtype=np.int64)
    results = []
    for idx, csv_file in enumerate(csv_files, start=1):
        print(f"[{idx}/{len(csv_files)}] {os.path.basename(csv_file)}")
        result = evaluate_csv(csv_file, model, args, device)
        results.append(result)
        total_confusion += result["confusion"]
        metrics = result["metrics"]
        if result["error"]:
            print(f"  ERROR: {result['error']}")
        else:
            print(
                f"  points={result['raw_points']} eval_points={result['evaluated_points']} "
                f"acc={metrics['accuracy']:.4f} weighted_iou={metrics['weighted_iou']:.4f} "
                f"macro_iou={metrics['macro_iou']:.4f}"
            )

    summary = write_outputs(results, total_confusion, args)
    print("\nSummary")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
