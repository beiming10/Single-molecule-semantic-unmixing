from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd


COMP_RE = re.compile(r"^(?P<name>[A-Za-z]+[0-9]+)_(?P<group>[0-9]+)_(?P<item>[0-9]+)")


def parse_component(text: str, prefix: str) -> dict[str, object]:
    text = text.replace("_removed", "")
    match = COMP_RE.match(text)
    if not match:
        return {
            f"{prefix}_name": text,
            f"{prefix}_group": "",
            f"{prefix}_item": "",
            f"{prefix}_key": text,
        }
    name = match.group("name")
    group = int(match.group("group"))
    item = int(match.group("item"))
    return {
        f"{prefix}_name": name,
        f"{prefix}_group": group,
        f"{prefix}_item": item,
        f"{prefix}_key": f"{name}_{group}_{item}",
    }


def parse_file_name(file_name: str) -> dict[str, object]:
    stem = Path(file_name).stem
    parts = stem.split("_vs_")
    out: dict[str, object] = {"stem": stem}
    prefixes = ["mito", "tube", "clathrin"]
    for idx, prefix in enumerate(prefixes):
        if idx < len(parts):
            out.update(parse_component(parts[idx], prefix))
        else:
            out.update(parse_component("", prefix))
    return out


def safe_div(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def qbin(series: pd.Series, labels: list[str]) -> pd.Series:
    try:
        return pd.qcut(series.rank(method="first"), q=len(labels), labels=labels)
    except Exception:
        return pd.Series(["unknown"] * len(series), index=series.index)


def grid_boundary_stats(df: pd.DataFrame, grid_size: int) -> dict[str, float]:
    if "cat" not in df.columns or not {"x", "y"}.issubset(df.columns):
        return {
            "c12_mixed_cell_ratio": 0.0,
            "c12_neighbor_cell_ratio": 0.0,
            "c12_xy_centroid_dist": 0.0,
        }

    sub = df[df["cat"].isin([1, 2])][["cat", "x", "y"]].dropna()
    if sub.empty or not (sub["cat"] == 1).any() or not (sub["cat"] == 2).any():
        return {
            "c12_mixed_cell_ratio": 0.0,
            "c12_neighbor_cell_ratio": 0.0,
            "c12_xy_centroid_dist": 0.0,
        }

    x_min, x_max = sub["x"].min(), sub["x"].max()
    y_min, y_max = sub["y"].min(), sub["y"].max()
    x_span = max(float(x_max - x_min), 1e-9)
    y_span = max(float(y_max - y_min), 1e-9)
    gx = np.floor((sub["x"].to_numpy() - x_min) / x_span * (grid_size - 1)).astype(np.int32)
    gy = np.floor((sub["y"].to_numpy() - y_min) / y_span * (grid_size - 1)).astype(np.int32)
    cats = sub["cat"].to_numpy()

    cells_1 = set(zip(gx[cats == 1], gy[cats == 1]))
    cells_2 = set(zip(gx[cats == 2], gy[cats == 2]))
    either = cells_1 | cells_2
    mixed = cells_1 & cells_2

    near_2: set[tuple[int, int]] = set()
    for cx, cy in cells_2:
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                near_2.add((cx + dx, cy + dy))
    neighbor = cells_1 & near_2

    c1 = sub[sub["cat"] == 1][["x", "y"]].mean().to_numpy(dtype=float)
    c2 = sub[sub["cat"] == 2][["x", "y"]].mean().to_numpy(dtype=float)
    centroid_dist = float(np.linalg.norm(c1 - c2))

    return {
        "c12_mixed_cell_ratio": safe_div(len(mixed), len(either)),
        "c12_neighbor_cell_ratio": safe_div(len(neighbor), len(cells_1)),
        "c12_xy_centroid_dist": centroid_dist,
    }


def csv_shape_stats(csv_path: str, grid_size: int) -> dict[str, float]:
    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        return {"shape_error": repr(exc)}

    out: dict[str, float] = {"shape_error": ""}
    out["full_points"] = float(len(df))

    if "cat" in df.columns:
        counts = df["cat"].value_counts().to_dict()
        total = max(len(df), 1)
        for cls in (0, 1, 2):
            out[f"full_class_{cls}_ratio"] = safe_div(float(counts.get(cls, 0)), total)
        out["full_c2_to_c1_ratio"] = safe_div(float(counts.get(2, 0)), float(counts.get(1, 0)))

    for col in ("x", "y", "z"):
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce")
            out[f"{col}_range"] = float(vals.max() - vals.min())

    x_range = out.get("x_range", 0.0)
    y_range = out.get("y_range", 0.0)
    z_range = out.get("z_range", 0.0)
    out["xy_area"] = float(max(x_range * y_range, 1e-9))
    out["xyz_volume"] = float(max(x_range * y_range * max(z_range, 1e-9), 1e-9))
    out["xy_density"] = safe_div(out["full_points"], out["xy_area"])
    out["xyz_density"] = safe_div(out["full_points"], out["xyz_volume"])
    out.update(grid_boundary_stats(df, grid_size))
    return out


def summarize_group(df: pd.DataFrame, group_col: str, min_count: int, out_dir: Path) -> pd.DataFrame:
    rows = []
    for key, sub in df.groupby(group_col, dropna=False):
        if len(sub) < min_count:
            continue
        rows.append(
            {
                group_col: key,
                "count": len(sub),
                "mean_weighted_iou": sub["weighted_iou"].mean(),
                "median_weighted_iou": sub["weighted_iou"].median(),
                "low_iou_rate_lt_0_82": (sub["weighted_iou"] < 0.82).mean(),
                "mean_class_1_iou": sub["class_1_iou"].mean(),
                "mean_class_2_iou": sub["class_2_iou"].mean(),
                "mean_class_2_precision": sub["class_2_precision"].mean(),
                "mean_class_2_recall": sub["class_2_recall"].mean(),
                "mean_c12_neighbor_cell_ratio": sub.get("c12_neighbor_cell_ratio", pd.Series(dtype=float)).mean(),
                "mean_c12_mixed_cell_ratio": sub.get("c12_mixed_cell_ratio", pd.Series(dtype=float)).mean(),
                "mean_full_class_2_ratio": sub.get("full_class_2_ratio", pd.Series(dtype=float)).mean(),
                "mean_raw_points": sub["raw_points"].mean(),
            }
        )
    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values(["mean_weighted_iou", "count"], ascending=[True, False])
        result.to_csv(out_dir / f"group_by_{group_col}.csv", index=False)
    return result


def corr_table(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    candidates = [
        "raw_points",
        "full_points",
        "full_class_0_ratio",
        "full_class_1_ratio",
        "full_class_2_ratio",
        "full_c2_to_c1_ratio",
        "x_range",
        "y_range",
        "z_range",
        "xy_area",
        "xy_density",
        "c12_mixed_cell_ratio",
        "c12_neighbor_cell_ratio",
        "c12_xy_centroid_dist",
    ]
    rows = []
    for col in candidates:
        if col in df.columns:
            x = pd.to_numeric(df[col], errors="coerce")
            y = pd.to_numeric(df["weighted_iou"], errors="coerce")
            valid = x.notna() & y.notna()
            if valid.sum() > 2 and x[valid].nunique() > 1:
                rows.append({"feature": col, "corr_with_weighted_iou": x[valid].corr(y[valid]), "valid_count": int(valid.sum())})
    result = pd.DataFrame(rows).sort_values("corr_with_weighted_iou")
    result.to_csv(out_dir / "feature_correlations.csv", index=False)
    return result


def md_table(df: pd.DataFrame, max_rows: int | None = None) -> str:
    if max_rows is not None:
        df = df.head(max_rows)
    if df.empty:
        return "_No rows._"
    display = df.copy()
    for col in display.columns:
        if pd.api.types.is_float_dtype(display[col]):
            display[col] = display[col].map(lambda x: "" if pd.isna(x) else f"{x:.6f}")
        else:
            display[col] = display[col].map(lambda x: "" if pd.isna(x) else str(x))
    headers = [str(c) for c in display.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in display.iterrows():
        values = [str(row[c]).replace("|", "/") for c in display.columns]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_markdown(
    df: pd.DataFrame,
    out_dir: Path,
    group_results: dict[str, pd.DataFrame],
    corr: pd.DataFrame,
    summary: dict[str, object],
) -> None:
    worst = df.sort_values("weighted_iou").head(20)
    best_iou = float(df["weighted_iou"].mean())
    low_rate = float((df["weighted_iou"] < 0.82).mean())

    lines: list[str] = []
    lines.append("# Test CSV Error Pattern Summary")
    lines.append("")
    lines.append(f"- CSV count: {len(df)}")
    lines.append(f"- Mean weighted IoU: {best_iou:.6f}")
    lines.append(f"- Low-IoU rate (<0.82): {low_rate:.2%}")
    if summary:
        lines.append(f"- Global weighted IoU from source summary: {summary.get('weighted_iou', 'NA')}")
        lines.append(f"- Global class IoU: {summary.get('class_iou', 'NA')}")
    lines.append("")

    lines.append("## Worst CSV Files")
    lines.append("")
    lines.append(md_table(worst[["file_name", "weighted_iou", "macro_iou", "class_1_iou", "class_2_iou", "class_2_precision", "class_2_recall", "raw_points"]]))
    lines.append("")

    lines.append("## Worst Groups")
    for name, result in group_results.items():
        if result.empty:
            continue
        lines.append("")
        lines.append(f"### {name}")
        cols = [name, "count", "mean_weighted_iou", "low_iou_rate_lt_0_82", "mean_class_1_iou", "mean_class_2_iou", "mean_class_2_precision", "mean_class_2_recall"]
        lines.append(md_table(result[cols], max_rows=12))

    lines.append("")
    lines.append("## Feature Correlations")
    lines.append("")
    lines.append(md_table(corr))
    lines.append("")

    lines.append("## Spatial / Boundary Buckets")
    for bucket in ["c12_neighbor_bin", "c12_mixed_bin", "class2_ratio_bin", "raw_points_bin", "xy_density_bin"]:
        if bucket not in df.columns:
            continue
        sub = df.groupby(bucket, observed=False).agg(
            count=("weighted_iou", "size"),
            mean_weighted_iou=("weighted_iou", "mean"),
            mean_class_1_iou=("class_1_iou", "mean"),
            mean_class_2_iou=("class_2_iou", "mean"),
            mean_class_2_precision=("class_2_precision", "mean"),
            mean_class_2_recall=("class_2_recall", "mean"),
        ).reset_index()
        sub.to_csv(out_dir / f"bucket_{bucket}.csv", index=False)
        lines.append("")
        lines.append(f"### {bucket}")
        lines.append(md_table(sub))

    (out_dir / "group_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Group StormSeg per-CSV error patterns.")
    parser.add_argument("--report_csv", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--summary_json", default="")
    parser.add_argument("--grid_size", type=int, default=64)
    parser.add_argument("--min_group_count", type=int, default=8)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = pd.read_csv(args.report_csv)
    parsed = pd.DataFrame([parse_file_name(name) for name in report["file_name"]])
    df = pd.concat([report, parsed], axis=1)

    stats = []
    for _, row in df.iterrows():
        csv_path = row.get("csv_file")
        if not isinstance(csv_path, str) or not os.path.exists(csv_path):
            csv_path = os.path.join(args.data_dir, row["file_name"])
        item = {"file_name": row["file_name"]}
        item.update(csv_shape_stats(csv_path, args.grid_size))
        stats.append(item)
    stats_df = pd.DataFrame(stats)
    df = df.merge(stats_df, on="file_name", how="left")

    df["c12_neighbor_bin"] = qbin(df["c12_neighbor_cell_ratio"].fillna(0), ["low", "mid", "high"])
    df["c12_mixed_bin"] = qbin(df["c12_mixed_cell_ratio"].fillna(0), ["low", "mid", "high"])
    df["class2_ratio_bin"] = qbin(df["full_class_2_ratio"].fillna(0), ["low", "mid", "high"])
    df["raw_points_bin"] = qbin(df["raw_points"].fillna(0), ["low", "mid", "high"])
    df["xy_density_bin"] = qbin(df["xy_density"].fillna(0), ["low", "mid", "high"])

    df.to_csv(out_dir / "csv_error_with_shape_features.csv", index=False)

    group_cols = [
        "mito_name",
        "mito_group",
        "mito_key",
        "tube_name",
        "tube_group",
        "tube_key",
        "clathrin_name",
        "clathrin_group",
        "clathrin_key",
        "c12_neighbor_bin",
        "c12_mixed_bin",
        "class2_ratio_bin",
        "raw_points_bin",
        "xy_density_bin",
    ]
    group_results = {col: summarize_group(df, col, args.min_group_count, out_dir) for col in group_cols if col in df.columns}
    corr = corr_table(df, out_dir)

    summary = {}
    if args.summary_json and os.path.exists(args.summary_json):
        summary = json.loads(Path(args.summary_json).read_text(encoding="utf-8"))
    write_markdown(df, out_dir, group_results, corr, summary)
    print(f"Wrote grouped analysis to {out_dir}")


if __name__ == "__main__":
    main()
