"""Verify full-CSV 2D feature construction on one dataset file."""

import argparse
from pathlib import Path

from data import BioPointCloud


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", help="Directory containing CSV files")
    parser.add_argument("--num_points", type=int, default=128, help="Points sampled for the smoke test")
    args = parser.parse_args()

    files = sorted(Path(args.data_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {args.data_dir}")

    dataset = BioPointCloud(
        str(files[0]),
        num_points=max(1, args.num_points),
        use_chunk=False,
        augment=False,
        shuffle=False,
        use_2d_features=True,
    )
    points, labels = dataset[0]
    print(
        "SAMPLE",
        files[0].name,
        points.shape,
        labels.shape,
        points.dtype,
        labels.dtype,
        "has_full_features",
        getattr(dataset, "features_2d", None) is not None,
    )


if __name__ == "__main__":
    main()
