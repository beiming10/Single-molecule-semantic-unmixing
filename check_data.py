"""Inspect the schema and basic contents of STORM-Seg CSV datasets."""

import argparse
from pathlib import Path

import pandas as pd


def check_dataset(directory, max_files=3):
    directory = Path(directory)
    files = sorted(directory.glob("*.csv"))
    print(f"\nDirectory: {directory}")
    print(f"CSV files: {len(files)}")
    if not files:
        print("No CSV files found.")
        return

    for path in files[:max_files]:
        try:
            frame = pd.read_csv(path)
            print(f"\nFile: {path.name}")
            print(f"Shape: {frame.shape}")
            print(f"Columns: {frame.columns.tolist()}")
            print("First five rows:")
            print(frame.head())
            print("Dtypes:")
            print(frame.dtypes)
        except Exception as exc:
            print(f"Failed to inspect {path}: {exc}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", help="One or more directories containing CSV files")
    parser.add_argument("--max_files", type=int, default=3, help="Maximum files to inspect per directory")
    args = parser.parse_args()
    for directory in args.directories:
        check_dataset(directory, max_files=max(1, args.max_files))


if __name__ == "__main__":
    main()
