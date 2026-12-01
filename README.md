# STORM-Seg

STORM-Seg is a PyTorch point-cloud segmentation pipeline for classifying individual localizations in three-dimensional stochastic optical reconstruction microscopy (STORM) data. The network combines local PointNet++-style grouping, transformer-based contextual feature learning, and an encoder-decoder segmentation head.

This repository is a code-only release. It intentionally contains no model weights, checkpoints, training logs, or experimental datasets.

## Repository contents

| Path | Purpose |
| --- | --- |
| `main.py` | Training, fine-tuning, evaluation, losses, metrics, and checkpoint selection |
| `model.py` | STORM-Seg/PCT encoder-decoder architecture |
| `data.py` | CSV datasets, coordinate normalization, augmentation, sampling, patch sampling, and optional 2D features |
| `util.py` | Point-cloud grouping and loss helpers |
| `generate_pre.py` | Evaluation, visualization, and CSV prediction export |
| `analyze_csv_errors.py` | Per-CSV error analysis and difficult-sample ranking |
| `group_error_patterns.py` | Grouping and summarizing CSV error patterns |
| `check_data.py` | Dataset schema inspection utility |
| `verify_fullcsv_2d.py` | Smoke test for optional full-CSV 2D feature construction |
| `pointnet2_ops_lib/` | CUDA/C++ PointNet++ operators required by `util.py` |

Only one active copy of each source file is included. Historical backups, notebook checkpoints, compiled extensions, server-specific scripts, data, logs, and trained models are excluded.

## Input data

Each sample is a CSV file. STORM-Seg expects the following column order:

1. Integer class label (`cat` is recommended).
2. X coordinate.
3. Y coordinate.
4. Z coordinate.

Additional columns may be present, but the first four columns retain the meaning above. The default three-class configuration uses labels `0`, `1`, and `2`.

Inspect a dataset before training:

```bash
python check_data.py path/to/train_csv path/to/validation_csv
```

## Installation

Linux, an NVIDIA GPU, a CUDA toolkit compatible with the installed PyTorch build, and a working C++/CUDA compiler are recommended.

1. Create and activate a Python environment.
2. Install a CUDA-compatible PyTorch build from the official PyTorch instructions.
3. Install Python dependencies and compile the bundled PointNet++ operators:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install ./pointnet2_ops_lib
```

Confirm that the extension imports successfully:

```bash
python -c "from pointnet2_ops import pointnet2_utils; print('pointnet2_ops OK')"
```

## Training

Example three-class training command:

```bash
python main.py \
  --train_dir path/to/train_csv \
  --test_dir path/to/validation_csv \
  --exp_name stormseg_example \
  --num_classes 3 \
  --num_points 16384 \
  --batch_size 4 \
  --test_batch_size 4 \
  --epochs 120 \
  --optimizer adamw \
  --lr 0.0001 \
  --weight_decay 0.02 \
  --dropout 0.40 \
  --class_weights 1.0,1.1,2.15 \
  --sampling_strategy balanced_boundary \
  --minority_ratio 0.20 \
  --boundary_ratio 0.12 \
  --use_dice True \
  --dice_weight 0.40 \
  --label_smoothing 0.02 \
  --use_chunk False \
  --spatial_chunk False
```

Outputs are written to `checkpoints/<exp_name>/`. The best checkpoint is selected using validation support-weighted IoU. Class-wise precision, recall, F1-score, support, and IoU-related summaries are also logged.

### Fine-tuning

```bash
python main.py \
  --train_dir path/to/train_csv \
  --test_dir path/to/validation_csv \
  --exp_name stormseg_finetune \
  --num_classes 3 \
  --num_points 16384 \
  --finetune True \
  --model_path path/to/model.t7 \
  --optimizer adamw \
  --lr 0.000005
```

### Evaluation

`main.py` requires both data-directory arguments even in evaluation mode:

```bash
python main.py \
  --train_dir path/to/train_csv \
  --test_dir path/to/test_csv \
  --exp_name stormseg_eval \
  --num_classes 3 \
  --num_points 16384 \
  --eval True \
  --model_path path/to/model.t7
```

## Prediction export

`generate_pre.py` preserves the original CSV rows and updates predictions in the `cat` column. In the current pipeline it predicts only rows whose existing label is `cat=1`; other rows are retained unchanged. Inputs larger than `num_points` are processed in ordered chunks, and a shorter final chunk is temporarily padded for model compatibility before padded predictions are discarded.

```bash
python generate_pre.py \
  --train_dir path/to/train_csv \
  --test_dir path/to/experimental_csv \
  --exp_name stormseg_prediction \
  --num_classes 3 \
  --num_points 16384 \
  --model_path path/to/model.t7 \
  --use_chunk False \
  --spatial_chunk False \
  --generate_predictions
```

Predicted files are written to `checkpoints/<exp_name>/predicted_csv/`.

## Optional 2D features

Set `--use_2d_features True` to append five XY-plane local statistics to XYZ, producing an eight-channel input. The model automatically adjusts `input_dims` to `8`. Checkpoints trained with three-channel and eight-channel inputs are not interchangeable.

```bash
python verify_fullcsv_2d.py path/to/csv_directory --num_points 128
```

## Error analysis

```bash
python analyze_csv_errors.py \
  --data_dir path/to/test_csv \
  --model_path path/to/model.t7 \
  --output_dir outputs/csv_error_analysis \
  --num_points 16384 \
  --num_classes 3

python group_error_patterns.py \
  --report_csv outputs/csv_error_analysis/csv_error_report.csv \
  --data_dir path/to/test_csv \
  --output_dir outputs/error_groups \
  --summary_json outputs/csv_error_analysis/summary.json
```

Run each script with `--help` for the complete option list after installing `pointnet2_ops`.

## Reproducibility notes

- Training and validation directories should contain disjoint CSV files.
- Coordinate preprocessing and input channel count must match between training and inference.
- `num_points`, `num_classes`, `use_2d_features`, and the model architecture must match the checkpoint.
- Report per-class metrics in addition to support-weighted IoU when classes are imbalanced.
- Model files loaded with `torch.load` must come from a trusted source.

## Models and data

No model weights or datasets are included. Add download links and data-access conditions separately if these artifacts are released later.

## License

No software license is included in this export. Before publishing the repository, the copyright holder must select and add an open-source license, and verify the license compatibility and attribution requirements of the bundled `pointnet2_ops` source.

## Citation

Add the final STORM-Seg publication citation here when it becomes available. The architecture was inspired in part by PCT:

```bibtex
@article{guo2021pct,
  title={PCT: Point Cloud Transformer},
  author={Guo, Meng-Hao and Cai, Jun-Xiong and Liu, Zheng-Ning and Mu, Tai-Jiang and Martin, Ralph R. and Hu, Shi-Min},
  journal={Computational Visual Media},
  volume={7},
  pages={187--199},
  year={2021}
}
```
