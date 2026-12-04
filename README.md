# STORM-Seg

STORM-Seg is a PyTorch point-cloud segmentation pipeline for classifying individual localizations in three-dimensional stochastic optical reconstruction microscopy (STORM) data. The network combines local PointNet++-style grouping, transformer-based contextual feature learning, and an encoder-decoder segmentation head.

This release includes four Figure 2 point clouds in `Test/` and a pretrained model bundle in `model/model.t7`. After installation, follow [Predict the Figure 2 samples](#predict-the-figure-2-samples) to export per-localization predictions with the primary PCT model.

## Repository contents

| Path | Purpose |
| --- | --- |
| `Test/` | Four Figure 2 CSV files for prediction export |
| `model/model.t7` | Pretrained model bundle containing the primary PCT and six auxiliary components |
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

## Input data

Each sample is a CSV file. STORM-Seg expects the following column order:

1. Integer class label (`cat` is recommended).
2. X coordinate.
3. Y coordinate.
4. Z coordinate.

Additional columns may be present, but the first four columns retain the meaning above. The default three-class configuration uses labels `0`, `1`, and `2`.

The four bundled files each contain 18 columns. Every row has `cat=1`, which selects it for prediction. Computing three-class accuracy, F1, or IoU requires independent reference labels for those rows.

| File in `Test/` | Localizations |
| --- | ---: |
| `Figure2_01.csv` | 46,999 |
| `Figure2_02.csv` | 35,622 |
| `Figure2_03.csv` | 26,775 |
| `Figure2_04.csv` | 43,103 |

Inspect all four files from the repository root.

```bash
python check_data.py Test --max_files 4
```

## Installation

Linux, an NVIDIA GPU, a CUDA toolkit compatible with the installed PyTorch build, and a working C++/CUDA compiler are recommended.

1. Create and activate a Python environment.
2. Install a CUDA-compatible PyTorch build from the official PyTorch instructions.
3. Install Python dependencies and compile the bundled PointNet++ operators:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation ./pointnet2_ops_lib
```

Confirm that the extension imports successfully:

```bash
python -c "from pointnet2_ops import pointnet2_utils; print('pointnet2_ops OK')"
```

## Predict the Figure 2 samples

The checkpoint identifies the model as `random_mean_full1022_context`. Its `components` dictionary contains `primary`, `geometry`, `context`, `voxel`, `correction`, `shape`, and `context_delta`. The bundled prediction script loads a PCT state dictionary directly. The following workflow runs the primary component only. Reproducing the combined model requires additional inference code for the auxiliary components.

From the repository root, extract the primary weights once.

```bash
python -c "import torch; b = torch.load('model/model.t7', map_location='cpu', weights_only=True); torch.save(b['components']['primary']['state_dict'], 'model/primary_pct.t7')"
```

Run the XYZ-input, three-class model on the four CSVs. The command supplies `Test` for both required directory arguments. In prediction mode the script reads only `--test_dir`.

```bash
python generate_pre.py \
  --generate_predictions \
  --train_dir Test \
  --test_dir Test \
  --model_path model/primary_pct.t7 \
  --exp_name figure2_primary \
  --num_classes 3 \
  --num_points 16384 \
  --use_2d_features False
```

The exporter processes `cat=1` rows in file order, in blocks of 16,384 points for this example. It pads the final block for inference and writes one class ID (`0`, `1`, or `2`) back to each selected row. Output CSVs retain the original row order and other columns.

Look in `checkpoints/figure2_primary/predicted_csv/` for `predicted_Figure2_01.csv` through `predicted_Figure2_04.csv` and `prediction_summary.txt`. Each predicted CSV should have the same number of localizations as its input in the table above.

## Training

Provide your own labeled training and validation directories for training. Example three-class training command:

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
  --model_path model/primary_pct.t7 \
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
  --model_path model/primary_pct.t7
```

## Optional 2D features

Set `--use_2d_features True` to append five XY-plane local statistics to XYZ, producing an eight-channel input. The model automatically adjusts `input_dims` to `8`. Checkpoints trained with three-channel and eight-channel inputs are not interchangeable.

```bash
python verify_fullcsv_2d.py path/to/csv_directory --num_points 128
```

## Error analysis

```bash
python analyze_csv_errors.py \
  --data_dir path/to/test_csv \
  --model_path model/primary_pct.t7 \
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
