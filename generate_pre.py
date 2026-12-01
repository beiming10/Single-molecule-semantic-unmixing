from __future__ import print_function
import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from data import ModelNet40
from model import Pct
import numpy as np
from torch.utils.data import DataLoader
from util import cal_loss, IOStream
import sklearn.metrics as metrics
from data import BioPointCloud
from data import MultiCSVBioPointCloud
from data import build_point_features
from data import compute_2d_point_features
from data import append_precomputed_2d_features
import pandas as pd
import glob

import time 
import shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    import seaborn as sns
    SEABORN_AVAILABLE = True
except ImportError:
    print("seaborn 未安装，将使用matplotlib绘制混淆矩阵")
    SEABORN_AVAILABLE = False

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    print("plotly 未安装，将跳过交互式可视化")
    PLOTLY_AVAILABLE = False

import pandas as pd
from pathlib import Path

try:
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
except:
    print("中文字体设置失败，将使用英文标签")

def adaptive_sample_points(data, label, target_num_points):
    """
    自适应采样函数：当实际点数少于目标点数时，使用实际点数
    
    Args:
        data: (N, 3) 点云数据
        label: (N,) 标签数据
        target_num_points: 目标采样点数
    
    Returns:
        sampled_data: (num_points, 3) 采样后的点云
        sampled_label: (num_points,) 采样后的标签
        actual_num_points: 实际使用的点数
    """
    actual_points = data.shape[0]
    
    if actual_points <= target_num_points:
        # 实际点数不足，使用全部点
        actual_num_points = actual_points
        return data, label, actual_num_points
    else:
        # 实际点数充足，随机采样
        choice = np.random.choice(actual_points, target_num_points, replace=False)
        sampled_data = data[choice, :]
        sampled_label = label[choice]
        return sampled_data, sampled_label, target_num_points

def pad_points(data, label, target_num_points):
    """
    填充点云到目标点数（用于batch处理）
    
    Args:
        data: (N, 3) 点云数据
        label: (N,) 标签数据
        target_num_points: 目标点数
    
    Returns:
        padded_data: (target_num_points, 3)
        padded_label: (target_num_points,)
    """
    actual_points = data.shape[0]
    
    if actual_points >= target_num_points:
        return data[:target_num_points], label[:target_num_points]
    
    # 需要填充
    pad_size = target_num_points - actual_points
    
    # 重复最后一个点进行填充
    pad_data = np.repeat(data[-1:], pad_size, axis=0)
    pad_label = np.repeat(label[-1:], pad_size, axis=0)
    
    padded_data = np.vstack([data, pad_data])
    padded_label = np.concatenate([label, pad_label])
    
    return padded_data, padded_label

def normalize_coords_like_training(coords):
    """
    Match BioPointCloud preprocessing used during training:
    x/y pixel scaling, z calibration, then the current sample normalization.
    data.py currently calls normalize_coords twice, so this mirrors that path.
    """
    coords = coords.astype(np.float32, copy=True)
    if coords.shape[0] == 0:
        return coords

    coords[:, 0] *= 160.0
    coords[:, 1] *= 160.0
    coords[:, 2] *= 0.72

    def _normalize_once(x):
        x = x.astype(np.float32, copy=True)
        coords_min = np.min(x, axis=0)
        coords_max = np.max(x, axis=0)
        coords_center = (coords_max + coords_min) / 2.0
        max_range_xy = np.max(coords_max[:2] - coords_min[:2])
        x[:, 0:2] = (x[:, 0:2] - coords_center[0:2]) / (max_range_xy / 2.0 + 1e-8)
        z_min, z_max = coords_min[2], coords_max[2]
        x[:, 2] = 2 * (x[:, 2] - z_min) / (z_max - z_min + 1e-8) - 1
        return x

    coords = _normalize_once(coords)
    coords = _normalize_once(coords)
    return coords

def pad_prediction_chunk_to_num_points(chunk, target_num_points):
    """
    Pad only the model input to target_num_points. Predictions from padded
    points are discarded, so output rows stay aligned with the original CSV.
    """
    original_points = chunk.shape[0]
    target_num_points = max(1, int(target_num_points))
    if original_points >= target_num_points:
        return chunk[:target_num_points], target_num_points

    pad_size = target_num_points - original_points
    pad_data = np.repeat(chunk[-1:], pad_size, axis=0)
    padded_chunk = np.vstack([chunk, pad_data]).astype(np.float32, copy=False)
    return padded_chunk, original_points

def predict_indexed_cat1_points(model, coords, device, num_points):
    """
    Predict cat=1 candidate points in their original CSV order.
    Large inputs are split into ordered chunks; each chunk is padded to
    num_points for model compatibility, then truncated back to real points.
    """
    pred_chunks = []
    num_points = max(1, int(num_points))

    for start in range(0, coords.shape[0], num_points):
        chunk = coords[start:start + num_points]
        if chunk.shape[0] == 0:
            continue
        model_chunk, real_count = pad_prediction_chunk_to_num_points(chunk, num_points)
        data_tensor = torch.from_numpy(model_chunk).float().unsqueeze(0).to(device)
        data_tensor = data_tensor.permute(0, 2, 1)
        logits = model(data_tensor)
        preds = logits.max(dim=2)[1].cpu().numpy()[0][:real_count]
        pred_chunks.append(preds.astype(np.int64, copy=False))

    if not pred_chunks:
        return np.array([], dtype=np.int64)
    return np.concatenate(pred_chunks, axis=0)
    
def _init_():
    """
    初始化训练环境，创建必要的目录结构和文件备份
    适配Windows系统
    """
    checkpoint_dir = os.path.join('checkpoints', args.exp_name)
    model_dir = os.path.join(checkpoint_dir, 'models')
    
    os.makedirs(model_dir, exist_ok=True)
    
    files_to_backup = ['main.py', 'model.py', 'util.py', 'data.py']
    
    for file in files_to_backup:
        src = file
        dst = os.path.join(checkpoint_dir, f'{file}.backup')
        try:
            shutil.copy2(src, dst)
            print(f'Successfully backed up {file} to {dst}')
        except Exception as e:
            print(f'Error backing up {file}: {str(e)}')
    
    try:
        with open(os.path.join(checkpoint_dir, 'args.txt'), 'w') as f:
            f.write(str(args))
        print(f'Successfully saved training arguments to {os.path.join(checkpoint_dir, "args.txt")}')
    except Exception as e:
        print(f'Error saving training arguments: {str(e)}')

def save_predictions_to_csv(args, io):
    """
    读取测试数据，仅对cat=1的点进行预测，并将预测结果映射为3和4
    新CSV文件会将cat=1的点替换为预测的类别(3或4)，其他点保持不变
    支持自适应采样点数
    """
    print("="*60)
    print("开始生成预测CSV文件...")
    print("="*60)
    
    # 创建输出目录
    output_dir = os.path.join('checkpoints', args.exp_name, 'predicted_csv')
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载模型
    device = torch.device("cuda" if args.cuda else "cpu")
    print(f"使用设备: {device}")
    
    model = Pct(args, num_classes=args.num_classes).to(device)
    model = nn.DataParallel(model)
    
    print(f"加载模型: {args.model_path}")
    model.load_state_dict(torch.load(args.model_path))
    model = model.eval()
    
    # 获取所有CSV文件路径
    csv_files = sorted(glob.glob(os.path.join(args.test_dir, "*.csv")))
    print(f"找到 {len(csv_files)} 个CSV文件")
    
    print("\n开始预测...")
    with torch.no_grad():
        for csv_idx, csv_file in enumerate(csv_files):
            try:
                # 读取原始CSV文件
                df_original = pd.read_csv(csv_file)
                
                # 检查是否有cat列
                if 'cat' not in df_original.columns:
                    print(f"警告: {os.path.basename(csv_file)} 没有cat列，跳过")
                    continue
                
                # 筛选出cat=1的点
                cat1_mask = df_original['cat'] == 1
                cat1_indices = np.where(cat1_mask)[0]
                num_cat1_points = len(cat1_indices)
                
                print(f"\n文件 {os.path.basename(csv_file)}:")
                print(f"  总点数: {len(df_original)}")
                print(f"  cat=1的点数: {num_cat1_points}")
                
                if num_cat1_points == 0:
                    print(f"  没有cat=1的点，直接复制原文件")
                    # 直接保存原文件
                    base_name = os.path.basename(csv_file)
                    output_file = os.path.join(output_dir, f"predicted_{base_name}")
                    df_original.to_csv(output_file, index=False)
                    continue
                
                # 2D features are computed on the full CSV, then indexed back to cat=1 rows.
                # This mirrors training, where full-file 2D statistics are sampled by row index.
                data = df_original.iloc[cat1_indices, 1:4].values.astype(np.float32)
                data = normalize_coords_like_training(data)
                if args.use_2d_features:
                    all_coords = df_original.iloc[:, 1:4].values.astype(np.float32)
                    all_coords = normalize_coords_like_training(all_coords)
                    full_features_2d = compute_2d_point_features(
                        all_coords,
                        knn_2d_k=args.knn_2d_k,
                        radius_2d=args.radius_2d
                    )
                    data = append_precomputed_2d_features(data, full_features_2d[cat1_indices])
                actual_pred_points = num_cat1_points

                if num_cat1_points < args.num_points:
                    print(f"  cat=1点数 {num_cat1_points} < num_points {args.num_points}，推理阶段临时填充到num_points，输出只写回原始点")
                elif num_cat1_points > args.num_points:
                    print(f"  cat=1点数 {num_cat1_points} > num_points {args.num_points}，按原始顺序分块预测全部cat=1点")
                else:
                    print(f"  cat=1点数等于num_points {args.num_points}，直接推理")

                pred_labels = predict_indexed_cat1_points(model, data, device, args.num_points)
                
                # 将预测结果(0,1)映射到(3,4)
                # 假设模型输出: 0 -> 3, 1 -> 4
                pred_labels_mapped = pred_labels 
                
                # 创建新的DataFrame
                df_new = df_original.copy()
                
                # 只替换cat=1的点；预测结果和cat1_indices严格按顺序对应。
                if len(pred_labels_mapped) != actual_pred_points:
                    raise RuntimeError(
                        f"预测点数不匹配: expected {actual_pred_points}, got {len(pred_labels_mapped)}"
                    )
                df_new.loc[cat1_indices, 'cat'] = pred_labels_mapped.astype(int)
                
                # 生成输出文件名
                base_name = os.path.basename(csv_file)
                output_file = os.path.join(output_dir, f"predicted_{base_name}")
                
                # 保存到新CSV文件
                df_new.to_csv(output_file, index=False)
                
                print(f"  已保存: {output_file}")
                
                # 显示预测统计
                unique, counts = np.unique(pred_labels_mapped, return_counts=True)
                stats = dict(zip(unique, counts))
                print(f"  预测类别分布: {stats}")
                
                # 显示最终cat列的分布
                final_cat_dist = df_new['cat'].value_counts().sort_index().to_dict()
                print(f"  最终cat列分布: {final_cat_dist}")
                
            except Exception as e:
                print(f"处理 {csv_file} 时出错: {str(e)}")
                import traceback
                traceback.print_exc()
                continue
    
    print(f"\n所有预测CSV文件已保存到: {output_dir}")
    print("="*60)
    
    # 生成汇总报告
    summary_file = os.path.join(output_dir, "prediction_summary.txt")
    with open(summary_file, 'w') as f:
        f.write("预测结果汇总\n")
        f.write("="*60 + "\n")
        f.write(f"测试数据目录: {args.test_dir}\n")
        f.write(f"模型路径: {args.model_path}\n")
        f.write(f"目标采样点数: {args.num_points}\n")
        f.write(f"处理文件数: {len(csv_files)}\n")
        f.write(f"输出目录: {output_dir}\n")
        f.write(f"预测逻辑: 仅对原CSV中cat=1的点进行预测；输入点顺序与写回行号一一对应；推理阶段临时填充到num_points但不写回填充点；超过num_points时顺序分块覆盖全部cat=1点\n")
        f.write(f"预测映射: 直接写回模型输出类别ID\n")
        f.write("="*60 + "\n")
    
    print(f"预测汇总报告已保存到: {summary_file}")
    io.cprint(f"预测CSV生成完成，输出目录: {output_dir}")

def create_confusion_matrix_visualization(true_labels, pred_labels, num_classes, save_path=None):
    """
    创建混淆矩阵可视化
    """
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(true_labels, pred_labels, labels=range(num_classes))
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    if SEABORN_AVAILABLE:
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=range(num_classes), 
                    yticklabels=range(num_classes),
                    ax=ax)
    else:
        im = ax.imshow(cm, cmap='Blues')
        
        for i in range(num_classes):
            for j in range(num_classes):
                ax.text(j, i, str(cm[i, j]), 
                       ha="center", va="center", 
                       color="white" if cm[i, j] > cm.max() / 2 else "black")
        
        ax.set_xticks(range(num_classes))
        ax.set_yticks(range(num_classes))
        ax.set_xticklabels(range(num_classes))
        ax.set_yticklabels(range(num_classes))
        
        plt.colorbar(im, ax=ax)
    
    ax.set_xlabel('Predicted Labels')
    ax.set_ylabel('True Labels')
    ax.set_title('Confusion Matrix')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
    else:
        return fig

def create_point_cloud_visualization(points, true_labels, pred_labels, sample_idx=0):
    """
    创建点云分割结果的可视化
    """
    if not PLOTLY_AVAILABLE:
        print("Plotly不可用，跳过点云可视化")
        return None
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('True Labels', 'Predicted Labels'),
        specs=[[{'type': 'scatter3d'}, {'type': 'scatter3d'}]]
    )
    
    colors = ['red', 'green', 'blue', 'yellow', 'purple', 'orange', 'cyan', 'magenta']
    
    unique_true = np.unique(true_labels)
    for i, label in enumerate(unique_true):
        mask = true_labels == label
        if np.any(mask):
            fig.add_trace(
                go.Scatter3d(
                    x=points[mask, 0], y=points[mask, 1], z=points[mask, 2],
                    mode='markers',
                    marker=dict(
                        size=2,
                        color=colors[i % len(colors)],
                        opacity=0.8
                    ),
                    name=f'True Class {label}',
                    showlegend=True
                ),
                row=1, col=1
            )
    
    unique_pred = np.unique(pred_labels)
    for i, label in enumerate(unique_pred):
        mask = pred_labels == label
        if np.any(mask):
            fig.add_trace(
                go.Scatter3d(
                    x=points[mask, 0], y=points[mask, 1], z=points[mask, 2],
                    mode='markers',
                    marker=dict(
                        size=2,
                        color=colors[i % len(colors)],
                        opacity=0.8
                    ),
                    name=f'Pred Class {label}',
                    showlegend=True
                ),
                row=1, col=2
            )
    
    fig.update_layout(
        title=f'Point Cloud Segmentation - Sample {sample_idx}',
        height=600,
        showlegend=True
    )
    
    return fig

def create_error_analysis_plot(points, true_labels, pred_labels, sample_idx=0):
    """
    创建错误分析图
    """
    if not PLOTLY_AVAILABLE:
        print("Plotly不可用，跳过错误分析可视化")
        return None
    
    correct_mask = (true_labels == pred_labels)
    error_mask = (true_labels != pred_labels)
    
    fig = go.Figure()
    
    if np.any(correct_mask):
        fig.add_trace(go.Scatter3d(
            x=points[correct_mask, 0], y=points[correct_mask, 1], z=points[correct_mask, 2],
            mode='markers',
            marker=dict(size=2, color='green', opacity=0.6),
            name='Correct'
        ))
    
    if np.any(error_mask):
        fig.add_trace(go.Scatter3d(
            x=points[error_mask, 0], y=points[error_mask, 1], z=points[error_mask, 2],
            mode='markers',
            marker=dict(size=3, color='red', opacity=0.8, symbol='x'),
            name='Incorrect'
        ))
    
    accuracy = np.mean(correct_mask)
    fig.update_layout(
        title=f'Error Analysis - Sample {sample_idx} (Accuracy: {accuracy:.3f})',
        scene=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Z'
        ),
        height=600
    )
    
    return fig

def save_visualization_results(results_dir, sample_data, sample_idx):
    """
    保存可视化结果到文件
    """
    os.makedirs(results_dir, exist_ok=True)
    
    points, true_labels, pred_labels = sample_data
    
    try:
        np.savez(f'{results_dir}/sample_{sample_idx}.npz',
                 points=points, true_labels=true_labels, pred_labels=pred_labels)
        
        if PLOTLY_AVAILABLE:
            pc_fig = create_point_cloud_visualization(points, true_labels, pred_labels, sample_idx)
            if pc_fig is not None:
                pc_fig.write_html(f'{results_dir}/point_cloud_{sample_idx}.html')
                
                try:
                    pc_fig.write_image(f'{results_dir}/point_cloud_{sample_idx}.png')
                except Exception as e:
                    print(f"警告: 无法保存PNG图片: {e}")
            
            error_fig = create_error_analysis_plot(points, true_labels, pred_labels, sample_idx)
            if error_fig is not None:
                error_fig.write_html(f'{results_dir}/error_analysis_{sample_idx}.html')
                
                try:
                    error_fig.write_image(f'{results_dir}/error_analysis_{sample_idx}.png')
                except Exception as e:
                    print(f"警告: 无法保存PNG图片: {e}")
        else:
            print(f"Plotly不可用，仅为样本{sample_idx}保存数据文件")
        
        print(f"可视化结果已保存到: {results_dir}/sample_{sample_idx}.*")
        
    except Exception as e:
        print(f"保存可视化结果时出错: {e}")

def calculate_per_class_accuracy(true_labels, pred_labels, num_classes):
    """
    计算每个类别的准确率
    """
    per_class_acc = {}
    
    for class_id in range(num_classes):
        class_mask = (true_labels == class_id)
        class_total = np.sum(class_mask)
        
        if class_total > 0:
            class_correct = np.sum((true_labels == class_id) & (pred_labels == class_id))
            class_acc = class_correct / class_total
            per_class_acc[class_id] = {
                'accuracy': class_acc,
                'total_points': class_total,
                'correct_points': class_correct
            }
        else:
            per_class_acc[class_id] = {
                'accuracy': 0.0,
                'total_points': 0,
                'correct_points': 0
            }
    
    overall_acc = metrics.accuracy_score(true_labels, pred_labels)
    
    return per_class_acc, overall_acc

def print_per_class_accuracy(per_class_acc, io=None):
    """
    打印每个类别的准确率信息
    """
    print("\n" + "="*60)
    print("Per-Class Accuracy Report")
    print("="*60)
    
    output_lines = [
        "\n" + "="*60,
        "Per-Class Accuracy Report",
        "="*60
    ]
    
    for class_id in sorted(per_class_acc.keys()):
        info = per_class_acc[class_id]
        line = f"Class {class_id}: Accuracy = {info['accuracy']:.6f} " \
               f"({info['correct_points']}/{info['total_points']} points)"
        print(line)
        output_lines.append(line)
    
    valid_classes = [info['accuracy'] for info in per_class_acc.values() if info['total_points'] > 0]
    if valid_classes:
        mean_class_acc = np.mean(valid_classes)
        line = f"\nMean Per-Class Accuracy: {mean_class_acc:.6f}"
        print(line)
        output_lines.append(line)
    
    print("="*60 + "\n")
    output_lines.append("="*60 + "\n")
    
    if io is not None:
        for line in output_lines:
            io.cprint(line)

def create_summary_report(results_dir, true_labels, pred_labels, accuracy, iou, precision, recall, f1, per_class_acc=None):
    """
    创建测试结果汇总报告
    """
    report = metrics.classification_report(true_labels, pred_labels, output_dict=True)
    
    summary = {
        'overall_metrics': {
            'accuracy': accuracy,
            'iou': iou,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        },
        'per_class_metrics': report
    }
    
    if per_class_acc is not None:
        summary['per_class_accuracy'] = {
            str(class_id): {
                'accuracy': info['accuracy'],
                'total_points': int(info['total_points']),
                'correct_points': int(info['correct_points'])
            }
            for class_id, info in per_class_acc.items()
        }
    
    with open(f'{results_dir}/test_summary.json', 'w') as f:
        import json
        json.dump(summary, f, indent=2)
    
    with open(f'{results_dir}/test_report.txt', 'w') as f:
        f.write("点云分割测试结果汇总\n")
        f.write("=" * 50 + "\n")
        f.write(f"总体准确率: {accuracy:.6f}\n")
        f.write(f"IoU: {iou:.6f}\n")
        f.write(f"精确率: {precision:.6f}\n")
        f.write(f"召回率: {recall:.6f}\n")
        f.write(f"F1分数: {f1:.6f}\n")
        
        if per_class_acc is not None:
            f.write("\n" + "=" * 50 + "\n")
            f.write("每个类别的准确率:\n")
            f.write("=" * 50 + "\n")
            for class_id in sorted(per_class_acc.keys()):
                info = per_class_acc[class_id]
                f.write(f"Class {class_id}: {info['accuracy']:.6f} "
                       f"({info['correct_points']}/{info['total_points']} points)\n")
            
            valid_classes = [info['accuracy'] for info in per_class_acc.values() if info['total_points'] > 0]
            if valid_classes:
                mean_class_acc = np.mean(valid_classes)
                f.write(f"\n平均类别准确率: {mean_class_acc:.6f}\n")
        
        f.write("\n分类报告:\n")
        f.write(metrics.classification_report(true_labels, pred_labels))
    
    print(f"测试报告已保存到: {results_dir}/test_report.txt")

def test_with_visualization(args, io):
    """
    带可视化的测试函数
    """
    print("开始加载测试数据集...")
    test_dataset = MultiCSVBioPointCloud(
        data_dir=args.test_dir,
        num_points=args.num_points,
        use_chunk=args.use_chunk,
        chunk_size=args.chunk_size,
        spatial_chunk=args.spatial_chunk,
        grid_size=args.grid_size,
        augment=False,
        shuffle=False,
        skip_short_files=False,
        use_2d_features=args.use_2d_features,
        knn_2d_k=args.knn_2d_k,
        radius_2d=args.radius_2d
    )
    test_loader = DataLoader(test_dataset, num_workers=0,
                            batch_size=args.test_batch_size, shuffle=False, drop_last=False)

    device = torch.device("cuda" if args.cuda else "cpu")
    print(f"使用设备: {device}")

    model = Pct(args, num_classes=args.num_classes).to(device)
    model = nn.DataParallel(model) 
    
    print(f"加载模型: {args.model_path}")
    model.load_state_dict(torch.load(args.model_path))
    model = model.eval()

    all_true = []
    all_pred = []
    
    visualization_samples = []
    
    print("开始测试推理...")
    with torch.no_grad():
        for batch_idx, (data, label) in enumerate(test_loader):
            data, label = data.to(device), label.to(device).squeeze()
            batch_size = data.shape[0]
            
            original_points = data.cpu().numpy()
            
            data = data.permute(0, 2, 1)
            logits = model(data)
            preds = logits.max(dim=2)[1]
            
            batch_true = label.cpu().numpy()
            batch_pred = preds.cpu().numpy()
            
            all_true.append(batch_true)
            all_pred.append(batch_pred)
            
            for i in range(batch_size):
                points = original_points[i]
                true_labels = batch_true[i]
                pred_labels = batch_pred[i]
                
                if len(visualization_samples) < min(5, batch_size * (batch_idx + 1)):
                    visualization_samples.append((points, true_labels, pred_labels))
            
            print(f"处理批次 {batch_idx + 1}/{len(test_loader)}")
    
    if all_true and all_pred:
        all_true = np.concatenate(all_true)
        all_pred = np.concatenate(all_pred)
        
        flat_true = all_true.reshape(-1)
        flat_pred = all_pred.reshape(-1)
        
        test_acc = metrics.accuracy_score(flat_true, flat_pred)
        test_iou = metrics.jaccard_score(flat_true, flat_pred, average='weighted', zero_division=0)
        
        precision = metrics.precision_score(flat_true, flat_pred, average='weighted', zero_division=0)
        recall = metrics.recall_score(flat_true, flat_pred, average='weighted', zero_division=0)
        f1 = metrics.f1_score(flat_true, flat_pred, average='weighted', zero_division=0)
        
        per_class_acc, _ = calculate_per_class_accuracy(flat_true, flat_pred, args.num_classes)
        
        outstr = f'Test :: 准确率: {test_acc:.6f}, IoU: {test_iou:.6f}, 精确率: {precision:.6f}, 召回率: {recall:.6f}, F1: {f1:.6f}'
        print(outstr)
        io.cprint(outstr)
        
        print_per_class_accuracy(per_class_acc, io)
        
        results_dir = f'checkpoints/{args.exp_name}/test_visualization'
        os.makedirs(results_dir, exist_ok=True)
        
        print("生成可视化结果...")
        
        try:
            cm_fig = create_confusion_matrix_visualization(flat_true, flat_pred, args.num_classes)
            cm_fig.savefig(f'{results_dir}/confusion_matrix.png', dpi=300, bbox_inches='tight')
            plt.close(cm_fig)
            print("混淆矩阵已保存")
        except Exception as e:
            print(f"保存混淆矩阵时出错: {e}")
        
        for i, sample_data in enumerate(visualization_samples):
            save_visualization_results(results_dir, sample_data, i)
        
        create_summary_report(results_dir, flat_true, flat_pred, 
                            test_acc, test_iou, precision, recall, f1, 
                            per_class_acc)
        
        print(f"所有可视化结果已保存到: {results_dir}")
        
        print("\n=== 样本预测结果预览 ===")
        for i in range(min(3, len(visualization_samples))):
            points, true_labels, pred_labels = visualization_samples[i]
            accuracy = np.mean(true_labels == pred_labels)
            print(f"样本 {i}: 准确率 = {accuracy:.3f}, 点云形状 = {points.shape}")
        
        return test_acc, test_iou
    else:
        print("没有测试数据！")
        return 0.0, 0.0

def test(args, io):
    """
    原有的测试函数
    """
    if hasattr(args, 'visualize') and args.visualize:
        return test_with_visualization(args, io)
    else:
        test_dataset = MultiCSVBioPointCloud(
            data_dir=args.test_dir,
            num_points=args.num_points,
            use_chunk=args.use_chunk,
            chunk_size=args.chunk_size,
            spatial_chunk=args.spatial_chunk,
            grid_size=args.grid_size,
            augment=False,
            shuffle=False,
            skip_short_files=False,
            use_2d_features=args.use_2d_features,
            knn_2d_k=args.knn_2d_k,
            radius_2d=args.radius_2d
        )
        test_loader = DataLoader(test_dataset, num_workers=6,
                                batch_size=args.test_batch_size, shuffle=False, drop_last=False)

        device = torch.device("cuda" if args.cuda else "cpu")

        model = Pct(args, num_classes=args.num_classes).to(device)
        model = nn.DataParallel(model) 
        
        model.load_state_dict(torch.load(args.model_path))
        model = model.eval()
        test_true = []
        test_pred = []

        for data, label in test_loader:
            data, label = data.to(device), label.to(device).squeeze()
            data = data.permute(0, 2, 1)
            logits = model(data)
            preds = logits.max(dim=2)[1]
            
            test_true.append(label.cpu().numpy())
            test_pred.append(preds.detach().cpu().numpy())

        if len(test_true) > 0 and len(test_pred) > 0:
            test_true = np.concatenate(test_true)
            test_pred = np.concatenate(test_pred)
            
            flat_test_true = test_true.reshape(-1)
            flat_test_pred = test_pred.reshape(-1)
            
            test_acc = metrics.accuracy_score(flat_test_true, flat_test_pred)
            test_iou = metrics.jaccard_score(flat_test_true, flat_test_pred, average='weighted', zero_division=0)
            
            per_class_acc, _ = calculate_per_class_accuracy(flat_test_true, flat_test_pred, args.num_classes)
        else:
            test_acc = 0.0
            test_iou = 0.0
            per_class_acc = {}
            
        outstr = 'Test :: test acc: %.6f, test IoU: %.6f'%(test_acc, test_iou)
        io.cprint(outstr)
        
        if per_class_acc:
            print_per_class_accuracy(per_class_acc, io)
        
        return test_acc, test_iou

def train(args, io):
    print("开始加载训练数据集...")
    train_dataset = MultiCSVBioPointCloud(
        data_dir=args.train_dir,
        num_points=args.num_points,
        use_chunk=args.use_chunk,
        chunk_size=args.chunk_size,
        spatial_chunk=args.spatial_chunk,
        grid_size=args.grid_size,
        augment=args.augment,
        augment_ratio=args.augment_ratio,
        shuffle=True,
        use_2d_features=args.use_2d_features,
        knn_2d_k=args.knn_2d_k,
        radius_2d=args.radius_2d
    )
    print(f"训练数据集加载完成，总样本数: {len(train_dataset)}")
    
    train_loader = DataLoader(train_dataset, 
                            num_workers=0,
                            batch_size=args.batch_size, 
                            shuffle=True, 
                            drop_last=True)
    print("训练数据加载器创建完成")
    
    print("开始加载测试数据集...")
    test_dataset = MultiCSVBioPointCloud(
        data_dir=args.test_dir,
        num_points=args.num_points,
        use_chunk=args.use_chunk,
        chunk_size=args.chunk_size,
        spatial_chunk=args.spatial_chunk,
        grid_size=args.grid_size,
        augment=False,
        shuffle=False,
        skip_short_files=False,
        use_2d_features=args.use_2d_features,
        knn_2d_k=args.knn_2d_k,
        radius_2d=args.radius_2d
    )
    print(f"测试数据集加载完成，总样本数: {len(test_dataset)}")
    
    test_loader = DataLoader(test_dataset, 
                            num_workers=0,
                            batch_size=args.test_batch_size, 
                            shuffle=False, 
                            drop_last=False)
    print("测试数据加载器创建完成")

    device = torch.device("cuda" if args.cuda else "cpu")
    print(f"使用设备: {device}")

    print("开始创建模型...")
    model = Pct(args, num_classes=args.num_classes).to(device)
    print(str(model))
    model = nn.DataParallel(model)
    print("模型创建完成")

    if args.use_sgd:
        print("使用SGD优化器")
        opt = optim.SGD(model.parameters(), lr=args.lr*100, momentum=args.momentum, weight_decay=5e-4)
    else:
        print("使用Adam优化器")
        opt = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

    scheduler = CosineAnnealingLR(opt, args.epochs, eta_min=args.lr)
    
    criterion = nn.CrossEntropyLoss()
    best_test_acc = 0

    print(f"开始训练，总共 {args.epochs} 个 epoch...")
    for epoch in range(args.epochs):
        print(f"\n==== Epoch [{epoch+1}/{args.epochs}] ====")
        train_loss = 0.0
        count = 0.0
        model.train()
        train_pred = []
        train_true = []
        total_iter = len(train_loader)
        for i, (data, label) in enumerate(train_loader):
            # 自适应处理点数不足的情况
            actual_points = data.shape[1]
            if actual_points < args.num_points:
                print(f"\n警告: Batch {i} 点数 {actual_points} < 目标点数 {args.num_points}，进行填充")
                # 对batch中的每个样本进行填充
                batch_size = data.shape[0]
                padded_data = []
                padded_label = []
                for b in range(batch_size):
                    d, l = pad_points(data[b].numpy(), label[b].numpy(), args.num_points)
                    padded_data.append(d)
                    padded_label.append(l)
                data = torch.from_numpy(np.stack(padded_data))
                label = torch.from_numpy(np.stack(padded_label))
            
            if data.shape[1] != args.num_points:
                print(f"!!!! ERROR: Unexpected number of points in data batch {i} !!!!")    
                print(f"Expected {args.num_points} points, but got {data.shape[1]}")
                exit()
            data, label = data.to(device), label.to(device).squeeze()
            data = data.float()
            data = data.permute(0, 2, 1)
            label = label.to(torch.int64)
            logits = model(data)
            loss = criterion(logits.permute(0, 2, 1), label)
            loss.backward()
            pred = logits.max(dim=2)[1]
            train_pred.extend(pred.cpu().numpy().astype(np.int64))
            train_true.extend(label.cpu().numpy().astype(np.int64))
            opt.step()
            opt.zero_grad()
            batch_acc = (pred.cpu() == label.cpu()).float().mean().item()
            bar_len = 30
            filled_len = int(bar_len * (i+1) / total_iter)
            bar = '=' * filled_len + '-' * (bar_len - filled_len)
            print(f"\r[Epoch {epoch+1}/{args.epochs}] [{bar}] {i+1}/{total_iter} | Loss: {loss.item():.6f} | Acc: {batch_acc:.4f}", end='')
        print()
        print()
        scheduler.step()
        
        metric_calc_chunk_size = 1000
        total_correct = 0
        total_points = 0
        
        for i_sample_idx in range(0, len(train_pred), metric_calc_chunk_size):
            current_chunk_pred_list = train_pred[i_sample_idx:i_sample_idx+metric_calc_chunk_size]
            current_chunk_true_list = train_true[i_sample_idx:i_sample_idx+metric_calc_chunk_size]
            if not current_chunk_pred_list:
                continue
            current_chunk_pred_2d_arr = np.array(current_chunk_pred_list)
            current_chunk_true_2d_arr = np.array(current_chunk_true_list)
           
            total_correct += np.sum(current_chunk_pred_2d_arr == current_chunk_true_2d_arr)
            total_points += current_chunk_pred_2d_arr.size

        train_acc = total_correct / total_points if total_points > 0 else 0.0

        if len(train_true) > 0 and len(train_pred) > 0:
            flat_train_true = np.concatenate(train_true)
            flat_train_pred = np.concatenate(train_pred)
            train_iou = metrics.jaccard_score(flat_train_true, flat_train_pred, average='weighted',zero_division=0)
        else:
            train_iou = 0.0
        
        outstr = f"Epoch {epoch+1}/{args.epochs} | Loss: {loss.item():.6f} | Acc: {train_acc:.4f} | IoU: {train_iou:.4f}"
        train_loss += loss.item() * len(train_pred)
        train_loss /= len(train_pred)
        epoch_loss = train_loss / len(train_loader)
        print(outstr)
        io.cprint(outstr)

        test_loss = 0.0
        count = 0.0
        model.eval()
        test_pred_batches = []
        test_true_batches = []
        total_time = 0.0
            
        with torch.no_grad():
            for data, label in test_loader:
                data, label_gpu = data.to(device).float(), label.to(device).to(torch.int64)
                data = data.permute(0, 2, 1)
                batch_size = data.size()[0]
                start_time = time.time()
                logits = model(data)
                end_time = time.time()
                total_time += (end_time - start_time)
                loss = criterion(logits.permute(0, 2, 1), label_gpu) 
                preds = logits.max(dim=2)[1]
                count += batch_size
                test_loss += loss.item() * batch_size
                test_true_batches.append(label.cpu().numpy().astype(np.int64))
                test_pred_batches.append(preds.detach().cpu().numpy().astype(np.int64))

            print ('test total time is', total_time)
            
            if len(test_true_batches) > 0 and len(test_pred_batches) > 0:
                concatenated_test_true = np.concatenate(test_true_batches, axis=0)
                concatenated_test_pred = np.concatenate(test_pred_batches, axis=0)
                
                flat_test_true = concatenated_test_true.reshape(-1)
                flat_test_pred = concatenated_test_pred.reshape(-1)
                
                test_acc = metrics.accuracy_score(flat_test_true, flat_test_pred)
                test_iou = metrics.jaccard_score(flat_test_true, flat_test_pred, average='weighted', zero_division=0)
                
                per_class_acc, _ = calculate_per_class_accuracy(flat_test_true, flat_test_pred, args.num_classes)
            else:
                test_acc = 0.0
                test_iou = 0.0
                per_class_acc = {}
            
            avg_test_loss = test_loss / count if count > 0 else 0.0
            
            outstr = 'Test %d, loss: %.6f, test acc: %.6f, test IoU: %.6f' % (epoch,
                                                                            avg_test_loss,
                                                                            test_acc,
                                                                            test_iou)
            io.cprint(outstr)
            
            if per_class_acc:
                print_per_class_accuracy(per_class_acc, io)
            
            if test_iou >= best_test_acc:
                best_test_acc = test_iou
                torch.save(model.state_dict(), 'checkpoints/%s/models/model.t7' % args.exp_name)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Point Cloud Segmentation')
    parser.add_argument('--exp_name', type=str, default='exp', metavar='N',
                        help='Name of the experiment')
    parser.add_argument('--train_dir', type=str, required=True,
                        help='Path to training directory')
    parser.add_argument('--test_dir', type=str, required=True,
                        help='Path to testing directory')
    parser.add_argument('--num_classes', type=int, default=3,
                        help='Number of segmentation classes')
    parser.add_argument('--batch_size', type=int, default=32, metavar='batch_size',
                        help='Size of batch)')
    parser.add_argument('--test_batch_size', type=int, default=16, metavar='batch_size',
                        help='Size of batch)')
    parser.add_argument('--epochs', type=int, default=250, metavar='N',
                        help='number of episode to train ')
    parser.add_argument('--use_sgd', type=bool, default=True,
                        help='Use SGD')
    parser.add_argument('--lr', type=float, default=0.0001, metavar='LR',
                        help='learning rate (default: 0.001, 0.1 if using sgd)')
    parser.add_argument('--momentum', type=float, default=0.9, metavar='M',
                        help='SGD momentum (default: 0.9)')
    parser.add_argument('--no_cuda', type=bool, default=False,
                        help='enables CUDA training')
    parser.add_argument('--seed', type=int, default=1, metavar='S',
                        help='random seed (default: 1)')
    parser.add_argument('--eval', type=bool, default=False,
                        help='evaluate the model')
    parser.add_argument('--num_points', type=int, default=1024,
                        help='num of points to use')
    parser.add_argument('--input_dims', type=int, default=3,
                        help='model input channels; 3 for xyz, 8 for xyz plus 2D statistics')
    parser.add_argument('--use_2d_features', type=str, default='False',
                        help='append XY-plane local statistics to xyz input')
    parser.add_argument('--knn_2d_k', type=int, default=16,
                        help='k neighbors used for XY-plane 2D statistics')
    parser.add_argument('--radius_2d', type=float, default=0.10,
                        help='fixed XY radius, in normalized coordinates, for radius-count feature')
    parser.add_argument('--dropout', type=float, default=0.2,
                        help='dropout rate')
    parser.add_argument('--model_path', type=str, default='', metavar='N',
                        help='Pretrained model path')
    
    parser.add_argument('--visualize', action='store_true',
                        help='生成测试结果的可视化')
    
    parser.add_argument('--use_chunk', type=str, default='True',
                        help='是否使用分块加载')
    parser.add_argument('--chunk_size', type=int, default=1000000,
                        help='分块大小')
    parser.add_argument('--spatial_chunk', type=str, default='False',
                        help='是否使用空间分块')
    parser.add_argument('--grid_size', type=int, default=10,
                        help='空间网格大小')
    parser.add_argument('--augment', type=str, default='True',
                        help='是否使用数据增强')
    parser.add_argument('--augment_ratio', type=float, default=1.0,
                        help='数据增强倍率')
    
    # 新增：生成预测CSV的选项
    parser.add_argument('--generate_predictions', action='store_true',
                        help='生成预测结果的CSV文件（cat列替换为预测值）')
    
    args = parser.parse_args()
    
    args.use_chunk = args.use_chunk.lower() == 'true'
    args.spatial_chunk = args.spatial_chunk.lower() == 'true'
    args.augment = args.augment.lower() == 'true'
    args.use_2d_features = str(args.use_2d_features).lower() == 'true'
    expected_input_dims = 8 if args.use_2d_features else 3
    if args.input_dims != expected_input_dims:
        print(
            f"Adjust input_dims from {args.input_dims} to {expected_input_dims} "
            f"because use_2d_features={args.use_2d_features}"
        )
        args.input_dims = expected_input_dims

    _init_()

    io = IOStream('checkpoints/' + args.exp_name + '/run.log')
    io.cprint(str(args))

    args.cuda = not args.no_cuda and torch.cuda.is_available()
    torch.manual_seed(args.seed)
    if args.cuda:
        io.cprint(
            'Using GPU : ' + str(torch.cuda.current_device()) + ' from ' + str(torch.cuda.device_count()) + ' devices')
        torch.cuda.manual_seed(args.seed)
    else:
        io.cprint('Using CPU')

    if args.generate_predictions:
        # 生成预测CSV文件模式
        if not args.model_path:
            print("错误: 必须指定 --model_path 参数")
            exit(1)
        save_predictions_to_csv(args, io)
    elif not args.eval:
        # 训练模式
        train(args, io)
    else:
        # 测试模式
        test(args, io)
