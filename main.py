from __future__ import print_function
import os
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from data import ModelNet40
from model import Pct
import numpy as np
from torch.utils.data import DataLoader
from util import cal_loss, IOStream
from data import BioPointCloud
from data import MultiCSVBioPointCloud
import pandas as pd
import glob
import time
import shutil

os.environ["PYTORCH_NO_CUDA_MEMORY_CACHING"] = "1"


class DiceLoss(nn.Module):
    """
    多分类 Dice Loss
    支持:
        logits: (B, C, N) 或 (B, N, C)
        target: (B, N)
    """
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, logits, target):
        # 自动兼容 (B, N, C)
        if logits.dim() != 3:
            raise ValueError(f"DiceLoss expects 3D logits, got shape {logits.shape}")

        # 若 logits 为 (B, N, C)，转成 (B, C, N)
        if logits.shape[1] != target.shape[1] and logits.shape[2] == target.shape[1]:
            # already (B, C, N)
            logits_bcn = logits
        elif logits.shape[1] == target.shape[1]:
            # (B, N, C) -> (B, C, N)
            logits_bcn = logits.permute(0, 2, 1).contiguous()
        else:
            raise ValueError(f"Cannot match logits shape {logits.shape} with target shape {target.shape}")

        num_classes = logits_bcn.shape[1]
        probs = F.softmax(logits_bcn, dim=1)
        target_one_hot = F.one_hot(target, num_classes=num_classes).permute(0, 2, 1).float()

        dims = (0, 2)
        intersection = torch.sum(probs * target_one_hot, dims)
        cardinality = torch.sum(probs + target_one_hot, dims)

        dice_per_class = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        dice_loss = 1.0 - dice_per_class.mean()
        return dice_loss

class FocalLoss(nn.Module):
    """
    多分类 Focal Loss
    支持:
        logits: (B, C, N) 或 (B, N, C)
        target: (B, N)
    """
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, target):
        if logits.dim() != 3:
            raise ValueError(f"FocalLoss expects 3D logits, got shape {logits.shape}")

        # 统一转成 (B, N, C)
        if logits.shape[1] == target.shape[1]:
            # logits: (B, N, C)
            logits_bnc = logits
        elif logits.shape[2] == target.shape[1]:
            # logits: (B, C, N) -> (B, N, C)
            logits_bnc = logits.permute(0, 2, 1).contiguous()
        else:
            raise ValueError(f"Cannot match logits shape {logits.shape} with target shape {target.shape}")

        B, N, C = logits_bnc.shape
        logits_flat = logits_bnc.reshape(-1, C)
        target_flat = target.reshape(-1)

        log_probs = F.log_softmax(logits_flat, dim=1)
        probs = torch.exp(log_probs)

        log_pt = log_probs.gather(1, target_flat.unsqueeze(1)).squeeze(1)
        pt = probs.gather(1, target_flat.unsqueeze(1)).squeeze(1)

        focal_weight = (1.0 - pt) ** self.gamma
        loss = -focal_weight * log_pt

        if self.alpha is not None:
            if isinstance(self.alpha, (list, np.ndarray)):
                alpha = torch.tensor(self.alpha, dtype=logits_flat.dtype, device=logits_flat.device)
            elif isinstance(self.alpha, torch.Tensor):
                alpha = self.alpha.to(logits_flat.device, dtype=logits_flat.dtype)
            else:
                raise TypeError("alpha must be list, np.ndarray, or torch.Tensor")

            alpha_t = alpha.gather(0, target_flat)
            loss = alpha_t * loss

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss

class CombinedLoss(nn.Module):
    """
    total_loss = ce_weight * CE + dice_weight * Dice + focal_weight * Focal
    支持 logits:
        (B, C, N) 或 (B, N, C)
    """
    def __init__(self,
                 num_classes,
                 ce_weight=1.0,
                 dice_weight=0.0,
                 focal_weight=0.0,
                 focal_gamma=2.0,
                 class_weights=None,
                 dice_smooth=1.0,
                 label_smoothing=0.02,
                 fp2_weight=0.0,
                 fp2_target_class=2,
                 fp2_gamma=1.5,
                 boundary_ce_weight=0.0,
                 boundary_dice_weight=0.0,
                 boundary_classes=(1, 2)):
        super(CombinedLoss, self).__init__()

        self.num_classes = num_classes
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.fp2_weight = fp2_weight
        self.fp2_target_class = fp2_target_class
        self.fp2_gamma = fp2_gamma
        self.boundary_ce_weight = boundary_ce_weight
        self.boundary_dice_weight = boundary_dice_weight
        self.boundary_classes = tuple(boundary_classes)

        if class_weights is not None:
            class_weights = torch.tensor(class_weights, dtype=torch.float32)
        self.class_weights = class_weights

        self.ce_loss = nn.CrossEntropyLoss(
            weight=self.class_weights,
            label_smoothing=label_smoothing
        )
        self.dice_loss = DiceLoss(smooth=dice_smooth)
        self.focal_loss = FocalLoss(alpha=self.class_weights, gamma=focal_gamma)

    def _to_bcn_for_ce(self, logits, target):
        """
        把 logits 统一转成 (B, C, N)，供 CrossEntropyLoss 使用
        target 保持 (B, N)
        """
        if logits.dim() != 3:
            raise ValueError(f"Expected 3D logits, got {logits.shape}")

        if target.dim() != 2:
            raise ValueError(f"Expected 2D target, got {target.shape}")

        # logits already (B, C, N)
        if logits.shape[2] == target.shape[1]:
            return logits

        # logits is (B, N, C)
        if logits.shape[1] == target.shape[1]:
            return logits.permute(0, 2, 1).contiguous()

        raise ValueError(f"Cannot align logits shape {logits.shape} with target shape {target.shape}")

    def _boundary_losses(self, logits_for_ce, target, boundary_mask):
        if boundary_mask is None:
            zero = logits_for_ce.sum() * 0.0
            return zero, zero

        mask = boundary_mask.bool()
        class_mask = torch.zeros_like(mask, dtype=torch.bool)
        for cls in self.boundary_classes:
            class_mask |= (target == int(cls))
        mask &= class_mask

        if mask.sum() == 0:
            zero = logits_for_ce.sum() * 0.0
            return zero, zero

        logits_bnc = logits_for_ce.permute(0, 2, 1).contiguous()
        boundary_logits = logits_bnc[mask]
        boundary_target = target[mask]
        weight = self.class_weights
        if weight is not None:
            weight = weight.to(logits_for_ce.device)

        boundary_ce = F.cross_entropy(boundary_logits, boundary_target, weight=weight)

        probs = F.softmax(boundary_logits, dim=-1)
        dice_terms = []
        smooth = 1.0
        for cls in self.boundary_classes:
            pred = probs[:, int(cls)]
            tgt = (boundary_target == int(cls)).float()
            inter = (pred * tgt).sum()
            denom = pred.sum() + tgt.sum()
            dice_terms.append(1.0 - (2.0 * inter + smooth) / (denom + smooth))
        boundary_dice = torch.stack(dice_terms).mean() if dice_terms else boundary_ce * 0.0
        return boundary_ce, boundary_dice

    def forward(self, logits, target, boundary_mask=None):
        total_loss = 0.0
        loss_dict = {}

        logits_for_ce = self._to_bcn_for_ce(logits, target)
        if boundary_mask is not None:
            boundary_mask = boundary_mask.to(target.device)

        if self.ce_weight > 0:
            ce = self.ce_loss(logits_for_ce, target)
            total_loss = total_loss + self.ce_weight * ce
            loss_dict['ce'] = ce.item()

        if self.dice_weight > 0:
            dice = self.dice_loss(logits, target)
            total_loss = total_loss + self.dice_weight * dice
            loss_dict['dice'] = dice.item()

        if self.focal_weight > 0:
            focal = self.focal_loss(logits, target)
            total_loss = total_loss + self.focal_weight * focal
            loss_dict['focal'] = focal.item()

        if self.fp2_weight > 0:
            probs = F.softmax(logits_for_ce, dim=1)
            non_target_mask = (target != self.fp2_target_class).float()
            pred_target_prob = probs[:, self.fp2_target_class, :]
            fp_pressure = (pred_target_prob ** self.fp2_gamma) * non_target_mask
            fp2 = fp_pressure.sum() / non_target_mask.sum().clamp_min(1.0)
            total_loss = total_loss + self.fp2_weight * fp2
            loss_dict['fp2'] = fp2.item()

        if self.boundary_ce_weight > 0 or self.boundary_dice_weight > 0:
            boundary_ce, boundary_dice = self._boundary_losses(logits_for_ce, target, boundary_mask)
            if self.boundary_ce_weight > 0:
                total_loss = total_loss + self.boundary_ce_weight * boundary_ce
                loss_dict['boundary_ce'] = boundary_ce.item()
            if self.boundary_dice_weight > 0:
                total_loss = total_loss + self.boundary_dice_weight * boundary_dice
                loss_dict['boundary_dice'] = boundary_dice.item()

        if isinstance(total_loss, float):
            total_loss = torch.tensor(total_loss, dtype=logits.dtype, device=logits.device)

        loss_dict['total'] = total_loss.item()
        return total_loss, loss_dict


def _init_():
    """
    初始化训练环境，创建必要的目录结构和文件备份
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


def calculate_class_accuracy(true_labels, pred_labels, num_classes):
    """
    计算每个类别的准确率

    Args:
        true_labels: 真实标签数组 (1D)
        pred_labels: 预测标签数组 (1D)
        num_classes: 类别数量

    Returns:
        class_acc: 每个类别的准确率字典
        class_report: 分类报告字符串
    """
    class_acc = {}

    for class_id in range(num_classes):
        class_mask = (true_labels == class_id)
        if np.sum(class_mask) > 0:
            class_correct = np.sum((pred_labels == class_id) & class_mask)
            class_total = np.sum(class_mask)
            class_acc[class_id] = class_correct / class_total
        else:
            class_acc[class_id] = 0.0

    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    update_confusion_matrix(confusion, true_labels, pred_labels, num_classes)
    _, _, _, class_report = metrics_from_confusion(confusion)

    return class_acc, class_report


def print_class_accuracy(class_acc, phase="Train"):
    """
    打印每个类别的准确率
    """
    print(f"\n{phase} Class-wise Accuracy:")
    print("-" * 40)
    for class_id, acc in class_acc.items():
        print(f"Class {class_id}: {acc:.4f} ({acc * 100:.2f}%)")

    mean_class_acc = np.mean(list(class_acc.values()))
    print(f"Mean Class Accuracy: {mean_class_acc:.4f} ({mean_class_acc * 100:.2f}%)")
    print("-" * 40)


def update_confusion_matrix(confusion, true_labels, pred_labels, num_classes):
    true_labels = true_labels.reshape(-1)
    pred_labels = pred_labels.reshape(-1)
    valid_mask = (true_labels >= 0) & (true_labels < num_classes)
    encoded = num_classes * true_labels[valid_mask].astype(np.int64) + pred_labels[valid_mask].astype(np.int64)
    counts = np.bincount(encoded, minlength=num_classes * num_classes)
    confusion += counts.reshape(num_classes, num_classes)


def metrics_from_confusion(confusion):
    tp = np.diag(confusion).astype(np.float64)
    support = confusion.sum(axis=1).astype(np.float64)
    pred_count = confusion.sum(axis=0).astype(np.float64)
    total = support.sum()

    acc = tp.sum() / total if total > 0 else 0.0
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    precision = np.divide(tp, pred_count, out=np.zeros_like(tp), where=pred_count > 0)
    denom = support + pred_count - tp
    iou = np.divide(tp, denom, out=np.zeros_like(tp), where=denom > 0)
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros_like(tp),
        where=(precision + recall) > 0
    )
    weighted_iou = (iou * support).sum() / total if total > 0 else 0.0
    macro_precision = precision.mean() if len(precision) > 0 else 0.0
    macro_recall = recall.mean() if len(recall) > 0 else 0.0
    macro_f1 = f1.mean() if len(f1) > 0 else 0.0
    weighted_precision = (precision * support).sum() / total if total > 0 else 0.0
    weighted_recall = (recall * support).sum() / total if total > 0 else 0.0
    weighted_f1 = (f1 * support).sum() / total if total > 0 else 0.0

    class_acc = {class_id: float(recall[class_id]) for class_id in range(confusion.shape[0])}

    lines = ["              precision    recall  f1-score   support", ""]
    for class_id in range(confusion.shape[0]):
        lines.append(
            f"     Class_{class_id}     {precision[class_id]:.4f}    {recall[class_id]:.4f}"
            f"    {f1[class_id]:.4f}   {int(support[class_id])}"
        )
    lines.extend([
        "",
        f"    accuracy                         {acc:.4f}   {int(total)}",
        f"   macro avg     {macro_precision:.4f}    {macro_recall:.4f}    {macro_f1:.4f}   {int(total)}",
        f"weighted avg     {weighted_precision:.4f}    {weighted_recall:.4f}    {weighted_f1:.4f}   {int(total)}",
        f"weighted IoU     {weighted_iou:.4f}",
    ])
    return acc, weighted_iou, class_acc, "\n".join(lines)


def build_criterion(args, device):
    dice_weight = args.dice_weight if args.use_dice else 0.0
    focal_weight = args.focal_weight if args.use_focal else 0.0

    criterion = CombinedLoss(
        num_classes=args.num_classes,
        ce_weight=args.ce_weight,
        dice_weight=dice_weight,
        focal_weight=focal_weight,
        focal_gamma=args.focal_gamma,
        class_weights=args.class_weights,
        dice_smooth=args.dice_smooth,
        label_smoothing=args.label_smoothing,
        fp2_weight=args.fp2_weight,
        fp2_target_class=args.fp2_target_class,
        fp2_gamma=args.fp2_gamma,
        boundary_ce_weight=args.boundary_ce_weight,
        boundary_dice_weight=args.boundary_dice_weight
    ).to(device)

    return criterion


def load_finetune_state_compatible(model, model_path, device):
    state = torch.load(model_path, map_location=device)
    target_state = model.state_dict()
    adapted_state = {}

    for key, value in state.items():
        target_value = target_state.get(key)
        if target_value is None:
            continue
        if value.shape == target_value.shape:
            adapted_state[key] = value
            continue
        if (
            key.endswith('conv1.weight')
            and value.ndim == 3
            and target_value.ndim == 3
            and value.shape[0] == target_value.shape[0]
            and value.shape[2] == target_value.shape[2]
            and value.shape[1] <= target_value.shape[1]
        ):
            expanded = target_value.clone()
            expanded.zero_()
            expanded[:, :value.shape[1], :] = value
            adapted_state[key] = expanded
            print(f"Expanded {key} from {tuple(value.shape)} to {tuple(target_value.shape)}")

    missing, unexpected = model.load_state_dict(adapted_state, strict=False)
    print(
        f"Loaded finetune state with compatible shapes: "
        f"{len(adapted_state)}/{len(target_state)} tensors; "
        f"missing={len(missing)}, unexpected={len(unexpected)}"
    )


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
        seed=args.seed,
        sampling_strategy=args.sampling_strategy,
        minority_ratio=args.minority_ratio,
        boundary_ratio=args.boundary_ratio,
        boundary_grid_size=args.boundary_grid_size,
        hard_csv_report=args.hard_csv_report,
        hard_top_k=args.hard_top_k,
        hard_repeat=args.hard_repeat,
        target_patterns=args.target_patterns,
        target_repeat=args.target_repeat,
        high_point_repeat=args.high_point_repeat,
        high_point_threshold=args.high_point_threshold,
        adaptive_boundary=args.adaptive_boundary,
        adaptive_boundary_boost=args.adaptive_boundary_boost,
        adaptive_boundary_threshold=args.adaptive_boundary_threshold,
        max_boundary_ratio=args.max_boundary_ratio,
        return_boundary_mask=args.return_boundary_mask,
        patch_sampling=args.patch_sampling,
        patch_high_point_only=args.patch_high_point_only,
        patch_high_point_threshold=args.patch_high_point_threshold,
        patch_local_ratio=args.patch_local_ratio,
        patch_boundary_prob=args.patch_boundary_prob,
        patch_class2_prob=args.patch_class2_prob,
        patch_pool_size=args.patch_pool_size,
        use_2d_features=args.use_2d_features,
        knn_2d_k=args.knn_2d_k,
        radius_2d=args.radius_2d
    )
    print(f"训练数据集加载完成，总样本数: {len(train_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        num_workers=args.train_num_workers,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True
    )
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
        seed=args.seed,
        sampling_strategy=args.sampling_strategy,
        minority_ratio=args.minority_ratio,
        boundary_ratio=args.boundary_ratio,
        boundary_grid_size=args.boundary_grid_size,
        adaptive_boundary=args.adaptive_boundary,
        adaptive_boundary_boost=args.adaptive_boundary_boost,
        adaptive_boundary_threshold=args.adaptive_boundary_threshold,
        max_boundary_ratio=args.max_boundary_ratio,
        return_boundary_mask=args.return_boundary_mask,
        patch_sampling=False,
        use_2d_features=args.use_2d_features,
        knn_2d_k=args.knn_2d_k,
        radius_2d=args.radius_2d
    )
    print(f"测试数据集加载完成，总样本数: {len(test_dataset)}")

    test_loader = DataLoader(
        test_dataset,
        num_workers=args.test_num_workers,
        batch_size=args.test_batch_size,
        shuffle=False,
        drop_last=False
    )
    print("测试数据加载器创建完成")

    device = torch.device("cuda" if args.cuda else "cpu")
    print(f"使用设备: {device}")

    print("开始创建模型...")
    model = Pct(args, num_classes=args.num_classes).to(device)
    print(str(model))
    model = nn.DataParallel(model)
    print("模型创建完成")
    if args.finetune and args.model_path:
        print(f"加载预训练模型继续训练: {args.model_path}")
        load_finetune_state_compatible(model, args.model_path, device)
        print("预训练模型加载完成")

    optimizer_name = args.optimizer.lower()
    if args.use_sgd:
        optimizer_name = 'sgd'

    if optimizer_name == 'sgd':
        print(f"使用SGD优化器: lr={args.lr * 100:g}, momentum={args.momentum:g}, weight_decay={args.weight_decay:g}")
        opt = optim.SGD(
            model.parameters(),
            lr=args.lr * 100,
            momentum=args.momentum,
            weight_decay=args.weight_decay
        )
    elif optimizer_name == 'adam':
        print(f"使用Adam优化器: lr={args.lr:g}, weight_decay={args.weight_decay:g}")
        opt = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    elif optimizer_name == 'adamw':
        print(f"使用AdamW优化器: lr={args.lr:g}, weight_decay={args.weight_decay:g}")
        opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {args.optimizer}")

    scheduler_eta_min = min(args.eta_min, args.lr)
    print(f"使用CosineAnnealingLR: epochs={args.epochs}, eta_min={scheduler_eta_min:g}")
    scheduler = CosineAnnealingLR(opt, args.epochs, eta_min=scheduler_eta_min)
    criterion = build_criterion(args, device)

    best_test_iou = 0.0
    best_epoch = -1
    best_class2_acc = -1.0
    best_class2_epoch = -1
    no_improve_evals = 0
    eval_interval = max(1, args.eval_interval)

    print(f"开始训练，总共 {args.epochs} 个 epoch...")
    print(
        f"验证间隔: 每 {eval_interval} 个 epoch 验证一次; "
        f"early_stop_patience={args.early_stop_patience}; min_delta={args.min_delta:g}"
    )
    for epoch in range(args.epochs):
        print(f"\n==== Epoch [{epoch + 1}/{args.epochs}] ====")

        model.train()
        train_confusion = np.zeros((args.num_classes, args.num_classes), dtype=np.int64)
        train_loss_sum = 0.0
        train_sample_count = 0

        total_iter = len(train_loader)

        for i, batch in enumerate(train_loader):
            if len(batch) == 3:
                data, label, boundary_mask = batch
            else:
                data, label = batch
                boundary_mask = None
            if data.shape[1] != args.num_points:
                print(f"!!!! ERROR: Unexpected number of points in data batch {i} !!!!")
                print(f"Expected {args.num_points} points, but got {data.shape[1]}")
                exit()

            data = data.to(device).float()
            label = label.to(device).squeeze().to(torch.int64)
            if boundary_mask is not None:
                boundary_mask = boundary_mask.to(device).float()

            # data: (B, N, C_in) -> (B, C_in, N)
            data = data.permute(0, 2, 1)

            opt.zero_grad()
            logits = model(data)  # 期望输出: (B, num_classes, N)

            loss, loss_dict = criterion(logits, label, boundary_mask)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()

            pred = logits.max(dim=2)[1]  # (B, N)

            update_confusion_matrix(
                train_confusion,
                label.detach().cpu().numpy().astype(np.int64),
                pred.detach().cpu().numpy().astype(np.int64),
                args.num_classes
            )

            batch_size_curr = data.size(0)
            train_loss_sum += loss.item() * batch_size_curr
            train_sample_count += batch_size_curr

            batch_acc = (pred.cpu() == label.cpu()).float().mean().item()

            bar_len = 30
            filled_len = int(bar_len * (i + 1) / total_iter)
            bar = '=' * filled_len + '-' * (bar_len - filled_len)

            print(
                f"\r[Epoch {epoch + 1}/{args.epochs}] [{bar}] {i + 1}/{total_iter} "
                f"| Total: {loss_dict['total']:.6f} "
                f"| CE: {loss_dict.get('ce', 0.0):.6f} "
                f"| Dice: {loss_dict.get('dice', 0.0):.6f} "
                f"| BCE12: {loss_dict.get('boundary_ce', 0.0):.6f} "
                f"| BDice12: {loss_dict.get('boundary_dice', 0.0):.6f} "
                f"| Focal: {loss_dict.get('focal', 0.0):.6f} "
                f"| FP2: {loss_dict.get('fp2', 0.0):.6f} "
                f"| Acc: {batch_acc:.4f}",
                end=''
            )

        print()
        print()

        scheduler.step()

        if train_confusion.sum() > 0:
            train_acc, train_iou, train_class_acc, train_class_report = metrics_from_confusion(train_confusion)
        else:
            train_acc = 0.0
            train_iou = 0.0
            train_class_acc = {i: 0.0 for i in range(args.num_classes)}
            train_class_report = "No data available for classification report"

        epoch_loss = train_loss_sum / train_sample_count if train_sample_count > 0 else 0.0

        outstr = f"Epoch {epoch + 1}/{args.epochs} | Loss: {epoch_loss:.6f} | Acc: {train_acc:.4f} | IoU: {train_iou:.4f}"
        print(outstr)
        io.cprint(outstr)

        print_class_accuracy(train_class_acc, "Train")
        io.cprint(f"Train Class-wise Accuracy: {train_class_acc}")
        io.cprint(f"Train Classification Report:\n{train_class_report}")

        should_eval = (epoch == 0) or ((epoch + 1) % eval_interval == 0) or (epoch == args.epochs - 1)
        if not should_eval:
            remaining = eval_interval - ((epoch + 1) % eval_interval)
            msg = f"Skip validation at epoch {epoch + 1}; next eval in {remaining} epoch(s)"
            print(msg)
            io.cprint(msg)
            continue

        ####################
        # Test
        ####################
        test_loss = 0.0
        count = 0
        model.eval()
        test_confusion = np.zeros((args.num_classes, args.num_classes), dtype=np.int64)
        total_time = 0.0

        with torch.no_grad():
            for batch in test_loader:
                if len(batch) == 3:
                    data, label, boundary_mask = batch
                else:
                    data, label = batch
                    boundary_mask = None
                data = data.to(device).float()
                label_gpu = label.to(device).squeeze().to(torch.int64)
                if boundary_mask is not None:
                    boundary_mask = boundary_mask.to(device).float()

                data = data.permute(0, 2, 1)
                batch_size = data.size(0)

                start_time = time.time()
                logits = model(data)
                end_time = time.time()
                total_time += (end_time - start_time)

                loss, loss_dict = criterion(logits, label_gpu, boundary_mask)
                preds = logits.max(dim=2)[1]

                count += batch_size
                test_loss += loss.item() * batch_size

                update_confusion_matrix(
                    test_confusion,
                    label_gpu.cpu().numpy().astype(np.int64),
                    preds.detach().cpu().numpy().astype(np.int64),
                    args.num_classes
                )

            print('test total time is', total_time)

            if test_confusion.sum() > 0:
                test_acc, test_iou, test_class_acc, test_class_report = metrics_from_confusion(test_confusion)
            else:
                test_acc = 0.0
                test_iou = 0.0
                test_class_acc = {i: 0.0 for i in range(args.num_classes)}
                test_class_report = "No data available for classification report"

            avg_test_loss = test_loss / count if count > 0 else 0.0

            outstr = 'Test %d, loss: %.6f, test acc: %.6f, test IoU: %.6f' % (
                epoch, avg_test_loss, test_acc, test_iou
            )
            print(outstr)
            io.cprint(outstr)

            print_class_accuracy(test_class_acc, "Test")
            io.cprint(f"Test Class-wise Accuracy: {test_class_acc}")
            io.cprint(f"Test Classification Report:\n{test_class_report}")

            previous_best = best_test_iou
            if test_iou > best_test_iou:
                best_test_iou = test_iou
                best_epoch = epoch + 1
                torch.save(model.state_dict(), 'checkpoints/%s/models/model.t7' % args.exp_name)
                print(f"New best model saved with IoU: {best_test_iou:.4f} at epoch {best_epoch}")
                io.cprint(f"New best model saved with IoU: {best_test_iou:.4f} at epoch {best_epoch}")

            class2_acc = float(test_class_acc.get(2, 0.0))
            if class2_acc > best_class2_acc:
                best_class2_acc = class2_acc
                best_class2_epoch = epoch + 1
                torch.save(model.state_dict(), 'checkpoints/%s/models/model_best_class2.t7' % args.exp_name)
                class2_msg = (
                    f"New best Class2 model saved with Class2 Acc: "
                    f"{best_class2_acc:.6f} at epoch {best_class2_epoch}"
                )
                print(class2_msg)
                io.cprint(class2_msg)

            if test_iou > previous_best + args.min_delta:
                no_improve_evals = 0
            else:
                no_improve_evals += 1

            status = (
                f"EarlyStop monitor: best_iou={best_test_iou:.6f} at epoch {best_epoch}, "
                f"no_improve_evals={no_improve_evals}/{args.early_stop_patience}"
            )
            print(status)
            io.cprint(status)

            if args.early_stop_patience > 0 and no_improve_evals >= args.early_stop_patience:
                stop_msg = f"Early stopping at epoch {epoch + 1}; best_iou={best_test_iou:.6f} at epoch {best_epoch}"
                print(stop_msg)
                io.cprint(stop_msg)
                break


def test(args, io):
    test_dataset = MultiCSVBioPointCloud(
        data_dir=args.test_dir,
        num_points=args.num_points,
        use_chunk=args.use_chunk,
        chunk_size=args.chunk_size,
        spatial_chunk=args.spatial_chunk,
        grid_size=args.grid_size,
        augment=False,
        shuffle=False,
        use_2d_features=args.use_2d_features,
        knn_2d_k=args.knn_2d_k,
        radius_2d=args.radius_2d
    )
    test_loader = DataLoader(
        test_dataset,
        num_workers=args.test_num_workers,
        batch_size=args.test_batch_size,
        shuffle=False,
        drop_last=False
    )

    device = torch.device("cuda" if args.cuda else "cpu")

    model = Pct(args, num_classes=args.num_classes).to(device)
    model = nn.DataParallel(model)

    model.load_state_dict(torch.load(args.model_path))
    model = model.eval()

    criterion = build_criterion(args, device)

    test_confusion = np.zeros((args.num_classes, args.num_classes), dtype=np.int64)
    test_loss = 0.0
    count = 0

    with torch.no_grad():
        for batch in test_loader:
            if len(batch) == 3:
                data, label, boundary_mask = batch
            else:
                data, label = batch
                boundary_mask = None
            data = data.to(device).float()
            label = label.to(device).squeeze().to(torch.int64)
            if boundary_mask is not None:
                boundary_mask = boundary_mask.to(device).float()

            data = data.permute(0, 2, 1)
            logits = model(data)                  # (B, C, N)
            loss, loss_dict = criterion(logits, label, boundary_mask)
            preds = logits.max(dim=2)[1]         # (B, N)

            batch_size_curr = data.size(0)
            test_loss += loss.item() * batch_size_curr
            count += batch_size_curr

            update_confusion_matrix(
                test_confusion,
                label.cpu().numpy().astype(np.int64),
                preds.detach().cpu().numpy().astype(np.int64),
                args.num_classes
            )

    if test_confusion.sum() > 0:
        test_acc, test_iou, test_class_acc, test_class_report = metrics_from_confusion(test_confusion)
    else:
        test_acc = 0.0
        test_iou = 0.0
        test_class_acc = {i: 0.0 for i in range(args.num_classes)}
        test_class_report = "No data available for classification report"

    avg_test_loss = test_loss / count if count > 0 else 0.0

    outstr = 'Test :: loss: %.6f, test acc: %.6f, test IoU: %.6f' % (
        avg_test_loss, test_acc, test_iou
    )
    print(outstr)
    io.cprint(outstr)

    print_class_accuracy(test_class_acc, "Final Test")
    io.cprint(f"Final Test Class-wise Accuracy: {test_class_acc}")
    io.cprint(f"Final Test Classification Report:\n{test_class_report}")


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
    parser.add_argument('--batch_size', type=int, default=8, metavar='batch_size',
                        help='Size of batch')
    parser.add_argument('--test_batch_size', type=int, default=16, metavar='batch_size',
                        help='Size of test batch')
    parser.add_argument('--epochs', type=int, default=120, metavar='N',
                        help='number of episode to train')
    parser.add_argument('--eval_interval', type=int, default=5,
                        help='run full validation every N epochs')
    parser.add_argument('--early_stop_patience', type=int, default=8,
                        help='stop after this many validation runs without meaningful IoU improvement; <=0 disables')
    parser.add_argument('--min_delta', type=float, default=0.002,
                        help='minimum IoU improvement that resets early stopping patience')
    parser.add_argument('--optimizer', type=str, default='adamw', choices=['sgd', 'adam', 'adamw'],
                        help='optimizer to use (default: adamw)')
    parser.add_argument('--use_sgd', type=str, default='False',
                        help='legacy switch; True forces SGD regardless of --optimizer')
    parser.add_argument('--lr', type=float, default=0.0003, metavar='LR',
                        help='base learning rate for Adam/AdamW; SGD uses lr*100')
    parser.add_argument('--weight_decay', type=float, default=0.015,
                        help='optimizer weight decay')
    parser.add_argument('--eta_min', type=float, default=1e-6,
                        help='minimum learning rate for cosine scheduler')
    parser.add_argument('--grad_clip', type=float, default=1.0,
                        help='max gradient norm; <=0 disables clipping')
    parser.add_argument('--momentum', type=float, default=0.9, metavar='M',
                        help='SGD momentum (default: 0.9)')
    parser.add_argument('--no_cuda', type=str, default='False',
                        help='disables CUDA training when True')
    parser.add_argument('--seed', type=int, default=42, metavar='S',
                        help='random seed (default: 42)')
    parser.add_argument('--eval', type=str, default='False',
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
    parser.add_argument('--dropout', type=float, default=0.35,
                        help='dropout rate')
    parser.add_argument('--train_num_workers', type=int, default=0,
                        help='DataLoader workers for training')
    parser.add_argument('--test_num_workers', type=int, default=0,
                        help='DataLoader workers for testing')

    parser.add_argument('--model_path', type=str, default='', metavar='N',
                        help='Pretrained model path')
    parser.add_argument('--finetune', type=str, default='False',
                        help='load --model_path before training when True')

    # 数据增强相关参数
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
    parser.add_argument('--augment_ratio', type=float, default=1.15,
                        help='数据增强倍率')

    # Loss 相关参数
    parser.add_argument('--sampling_strategy', type=str, default='random',
                        choices=['random', 'balanced_boundary'],
                        help='training sampling strategy')
    parser.add_argument('--minority_ratio', type=float, default=0.18,
                        help='target class-2 sampling ratio for balanced_boundary')
    parser.add_argument('--boundary_ratio', type=float, default=0.25,
                        help='target class-1/2 boundary sampling ratio for balanced_boundary')
    parser.add_argument('--boundary_grid_size', type=int, default=48,
                        help='grid size for approximate class-1/2 boundary detection')
    parser.add_argument('--hard_csv_report', type=str, default='',
                        help='worst_csv/csv_error_report path; matched train CSVs are repeated')
    parser.add_argument('--hard_top_k', type=int, default=100,
                        help='number of low-score CSV names to use from hard_csv_report')
    parser.add_argument('--hard_repeat', type=int, default=1,
                        help='repeat matched hard CSV datasets this many times')
    parser.add_argument('--target_patterns', type=str, default='',
                        help='comma-separated filename substrings to repeat for targeted hard cases')
    parser.add_argument('--target_repeat', type=int, default=1,
                        help='repeat matched target pattern CSV datasets this many times')
    parser.add_argument('--high_point_repeat', type=int, default=1,
                        help='repeat high raw-point CSV datasets this many times')
    parser.add_argument('--high_point_threshold', type=int, default=45000,
                        help='raw point threshold for high_point_repeat')
    parser.add_argument('--adaptive_boundary', type=str, default='False',
                        help='increase boundary sampling only on high class-1/2 mixed CSVs')
    parser.add_argument('--adaptive_boundary_boost', type=float, default=0.10,
                        help='extra boundary ratio for high class-1/2 mixed CSVs')
    parser.add_argument('--adaptive_boundary_threshold', type=float, default=0.20,
                        help='class-1/2 mixed or neighbor cell ratio threshold')
    parser.add_argument('--max_boundary_ratio', type=float, default=0.35,
                        help='cap for adaptive boundary sampling ratio')
    parser.add_argument('--return_boundary_mask', type=str, default='False',
                        help='return class-1/2 boundary mask for boundary-aware losses')
    parser.add_argument('--patch_sampling', type=str, default='False',
                        help='use local patch sampling centered on class-1/2 boundary or class-2 points')
    parser.add_argument('--patch_high_point_only', type=str, default='True',
                        help='only use patch sampling for CSVs above patch_high_point_threshold')
    parser.add_argument('--patch_high_point_threshold', type=int, default=45000,
                        help='raw point threshold for high-point patch sampling')
    parser.add_argument('--patch_local_ratio', type=float, default=0.65,
                        help='fraction of sampled points drawn from the local patch pool')
    parser.add_argument('--patch_boundary_prob', type=float, default=0.55,
                        help='probability of centering local patch on class-1/2 boundary points')
    parser.add_argument('--patch_class2_prob', type=float, default=0.25,
                        help='probability of centering local patch on class-2 points')
    parser.add_argument('--patch_pool_size', type=int, default=45000,
                        help='number of nearest points considered as local patch pool')

    parser.add_argument('--use_dice', type=str, default='True',
                        help='是否启用Dice Loss')
    parser.add_argument('--use_focal', type=str, default='False',
                        help='是否启用Focal Loss')
    parser.add_argument('--ce_weight', type=float, default=1.0,
                        help='CrossEntropyLoss权重')
    parser.add_argument('--dice_weight', type=float, default=0.4,
                        help='Dice Loss权重')
    parser.add_argument('--focal_weight', type=float, default=1.0,
                        help='Focal Loss权重')
    parser.add_argument('--focal_gamma', type=float, default=2.0,
                        help='Focal Loss gamma')
    parser.add_argument('--dice_smooth', type=float, default=1.0,
                        help='Dice Loss 平滑项')
    parser.add_argument('--class_weights', type=str, default='',
                        help='类别权重，逗号分隔，例如: 1.0,2.0,3.0')
    parser.add_argument('--label_smoothing', type=float, default=0.02,
                        help='CrossEntropyLoss label smoothing')
    parser.add_argument('--fp2_weight', type=float, default=0.0,
                        help='penalty weight for false positives into fp2_target_class')
    parser.add_argument('--fp2_target_class', type=int, default=2,
                        help='class index whose false positives should be penalized')
    parser.add_argument('--fp2_gamma', type=float, default=1.5,
                        help='gamma for high-confidence false positive penalty')
    parser.add_argument('--boundary_ce_weight', type=float, default=0.0,
                        help='extra CE loss weight on class-1/2 boundary-mask points')
    parser.add_argument('--boundary_dice_weight', type=float, default=0.0,
                        help='extra Dice loss weight on class-1/2 boundary-mask points')

    args = parser.parse_args()

    def str2bool(value):
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in ('true', '1', 'yes', 'y')

    # 转换布尔参数
    args.use_sgd = str2bool(args.use_sgd)
    args.no_cuda = str2bool(args.no_cuda)
    args.eval = str2bool(args.eval)
    args.finetune = str2bool(args.finetune)
    args.use_chunk = str2bool(args.use_chunk)
    args.spatial_chunk = str2bool(args.spatial_chunk)
    args.augment = str2bool(args.augment)
    args.use_2d_features = str2bool(args.use_2d_features)
    args.use_dice = str2bool(args.use_dice)
    args.use_focal = str2bool(args.use_focal)
    args.adaptive_boundary = str2bool(args.adaptive_boundary)
    args.return_boundary_mask = str2bool(args.return_boundary_mask)
    args.patch_sampling = str2bool(args.patch_sampling)
    args.patch_high_point_only = str2bool(args.patch_high_point_only)

    expected_input_dims = 8 if args.use_2d_features else 3
    if args.input_dims != expected_input_dims:
        print(
            f"Adjust input_dims from {args.input_dims} to {expected_input_dims} "
            f"because use_2d_features={args.use_2d_features}"
        )
        args.input_dims = expected_input_dims

    # 解析 class_weights
    if args.class_weights.strip() != '':
        args.class_weights = [float(x) for x in args.class_weights.split(',')]
        if len(args.class_weights) != args.num_classes:
            raise ValueError(f"class_weights长度必须等于num_classes={args.num_classes}")
    else:
        args.class_weights = None

    _init_()

    io = IOStream('checkpoints/' + args.exp_name + '/run.log')
    io.cprint(str(args))

    args.cuda = not args.no_cuda and torch.cuda.is_available()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.cuda:
        io.cprint(
            'Using GPU : ' + str(torch.cuda.current_device()) + ' from ' + str(torch.cuda.device_count()) + ' devices'
        )
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    else:
        io.cprint('Using CPU')

    if not args.eval:
        train(args, io)
    else:
        test(args, io)
