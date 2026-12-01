import torch
import torch.nn as nn
import torch.nn.functional as F
from util import sample_and_group ,square_distance, index_points
import numpy as np

# 新增的 FeaturePropagation 模块
class FeaturePropagation(nn.Module):
    def __init__(self, in_channel, mlp):
        super(FeaturePropagation, self).__init__()
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv1d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm1d(out_channel))
            last_channel = out_channel

    def forward(self, xyz1, xyz2, points1, points2):
        """
        Input:
            xyz1: 目标点云的坐标 (更密集), [B, N, 3]
            xyz2: 源点云的坐标 (更稀疏), [B, S, 3]
            points1: 目标点云的特征 (来自跳跃连接), [B, D1, N]
            points2: 源点云的特征 (来自上一层), [B, D2, S]
        Return:
            new_points: 融合后的目标点云特征, [B, D_out, N]
        """
        B, N, C = xyz1.shape
        _, S, _ = xyz2.shape

        if S == 1:
            interpolated_points = points2.repeat(1, 1, N)
        else:
            # 1. 为目标点云中的每个点，在源点云中找到最近的3个点
            dists = square_distance(xyz1, xyz2)
            dists, idx = dists.sort(dim=-1)
            dists, idx = dists[:, :, :3], idx[:, :, :3]  # [B, N, 3]

            # 2. 计算距离的倒数作为权重
            dist_recip = 1.0 / (dists + 1e-8)
            norm = torch.sum(dist_recip, dim=2, keepdim=True)
            weight = dist_recip / norm
            
            # 3. 根据权重对源点云的特征进行插值
            interpolated_points = torch.sum(index_points(points2.permute(0, 2, 1), idx) * weight.view(B, N, 3, 1), dim=2)
            interpolated_points = interpolated_points.permute(0, 2, 1) # [B, D2, N]

        if points1 is not None:
            # 4. 拼接跳跃连接的特征
            new_points = torch.cat([points1, interpolated_points], dim=1)
        else:
            new_points = interpolated_points

        # 5. 通过MLP进行特征融合
        for i, conv in enumerate(self.mlp_convs):
            bn = self.mlp_bns[i]
            new_points = F.relu(bn(conv(new_points)))
            
        return new_points
    

class Local_op(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Local_op, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.bn2 = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        b, n, s, d = x.size()  # torch.Size([32, 512, 32, 6]) 
        x = x.permute(0, 1, 3, 2)   
        x = x.reshape(-1, d, s) 
        batch_size, _, N = x.size()
        x = F.relu(self.bn1(self.conv1(x))) # B, D, N
        x = F.relu(self.bn2(self.conv2(x))) # B, D, N
        x = F.adaptive_max_pool1d(x, 1).view(batch_size, -1)
        x = x.reshape(b, n, -1).permute(0, 2, 1)
        return x

# class Pct(nn.Module):
#     def __init__(self, args, num_classes=3):
#         super(Pct, self).__init__()
#         self.args = args
#         self.conv1 = nn.Conv1d(3, 64, kernel_size=1, bias=False)
#         self.conv2 = nn.Conv1d(64, 64, kernel_size=1, bias=False)
#         self.bn1 = nn.BatchNorm1d(64)
#         self.bn2 = nn.BatchNorm1d(64)
#         self.gather_local_0 = Local_op(in_channels=128, out_channels=128)
#         self.gather_local_1 = Local_op(in_channels=256, out_channels=256)

#         self.pt_last = Point_Transformer_Last(args)

#         self.conv_fuse = nn.Sequential(nn.Conv1d(1280, 1024, kernel_size=1, bias=False),
#                                     nn.BatchNorm1d(1024),
#                                     nn.LeakyReLU(negative_slope=0.2))

#         self.seg_head = nn.Sequential(
#             nn.Conv1d(1024, 512, kernel_size=1, bias=False),
#             nn.BatchNorm1d(512),
#             nn.LeakyReLU(negative_slope=0.2),
#             nn.Dropout(p=args.dropout),
#             nn.Conv1d(512, 256, kernel_size=1, bias=False),
#             nn.BatchNorm1d(256),
#             nn.LeakyReLU(negative_slope=0.2),
#             nn.Dropout(p=args.dropout),
#             nn.Conv1d(256, num_classes, kernel_size=1)
#         )

#     def forward(self, x):
#         xyz = x[:, :3, :]
#         features = x[:, 3:, :] if x.size(1) > 3 else None
        
#         batch_size, _, num_points = x.size()
        
#         x = F.relu(self.bn1(self.conv1(x)))
#         x = F.relu(self.bn2(self.conv2(x))) 
#         x = x.permute(0, 2, 1) # [B, N, 64]
#         xyz = xyz.permute(0, 2, 1) # [B, N, 3]
#         # print(f"Before S&G 1: xyz.shape={xyz.shape}, x.shape={x.shape}")

#         new_xyz, new_feature = sample_and_group(npoint=512, radius=0.15, nsample=32, xyz=xyz, points=x)         
#         feature_0 = self.gather_local_0(new_feature)
#         feature = feature_0.permute(0, 2, 1)
#         # print(f"Before S&G 2: new_xyz.shape={new_xyz.shape}, feature.shape={feature.shape}")

#         new_xyz, new_feature = sample_and_group(npoint=256, radius=0.4, nsample=64, xyz=new_xyz, points=feature) 
#         feature_1 = self.gather_local_1(new_feature)

#         x = self.pt_last(feature_1)
#         x = torch.cat([x, feature_1], dim=1)
#         x = self.conv_fuse(x)
        
#         x = F.interpolate(x, size=num_points, mode='linear', align_corners=False)
        
#         x = self.seg_head(x)  # [B, num_classes, N]
        
#         x = x.permute(0, 2, 1)  # [B, N, num_classes]
        
#         return x
class Pct(nn.Module):
    def __init__(self, args, num_classes=3):
        super(Pct, self).__init__()
        self.args = args
        self.input_dims = int(getattr(args, 'input_dims', 3))
        if self.input_dims < 3:
            raise ValueError(f"input_dims must be >= 3, got {self.input_dims}")
        
        # 初始特征提取
        self.conv1 = nn.Conv1d(self.input_dims, 64, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(64, 64, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(64)

        # --- 编码器 (下采样) ---
        # 维度说明: 'in_channels' 对应 points 的维度, 'out_channels' 是 Local_op 内部的维度
        # points 维度: 64 (l0_points) + 3 (xyz)
        self.sa1 = Local_op(in_channels=64+3, out_channels=128)
        # points 维度: 128 (l1_points) + 3 (xyz)
        self.sa2 = Local_op(in_channels=128+3, out_channels=256)
        # points 维度: 256 (l2_points) + 3 (xyz)
        self.sa3 = Local_op(in_channels=256+3, out_channels=512)

        # --- 瓶颈层 ---
        self.pt_last = Point_Transformer_Last(args, channels=512)
        self.conv_fuse = nn.Sequential(nn.Conv1d(512*4, 1024, kernel_size=1, bias=False),
                                     nn.BatchNorm1d(1024),
                                     nn.LeakyReLU(negative_slope=0.2))

        # --- 解码器 (上采样) ---
        # in_channel = (来自跳跃连接的特征维度) + (来自上一层的插值特征维度)
        self.fp1 = FeaturePropagation(in_channel=1024 + 256, mlp=[512, 512])
        self.fp2 = FeaturePropagation(in_channel=512 + 128, mlp=[256, 256])
        self.fp3 = FeaturePropagation(in_channel=256 + 64, mlp=[128, 128])
        
        # --- 分割头 ---
        self.seg_head = nn.Sequential(
            nn.Conv1d(128, 128, kernel_size=1, bias=False),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Dropout(p=args.dropout),
            nn.Conv1d(128, num_classes, kernel_size=1)
        )

    def forward(self, x):
        # x: [B, input_dims, N]. The first 3 channels are xyz.
        batch_size, _, num_points = x.size()
        if x.size(1) < 3:
            raise ValueError(f"Pct expects at least xyz channels, got shape {tuple(x.shape)}")
        
        # 提取原始坐标
        xyz = x[:, :3, :]  # [B, 3, N]
        l0_xyz = xyz.permute(0, 2, 1)  # [B, N, 3]
        
        # 初始特征提取
        x = F.relu(self.bn1(self.conv1(x))) # [B, 64, N]
        x = F.relu(self.bn2(self.conv2(x))) # [B, 64, N]
        l0_points = x # [B, 64, N]

        # --- 编码器 ---
        # 阶段1: 16384 -> 4096 (或 N -> N/4)
        npoint1 = num_points // 4
        l1_xyz, l1_points_grouped = sample_and_group(npoint=npoint1, radius=0.15, nsample=32, xyz=l0_xyz, points=l0_points.permute(0, 2, 1))
        l1_points = self.sa1(l1_points_grouped) # [B, 128, npoint1]

        # 阶段2: 4096 -> 1024 (或 N/4 -> N/16)
        npoint2 = npoint1 // 4
        l2_xyz, l2_points_grouped = sample_and_group(npoint=npoint2, radius=0.4, nsample=32, xyz=l1_xyz, points=l1_points.permute(0, 2, 1))
        l2_points = self.sa2(l2_points_grouped) # [B, 256, npoint2]

        # 阶段3: 1024 -> 256 (或 N/16 -> N/64)
        npoint3 = npoint2 // 4
        l3_xyz, l3_points_grouped = sample_and_group(npoint=npoint3, radius=0.8, nsample=32, xyz=l2_xyz, points=l2_points.permute(0, 2, 1))
        l3_points = self.sa3(l3_points_grouped) # [B, 512, npoint3]
        
        # --- 瓶颈 ---
        l4_points = self.pt_last(l3_points) # [B, 512*4, npoint3]
        l4_points = self.conv_fuse(l4_points) # [B, 1024, npoint3]

        # --- 解码器 ---
        # 阶段1: 256 -> 1024
        l2_points = self.fp1(l2_xyz, l3_xyz, l2_points, l4_points) # [B, 512, npoint2]

        # 阶段2: 1024 -> 4096
        l1_points = self.fp2(l1_xyz, l2_xyz, l1_points, l2_points) # [B, 256, npoint1]

        # 阶段3: 4096 -> 16384
        l0_points = self.fp3(l0_xyz, l1_xyz, l0_points, l1_points) # [B, 128, N]
        
        # --- 分割头 ---
        x = self.seg_head(l0_points) # [B, num_classes, N]
        x = x.permute(0, 2, 1)  # [B, N, num_classes]
        
        return x
    
class Point_Transformer_Last(nn.Module):
    def __init__(self, args, channels=256):
        super(Point_Transformer_Last, self).__init__()
        self.args = args
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=1, bias=False)

        self.bn1 = nn.BatchNorm1d(channels)
        self.bn2 = nn.BatchNorm1d(channels)

        self.sa1 = SA_Layer(channels)
        self.sa2 = SA_Layer(channels)
        self.sa3 = SA_Layer(channels)
        self.sa4 = SA_Layer(channels)

    def forward(self, x):
        batch_size, _, N = x.size()

        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x1 = self.sa1(x)
        x2 = self.sa2(x1)
        x3 = self.sa3(x2)
        x4 = self.sa4(x3)
        x = torch.cat((x1, x2, x3, x4), dim=1)

        return x

class SA_Layer(nn.Module):
    def __init__(self, channels):
        super(SA_Layer, self).__init__()
        self.q_conv = nn.Conv1d(channels, channels // 4, 1, bias=False)
        self.k_conv = nn.Conv1d(channels, channels // 4, 1, bias=False)
        self.q_conv.weight = self.k_conv.weight
        self.q_conv.bias = self.k_conv.bias

        self.v_conv = nn.Conv1d(channels, channels, 1)
        self.trans_conv = nn.Conv1d(channels, channels, 1)
        self.after_norm = nn.BatchNorm1d(channels)
        self.act = nn.ReLU()
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        x_q = self.q_conv(x).permute(0, 2, 1)
        x_k = self.k_conv(x)
        x_v = self.v_conv(x)
        energy = torch.bmm(x_q, x_k)

        attention = self.softmax(energy)
        attention = attention / (1e-9 + attention.sum(dim=1, keepdim=True))
        x_r = torch.bmm(x_v, attention)
        x_r = self.act(self.after_norm(self.trans_conv(x - x_r)))
        x = x + x_r
        return x
