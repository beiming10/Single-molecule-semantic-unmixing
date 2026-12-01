import torch
import torch.nn.functional as F
from pointnet2_ops import pointnet2_utils

def cal_loss(pred, gold, smoothing=True):
    ''' Calculate cross entropy loss, apply label smoothing if needed. '''
    
    # 确保输入格式正确
    # pred: [B, N, num_classes] -> [B*N, num_classes]
    # gold: [B, N] -> [B*N]
    pred = pred.reshape(-1, pred.size(-1))
    gold = gold.reshape(-1)
    
    # 验证标签范围
    if torch.any(gold < 0) or torch.any(gold >= pred.size(1)):
        print(f"警告：标签值超出范围 [0, {pred.size(1)-1}]")
        print(f"标签值范围: min={gold.min().item()}, max={gold.max().item()}")
        # 将标签值裁剪到有效范围
        gold = torch.clamp(gold, 0, pred.size(1)-1)

    if smoothing:
        eps = 0.2
        n_class = pred.size(1)

        one_hot = torch.zeros_like(pred).scatter(1, gold.view(-1, 1), 1)
        one_hot = one_hot * (1 - eps) + (1 - one_hot) * eps / (n_class - 1)
        log_prb = F.log_softmax(pred, dim=1)

        loss = -(one_hot * log_prb).sum(dim=1).mean()
    else:
        loss = F.cross_entropy(pred, gold, reduction='mean')

    return loss

class IOStream():
    def __init__(self, path):
        self.f = open(path, 'a')

    def cprint(self, text):
        print(text)
        self.f.write(text+'\n')
        self.f.flush()

    def close(self):
        self.f.close()

def square_distance(src, dst):
    """
    Calculate Euclid distance between each two points.
    src^T * dst = xn * xm + yn * ym + zn * zm；
    sum(src^2, dim=-1) = xn*xn + yn*yn + zn*zn;
    sum(dst^2, dim=-1) = xm*xm + ym*ym + zm*zm;
    dist = (xn - xm)^2 + (yn - ym)^2 + (zn - zm)^2
         = sum(src**2,dim=-1)+sum(dst**2,dim=-1)-2*src^T*dst
    Input:
        src: source points, [B, N, C]
        dst: target points, [B, M, C]
    Output:
        dist: per-point square distance, [B, N, M]
    """
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, -1).view(B, N, 1)
    dist += torch.sum(dst ** 2, -1).view(B, 1, M)
    return dist

def index_points(points, idx):
    """
    Input:
        points: input points data, [B, N, C]
        idx: sample index data, [B, S]
    Return:
        new_points:, indexed points data, [B, S, C]
    """
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points

def query_ball_point(radius, nsample, xyz, new_xyz):
    """
    Input:
        radius: local region radius
        nsample: max sample number in local region
        xyz: all points, [B, N, 3]
        new_xyz: query points, [B, S, 3]
    Return:
        group_idx: grouped points index, [B, S, nsample]
    """
    device = xyz.device
    B, N, C = xyz.shape
    _, S, _ = new_xyz.shape
    group_idx = torch.arange(N, dtype=torch.long).to(device).view(1, 1, N).repeat([B, S, 1])
    sqrdists = square_distance(new_xyz, xyz)
    group_idx[sqrdists > radius ** 2] = N
    group_idx = group_idx.sort(dim=-1)[0][:, :, :nsample]
    group_first = group_idx[:, :, 0].view(B, S, 1).repeat([1, 1, nsample])
    mask = group_idx == N
    group_idx[mask] = group_first[mask]
    return group_idx

def knn_point(nsample, xyz, new_xyz):
    """
    找到每个新点的k个最近邻点
    Input:
        nsample: 每个点要找的最近邻点数量
        xyz: 所有点的坐标, [B, N, C]
        new_xyz: 查询点的坐标, [B, S, C]
    Return:
        group_idx: 每个查询点的最近邻点索引, [B, S, nsample]
    """
    # print(f"knn_point called with nsample={nsample}, xyz.shape={xyz.shape}, new_xyz.shape={new_xyz.shape}")
    try:
        # 验证输入
        if xyz.size(1) < nsample:
            print(f"警告：点数({xyz.size(1)})小于请求的nsample({nsample})，将使用所有可用点")
            nsample = xyz.size(1)
        
        # 计算平方距离
        sqrdists = square_distance(new_xyz, xyz)
        
        # 检查是否有无效值
        if torch.isnan(sqrdists).any() or torch.isinf(sqrdists).any():
            print("警告：距离计算中出现无效值，将被替换为0")
            sqrdists = torch.nan_to_num(sqrdists, nan=0.0, posinf=0.0, neginf=0.0)
        
        # 获取最近邻点的索引
        _, group_idx = torch.topk(sqrdists, nsample, dim=-1, largest=False, sorted=True)
        
        return group_idx
        
    except Exception as e:
        print(f"错误：在knn_point中处理点时出错: {str(e)}")
        print(f"输入形状: xyz={xyz.shape}, new_xyz={new_xyz.shape}")
        print(f"参数: nsample={nsample}")
        raise

def sample_and_group(npoint, radius, nsample, xyz, points):
    """
    Input:
        npoint: 采样点数
        radius: 局部区域半径
        nsample: 每个局部区域的最大采样点数
        xyz: 输入点云坐标数据, [B, N, 3]
        points: 输入点云特征数据, [B, N, D]
    Return:
        new_xyz: 采样后的点云坐标数据, [B, npoint, nsample, 3]
        new_points: 采样后的点云特征数据, [B, npoint, nsample, 3+D]
    """
    B, N, C = xyz.shape
    S = npoint
    xyz = xyz.contiguous()

    # 1. 使用最远点采样选择中心点
    fps_idx = pointnet2_utils.furthest_point_sample(xyz, npoint).long() # [B, npoint]
    new_xyz = index_points(xyz, fps_idx) # [B, npoint, 3]
    new_points = index_points(points, fps_idx) # [B, npoint, D]

    # 2. 对每个中心点找到其最近邻点
    try:
        # 确保nsample不超过可用点数
        actual_nsample = min(nsample, N)
        if actual_nsample < nsample:
            print(f"警告：可用点数({N})小于请求的nsample({nsample})，将使用{actual_nsample}个点")
        
        idx = knn_point(actual_nsample, xyz, new_xyz)
        
        # 3. 对每个局部区域进行特征提取
        grouped_xyz = index_points(xyz, idx) # [B, npoint, nsample, C]
        grouped_xyz_norm = grouped_xyz - new_xyz.view(B, S, 1, C)
        
        grouped_points = index_points(points, idx)
        # grouped_points_norm = grouped_points - new_points.view(B, S, 1, -1)
        # 一个更常见的做法是拼接归一化后的坐标和点特征
        # grouped_xyz_norm = grouped_xyz - new_xyz.view(B, S, 1, C)
        # grouped_points = index_points(points, idx) # [B, npoint, nsample, D]
        # 4. 拼接特征
        # new_points = torch.cat([grouped_points_norm, new_points.view(B, S, 1, -1).repeat(1, 1, actual_nsample, 1)], dim=-1)
        new_points = torch.cat([grouped_xyz_norm, grouped_points], dim=-1) # [B, npoint, nsample, C+D]
        return new_xyz, new_points
        
    except Exception as e:
        print(f"错误：在sample_and_group中处理点时出错: {str(e)}")
        print(f"输入形状: xyz={xyz.shape}, points={points.shape}")
        print(f"参数: npoint={npoint}, nsample={nsample}")
        raise