import os
import glob
import h5py
import csv
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
import pickle
from tqdm import tqdm
import warnings

try:
    from sklearn.neighbors import NearestNeighbors
except Exception:
    NearestNeighbors = None


def _normalize_feature_columns(features):
    features = np.asarray(features, dtype=np.float32)
    features[~np.isfinite(features)] = 0.0
    mean = features.mean(axis=0, keepdims=True)
    std = features.std(axis=0, keepdims=True)
    features = (features - mean) / (std + 1e-6)
    features = np.clip(features, -5.0, 5.0) / 5.0
    features[~np.isfinite(features)] = 0.0
    return features.astype(np.float32, copy=False)


def compute_2d_point_features(coords, knn_2d_k=16, radius_2d=0.10):
    """Return XY-plane local statistics for normalized xyz coordinates.

    The output columns are:
    xy_density, xy_knn_dist_mean, xy_knn_dist_std, local_z_std, xy_radius_count.
    No labels are used, so the same function is safe for train/eval/predict.
    """
    coords = np.asarray(coords, dtype=np.float32)
    n_points = coords.shape[0]
    if n_points == 0:
        return np.zeros((0, 5), dtype=np.float32)
    if n_points == 1 or NearestNeighbors is None:
        return np.zeros((n_points, 5), dtype=np.float32)

    xy = coords[:, :2].astype(np.float32, copy=False)
    z = coords[:, 2].astype(np.float32, copy=False)
    k = int(max(1, knn_2d_k))
    n_neighbors = min(n_points, k + 1)

    nbrs = NearestNeighbors(n_neighbors=n_neighbors, algorithm='auto')
    nbrs.fit(xy)
    distances, indices = nbrs.kneighbors(xy, return_distance=True)

    if n_neighbors > 1:
        neighbor_dist = distances[:, 1:]
        neighbor_idx = indices[:, 1:]
    else:
        neighbor_dist = np.zeros((n_points, 1), dtype=np.float32)
        neighbor_idx = np.arange(n_points, dtype=np.int64).reshape(-1, 1)

    xy_knn_dist_mean = neighbor_dist.mean(axis=1)
    xy_knn_dist_std = neighbor_dist.std(axis=1)
    local_z_std = z[neighbor_idx].std(axis=1)
    xy_density = 1.0 / (xy_knn_dist_mean + 1e-6)

    radius = float(radius_2d)
    if radius > 0:
        radius_neighbors = nbrs.radius_neighbors(xy, radius=radius, return_distance=False)
        xy_radius_count = np.asarray(
            [max(0, len(neigh) - 1) for neigh in radius_neighbors],
            dtype=np.float32
        )
    else:
        xy_radius_count = np.zeros(n_points, dtype=np.float32)

    raw_features = np.stack([
        np.log1p(xy_density),
        np.log1p(xy_knn_dist_mean),
        np.log1p(xy_knn_dist_std),
        local_z_std,
        np.log1p(xy_radius_count),
    ], axis=1)
    return _normalize_feature_columns(raw_features)


def build_point_features(coords, use_2d_features=False, knn_2d_k=16, radius_2d=0.10):
    coords = np.asarray(coords, dtype=np.float32)
    if not use_2d_features:
        return coords.astype(np.float32, copy=False)
    features_2d = compute_2d_point_features(coords, knn_2d_k=knn_2d_k, radius_2d=radius_2d)
    return np.concatenate([coords, features_2d], axis=1).astype(np.float32, copy=False)


def append_precomputed_2d_features(coords, features_2d):
    coords = np.asarray(coords, dtype=np.float32)
    features_2d = np.asarray(features_2d, dtype=np.float32)
    if len(coords) != len(features_2d):
        raise ValueError(
            f"coords/features length mismatch: {len(coords)} vs {len(features_2d)}"
        )
    return np.concatenate([coords, features_2d], axis=1).astype(np.float32, copy=False)

def download():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, 'data')
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
    if not os.path.exists(os.path.join(DATA_DIR, 'modelnet40_ply_hdf5_2048')):
        www = 'https://shapenet.cs.stanford.edu/media/modelnet40_ply_hdf5_2048.zip'
        zipfile = os.path.basename(www)
        os.system('wget %s; unzip %s' % (www, zipfile))
        os.system('mv %s %s' % (zipfile[:-4], DATA_DIR))
        os.system('rm %s' % (zipfile))

def load_data(partition):
    download()
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, 'data')
    all_data = []
    all_label = []
    for h5_name in glob.glob(os.path.join(DATA_DIR, 'modelnet40_ply_hdf5_2048', 'ply_data_%s*.h5'%partition)):
        f = h5py.File(h5_name)
        data = f['data'][:].astype('float32')
        label = f['label'][:].astype('int16')
        f.close()
        all_data.append(data)
        all_label.append(label)
    all_data = np.concatenate(all_data, axis=0)
    all_label = np.concatenate(all_label, axis=0)
    return all_data, all_label

def random_point_dropout(pc, max_dropout_ratio=0.875):
    dropout_ratio = np.random.random()*max_dropout_ratio
    drop_idx = np.where(np.random.random((pc.shape[0]))<=dropout_ratio)[0]
    if len(drop_idx)>0:
        pc[drop_idx,:] = pc[0,:]
    return pc

def translate_pointcloud(pointcloud):
    xyz1 = np.random.uniform(low=2./3., high=3./2., size=[3])
    xyz2 = np.random.uniform(low=-0.2, high=0.2, size=[3])
    translated_pointcloud = np.add(np.multiply(pointcloud, xyz1), xyz2).astype('float32')
    return translated_pointcloud

def jitter_pointcloud(pointcloud, sigma=0.01, clip=0.02):
    N, C = pointcloud.shape
    pointcloud += np.clip(sigma * np.random.randn(N, C), -1*clip, clip)
    return pointcloud

def rotate_pointcloud_xy(pointcloud, angle=None):
    if angle is None:
        angle = np.random.uniform(0, 2*np.pi)
    
    rotation_matrix = np.array([
        [np.cos(angle), -np.sin(angle), 0],
        [np.sin(angle), np.cos(angle), 0],
        [0, 0, 1]
    ])
    
    rotated_xy = np.dot(pointcloud[:, :2], rotation_matrix[:2, :2])
    rotated_pointcloud = np.hstack([rotated_xy, pointcloud[:, 2:3]])
    
    return rotated_pointcloud

def flip_pointcloud_xy(pointcloud, axis=None):
    if axis is None:
        axis = np.random.randint(0, 2)
    
    flipped_pointcloud = pointcloud.copy()
    if axis == 0:
        flipped_pointcloud[:, 1] = -flipped_pointcloud[:, 1]
    else:
        flipped_pointcloud[:, 0] = -flipped_pointcloud[:, 0]
    
    return flipped_pointcloud

def augment_pointcloud(pointcloud, augment_ratio=1.0):
    """
    快速单样本增强（不生成多个副本，直接在原数据上操作）
    """
    aug_pc = pointcloud.copy()
    
    # 1. 旋转增强
    if np.random.random() < 0.8:
        angle = np.random.uniform(0, 2*np.pi) * augment_ratio
        aug_pc = rotate_pointcloud_xy(aug_pc, angle)
    
    # 2. 翻转增强
    if np.random.random() < 0.5:
        axis = np.random.randint(0, 2)
        aug_pc = flip_pointcloud_xy(aug_pc, axis)
    
    # 3. 缩放增强
    if np.random.random() < 0.3:
        scale = np.random.uniform(0.8, 1.2) * augment_ratio
        aug_pc[:, :2] *= scale
    
    # 4. 平移增强
    if np.random.random() < 0.3:
        translation = np.random.uniform(-0.1, 0.1, 2) * augment_ratio
        aug_pc[:, :2] += translation
    
    # 5. 添加噪声
    if np.random.random() < 0.2:
        noise = np.random.normal(0, 0.01 * augment_ratio, aug_pc.shape)
        aug_pc += noise
    
    return aug_pc


class ModelNet40(Dataset):
    def __init__(self, num_points, partition='train'):
        self.data, self.label = load_data(partition)
        self.num_points = num_points
        self.partition = partition        

    def __getitem__(self, item):
        pointcloud = self.data[item][:self.num_points]
        label = self.label[item]
        if self.partition == 'train':
            pointcloud = random_point_dropout(pointcloud)
            pointcloud = translate_pointcloud(pointcloud)
            np.random.shuffle(pointcloud)
        return pointcloud, label

    def __len__(self):
        return self.data.shape[0]


class BioPointCloud(Dataset):
    """
    优化的生物点云数据集加载器
    支持大规模CSV文件的高效读取
    """
    def __init__(self, csv_path, num_points=1024, use_chunk=False, chunk_size=1000000, 
                 spatial_chunk=False, grid_size=10, augment=True, augment_ratio=1.0,
                 shuffle=True, seed=42, cache_dir=None, rebuild_cache=False, pixel_size=160.0,
                 sampling_strategy='random', minority_ratio=0.18, boundary_ratio=0.25,
                 boundary_grid_size=48, adaptive_boundary=False,
                 adaptive_boundary_boost=0.10, adaptive_boundary_threshold=0.20,
                 max_boundary_ratio=0.35, return_boundary_mask=False,
                 patch_sampling=False, patch_high_point_only=True,
                 patch_high_point_threshold=45000, patch_local_ratio=0.65,
                 patch_boundary_prob=0.55, patch_class2_prob=0.25,
                 patch_pool_size=45000, use_2d_features=False,
                 knn_2d_k=16, radius_2d=0.10):
        """
        Args:
            csv_path: CSV文件路径
            num_points: 每个样本采样的点数
            use_chunk: 是否使用分块加载
            chunk_size: 每次加载的块大小
            spatial_chunk: 是否使用空间分块
            grid_size: 空间网格大小
            augment: 是否使用数据增强
            augment_ratio: 数据增强倍率
            shuffle: 是否打乱数据
            seed: 随机种子
            cache_dir: 缓存目录
            rebuild_cache: 是否重建缓存
            pixel_size: 像素大小（nm），用于坐标缩放，默认160nm
        """
        self.csv_path = csv_path
        self.num_points = num_points
        self.use_chunk = use_chunk
        self.chunk_size = chunk_size
        self.spatial_chunk = spatial_chunk
        self.grid_size = grid_size
        self.augment = augment
        self.augment_ratio = augment_ratio
        self.shuffle = shuffle
        self.pixel_size = pixel_size  # 存储像素大小
        self.sampling_strategy = sampling_strategy
        self.minority_ratio = minority_ratio
        self.boundary_ratio = boundary_ratio
        self.boundary_grid_size = boundary_grid_size
        self.adaptive_boundary = adaptive_boundary
        self.adaptive_boundary_boost = adaptive_boundary_boost
        self.adaptive_boundary_threshold = adaptive_boundary_threshold
        self.max_boundary_ratio = max_boundary_ratio
        self.return_boundary_mask = return_boundary_mask
        self.patch_sampling = patch_sampling
        self.patch_high_point_only = patch_high_point_only
        self.patch_high_point_threshold = patch_high_point_threshold
        self.patch_local_ratio = patch_local_ratio
        self.patch_boundary_prob = patch_boundary_prob
        self.patch_class2_prob = patch_class2_prob
        self.patch_pool_size = patch_pool_size
        self.use_2d_features = bool(use_2d_features)
        self.knn_2d_k = int(knn_2d_k)
        self.radius_2d = float(radius_2d)
        np.random.seed(seed)
        
        # 设置缓存目录
        if cache_dir is None:
            cache_dir = os.path.join(os.path.dirname(csv_path), '.cache')
        os.makedirs(cache_dir, exist_ok=True)
        
        # 缓存文件路径
        cache_filename = f"{os.path.basename(csv_path)}_chunk{chunk_size}_spatial{spatial_chunk}.cache.pkl"
        self.cache_file = os.path.join(cache_dir, cache_filename)
        
        if use_chunk:
            if spatial_chunk:
                self._init_spatial_chunk(rebuild_cache)
            else:
                self._init_sequential_chunk(rebuild_cache)
        else:
            self._init_full_load()
    
    def _apply_pixel_scaling(self, coords):
        """
        应用像素大小缩放：x,y坐标乘以pixel_size
        Args:
            coords: 坐标数组 [N, 3]
        Returns:
            缩放后的坐标数组
        """
        scaled_coords = coords.copy()
        scaled_coords[:, 0] = scaled_coords[:, 0] * self.pixel_size  # x坐标
        scaled_coords[:, 1] = scaled_coords[:, 1] * self.pixel_size  # y坐标
        scaled_coords[:, 2] = scaled_coords[:, 2] * 0.72             # z 校准
        return scaled_coords
    
    def _init_full_load(self):
        """完整加载模式（适合小数据集）"""
        print(f"完整加载模式: {self.csv_path}")
        self.data = pd.read_csv(self.csv_path)
        
        # 第一列是label，2-4列是坐标
        self.labels = self.data.iloc[:, 0].values.astype(np.int64)
        self.coords = self.data.iloc[:, 1:4].values.astype(np.float32)
        
        # 应用像素大小缩放
        self.coords = self._apply_pixel_scaling(self.coords)
        
        if self.shuffle:
            indices = np.random.permutation(len(self.coords))
            self.coords = self.coords[indices]
            self.labels = self.labels[indices]

        self.features_2d = None
        if self.use_2d_features:
            # Compute once on the full CSV, then use sample indices to pick rows.
            # This keeps density/neighbor statistics from the whole point cloud.
            feature_coords = self.normalize_coords(self.coords)
            feature_coords = self.normalize_coords(feature_coords)
            self.features_2d = compute_2d_point_features(
                feature_coords,
                knn_2d_k=self.knn_2d_k,
                radius_2d=self.radius_2d
            )
        
        # 预计算全局归一化参数
        self.coords_min = self.coords.min(axis=0)
        self.coords_max = self.coords.max(axis=0)
        
        print(f"加载完成: {len(self.coords)} 个点")
        print(f"坐标范围 - X: [{self.coords_min[0]:.2f}, {self.coords_max[0]:.2f}], "
              f"Y: [{self.coords_min[1]:.2f}, {self.coords_max[1]:.2f}], "
              f"Z: [{self.coords_min[2]:.2f}, {self.coords_max[2]:.2f}]")
        self._prepare_sampling_indices()

    def _prepare_sampling_indices(self):
        self.class_indices = {}
        self.boundary_indices = np.array([], dtype=np.int64)
        self.c12_mixed_cell_ratio = 0.0
        self.c12_neighbor_cell_ratio = 0.0
        if not hasattr(self, 'labels'):
            return

        for class_id in np.unique(self.labels):
            self.class_indices[int(class_id)] = np.where(self.labels == class_id)[0]

        if self.sampling_strategy != 'balanced_boundary':
            return

        boundary_classes = {1, 2}
        candidate_mask = np.isin(self.labels, list(boundary_classes))
        if not np.any(candidate_mask):
            return

        xy = self.coords[:, :2]
        xy_min = xy.min(axis=0)
        xy_span = xy.max(axis=0) - xy_min + 1e-8
        grid_size = max(4, int(self.boundary_grid_size))
        grid_xy = np.floor((xy - xy_min) / xy_span * grid_size).astype(np.int32)
        grid_xy = np.clip(grid_xy, 0, grid_size - 1)

        cell_classes = {}
        for idx, (gx, gy) in enumerate(grid_xy):
            key = (int(gx), int(gy))
            if key not in cell_classes:
                cell_classes[key] = set()
            cell_classes[key].add(int(self.labels[idx]))

        boundary_cells = {
            key for key, labels in cell_classes.items()
            if 1 in labels and 2 in labels
        }
        if cell_classes:
            self.c12_mixed_cell_ratio = len(boundary_cells) / max(1, len(cell_classes))
            class1_cells = {key for key, labels in cell_classes.items() if 1 in labels}
            class2_cells = {key for key, labels in cell_classes.items() if 2 in labels}
            neighbor_cells = set()
            for gx, gy in class1_cells:
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        neighbor = (gx + dx, gy + dy)
                        if neighbor in class2_cells:
                            neighbor_cells.add((gx, gy))
                            neighbor_cells.add(neighbor)
            self.c12_neighbor_cell_ratio = len(neighbor_cells) / max(1, len(cell_classes))
        if boundary_cells:
            boundary_mask = np.array([
                (int(gx), int(gy)) in boundary_cells for gx, gy in grid_xy
            ])
            boundary_mask &= candidate_mask
            self.boundary_indices = np.where(boundary_mask)[0]

    def _sample_without_replacement(self, candidates, count, used):
        if count <= 0 or candidates is None or len(candidates) == 0:
            return []
        candidates = np.asarray(candidates, dtype=np.int64)
        if used:
            mask = ~np.isin(candidates, np.fromiter(used, dtype=np.int64))
            candidates = candidates[mask]
        if len(candidates) == 0:
            return []
        take = min(count, len(candidates))
        return np.random.choice(candidates, take, replace=False).tolist()

    def _balanced_boundary_sample_indices(self):
        total_points = len(self.coords)
        if total_points <= self.num_points:
            return np.arange(total_points)

        used = set()
        selected = []

        boundary_ratio = self.boundary_ratio
        if self.adaptive_boundary and (
            self.c12_mixed_cell_ratio >= self.adaptive_boundary_threshold or
            self.c12_neighbor_cell_ratio >= self.adaptive_boundary_threshold
        ):
            boundary_ratio = min(
                self.max_boundary_ratio,
                self.boundary_ratio + self.adaptive_boundary_boost
            )

        n_boundary = int(self.num_points * boundary_ratio)
        n_class2 = int(self.num_points * self.minority_ratio)
        n_class1 = int(self.num_points * 0.10)

        for candidates, count in [
            (self.boundary_indices, n_boundary),
            (self.class_indices.get(2), n_class2),
            (self.class_indices.get(1), n_class1),
        ]:
            picked = self._sample_without_replacement(candidates, count, used)
            selected.extend(picked)
            used.update(picked)

        remaining = self.num_points - len(selected)
        picked = self._sample_without_replacement(np.arange(total_points), remaining, used)
        selected.extend(picked)

        if len(selected) < self.num_points:
            pool = np.arange(total_points)
            fill = np.random.choice(pool, self.num_points - len(selected), replace=True).tolist()
            selected.extend(fill)

        selected = np.asarray(selected[:self.num_points], dtype=np.int64)
        np.random.shuffle(selected)
        return selected

    def _boundary_mask_for_sample(self, sample_idx):
        if not self.return_boundary_mask:
            return None
        if sample_idx is None:
            return np.zeros(self.num_points, dtype=np.float32)
        sample_idx = np.asarray(sample_idx, dtype=np.int64)
        if len(sample_idx) == 0 or len(self.boundary_indices) == 0:
            return np.zeros(len(sample_idx), dtype=np.float32)
        mask = np.isin(sample_idx, self.boundary_indices)
        mask &= np.isin(self.labels[sample_idx], [1, 2])
        return mask.astype(np.float32)

    def _patch_sample_indices(self):
        total_points = len(self.coords)
        if total_points <= self.num_points:
            return np.arange(total_points)
        if self.patch_high_point_only and total_points < self.patch_high_point_threshold:
            return self._balanced_boundary_sample_indices()

        r = np.random.rand()
        if r < self.patch_boundary_prob and len(self.boundary_indices) > 0:
            center_pool = self.boundary_indices
        elif r < self.patch_boundary_prob + self.patch_class2_prob and len(self.class_indices.get(2, [])) > 0:
            center_pool = self.class_indices.get(2)
        elif len(self.class_indices.get(1, [])) > 0:
            center_pool = self.class_indices.get(1)
        else:
            center_pool = np.arange(total_points)

        center_idx = int(np.random.choice(center_pool))
        xy = self.coords[:, :2]
        center_xy = self.coords[center_idx, :2]
        dist2 = np.sum((xy - center_xy) ** 2, axis=1)
        pool_size = min(total_points, max(self.num_points, int(self.patch_pool_size)))
        if pool_size < total_points:
            local_pool = np.argpartition(dist2, pool_size - 1)[:pool_size]
        else:
            local_pool = np.arange(total_points)

        n_local = int(self.num_points * self.patch_local_ratio)
        n_local = min(self.num_points, max(0, n_local))
        local_take = np.random.choice(
            local_pool,
            n_local,
            replace=len(local_pool) < n_local
        ).tolist()

        used = set(local_take)
        selected = list(local_take)
        n_boundary = min(
            self.num_points - len(selected),
            int(self.num_points * min(0.20, max(0.0, self.boundary_ratio)))
        )
        picked = self._sample_without_replacement(self.boundary_indices, n_boundary, used)
        selected.extend(picked)
        used.update(picked)

        remaining = self.num_points - len(selected)
        picked = self._sample_without_replacement(np.arange(total_points), remaining, used)
        selected.extend(picked)

        if len(selected) < self.num_points:
            fill = np.random.choice(
                np.arange(total_points),
                self.num_points - len(selected),
                replace=True
            ).tolist()
            selected.extend(fill)

        selected = np.asarray(selected[:self.num_points], dtype=np.int64)
        np.random.shuffle(selected)
        return selected
    
    def _init_sequential_chunk(self, rebuild_cache):
        """顺序分块模式"""
        # 尝试加载缓存
        if not rebuild_cache and os.path.exists(self.cache_file):
            print(f"加载缓存: {self.cache_file}")
            with open(self.cache_file, 'rb') as f:
                cache_data = pickle.load(f)
                self.total_points = cache_data['total_points']
                self.coords_min = cache_data['coords_min']
                self.coords_max = cache_data['coords_max']
                self.num_samples = cache_data.get('num_samples', 1)
        else:
            print(f"构建顺序分块索引: {self.csv_path}")
            self._build_sequential_cache()
        
        print(f"顺序分块模式: 总点数={self.total_points}, 样本数={self.num_samples}")
    
    def _build_sequential_cache(self):
        """构建顺序分块缓存"""
        # 统计总行数
        print("统计总行数...")
        self.total_points = sum(1 for _ in open(self.csv_path)) - 1
        
        # 计算坐标范围（应用像素缩放后的范围）
        print("计算坐标范围...")
        self.coords_min = None
        self.coords_max = None
        
        chunk_iter = pd.read_csv(self.csv_path, chunksize=100000)
        for chunk in tqdm(chunk_iter, desc="处理数据块"):
            coords = chunk.iloc[:, 1:4].values
            # 应用像素缩放
            scaled_coords = self._apply_pixel_scaling(coords)
            
            if self.coords_min is None:
                self.coords_min = scaled_coords.min(axis=0)
                self.coords_max = scaled_coords.max(axis=0)
            else:
                self.coords_min = np.minimum(self.coords_min, scaled_coords.min(axis=0))
                self.coords_max = np.maximum(self.coords_max, scaled_coords.max(axis=0))
        
        # 计算样本数（每个文件生成的样本数）
        self.num_samples = max(1, self.total_points // self.num_points)
        
        # 保存缓存
        print(f"保存缓存: {self.cache_file}")
        with open(self.cache_file, 'wb') as f:
            pickle.dump({
                'total_points': self.total_points,
                'coords_min': self.coords_min,
                'coords_max': self.coords_max,
                'num_samples': self.num_samples
            }, f)
    
    def _init_spatial_chunk(self, rebuild_cache):
        """空间分块模式"""
        # 尝试加载缓存
        if not rebuild_cache and os.path.exists(self.cache_file):
            print(f"加载空间分块缓存: {self.cache_file}")
            with open(self.cache_file, 'rb') as f:
                cache_data = pickle.load(f)
                self.coords_min = cache_data['coords_min']
                self.coords_max = cache_data['coords_max']
                self.grid_ranges_xy = cache_data['grid_ranges_xy']
                self.grid_point_counts = cache_data['grid_point_counts']
        else:
            print(f"构建空间分块索引: {self.csv_path}")
            self._build_spatial_cache()
        
        # 生成有效网格列表
        self.valid_grids = [(i, j) for i in range(self.grid_size) 
                           for j in range(self.grid_size) 
                           if self.grid_point_counts.get((i, j), 0) > 0]
        
        if self.shuffle:
            np.random.shuffle(self.valid_grids)
        
        print(f"空间分块模式: 有效网格数={len(self.valid_grids)}")
    
    def _build_spatial_cache(self):
        """构建空间分块缓存"""
        # 计算坐标范围（应用像素缩放后的范围）
        print("计算坐标范围...")
        self.coords_min = None
        self.coords_max = None
        
        chunk_iter = pd.read_csv(self.csv_path, chunksize=100000)
        for chunk in tqdm(chunk_iter, desc="处理数据块"):
            coords = chunk.iloc[:, 1:4].values
            # 应用像素缩放
            scaled_coords = self._apply_pixel_scaling(coords)
            
            if self.coords_min is None:
                self.coords_min = scaled_coords.min(axis=0)
                self.coords_max = scaled_coords.max(axis=0)
            else:
                self.coords_min = np.minimum(self.coords_min, scaled_coords.min(axis=0))
                self.coords_max = np.maximum(self.coords_max, scaled_coords.max(axis=0))
        
        # 在xy平面上划分网格（使用缩放后的坐标）
        self.grid_ranges_xy = np.linspace(self.coords_min[:2], self.coords_max[:2], self.grid_size + 1)
        
        # 统计每个网格的点数（使用缩放后的坐标进行筛选）
        print("统计网格点数...")
        self.grid_point_counts = {}
        chunk_iter = pd.read_csv(self.csv_path, chunksize=100000)
        for chunk in tqdm(chunk_iter, desc="统计网格"):
            coords = chunk.iloc[:, 1:4].values
            # 应用像素缩放
            scaled_coords = self._apply_pixel_scaling(coords)
            
            for i in range(self.grid_size):
                for j in range(self.grid_size):
                    x_min, x_max = self.grid_ranges_xy[i, 0], self.grid_ranges_xy[i+1, 0]
                    y_min, y_max = self.grid_ranges_xy[j, 1], self.grid_ranges_xy[j+1, 1]
                    
                    mask = ((scaled_coords[:, 0] >= x_min) & (scaled_coords[:, 0] < x_max) &
                           (scaled_coords[:, 1] >= y_min) & (scaled_coords[:, 1] < y_max))
                    
                    count = mask.sum()
                    if count > 0:
                        self.grid_point_counts[(i, j)] = self.grid_point_counts.get((i, j), 0) + count
        
        # 保存缓存
        print(f"保存空间分块缓存: {self.cache_file}")
        with open(self.cache_file, 'wb') as f:
            pickle.dump({
                'coords_min': self.coords_min,
                'coords_max': self.coords_max,
                'grid_ranges_xy': self.grid_ranges_xy,
                'grid_point_counts': self.grid_point_counts
            }, f)
    
    def __len__(self):
        if self.use_chunk:
            if self.spatial_chunk:
                return len(self.valid_grids)
            else:
                return self.num_samples
        else:
            return 1
    
    def _load_sequential_sample(self):
        """顺序加载样本"""
        # 随机选择起始位置
        if self.total_points > self.num_points:
            start_idx = np.random.randint(0, self.total_points - self.num_points)
            n_rows = self.num_points
        else:
            start_idx = 0
            n_rows = self.total_points
    
        # 注意：pandas 的 skiprows 包括 header，因此这里从 1 开始跳过 header 行
        try:
            # 第一次尝试：假设文件有表头
            chunk = pd.read_csv(
                self.csv_path,
                skiprows=range(1, start_idx + 1),  # 跳过 header + 已读行
                nrows=n_rows,
                header=0,  # 自动跳过表头
                usecols=[0, 1, 2, 3],  # 仅取前4列
                names=['label', 'x', 'y', 'z'],  # 确保列名统一
                dtype={'label': np.int64, 'x': np.float32, 'y': np.float32, 'z': np.float32}
            )
        except Exception:
            # 第二次尝试：文件可能无表头
            chunk = pd.read_csv(
                self.csv_path,
                skiprows=start_idx + 1,
                nrows=n_rows,
                header=None,
                usecols=[0, 1, 2, 3],
                names=['label', 'x', 'y', 'z'],
                dtype={'label': np.int64, 'x': np.float32, 'y': np.float32, 'z': np.float32}
            )
    
        labels = chunk['label'].values.astype(np.int64)
        coords = chunk[['x', 'y', 'z']].values.astype(np.float32)
    
        # 应用像素缩放
        coords = self._apply_pixel_scaling(coords)
    
        return coords, labels

    def _load_spatial_sample(self, grid_idx):
        """空间分块加载样本"""
        i, j = self.valid_grids[grid_idx]
        
        # 网格边界（使用缩放后的坐标范围）
        x_min, x_max = self.grid_ranges_xy[i, 0], self.grid_ranges_xy[i+1, 0]
        y_min, y_max = self.grid_ranges_xy[j, 1], self.grid_ranges_xy[j+1, 1]
        
        # 读取并筛选网格内的点
        grid_coords_list = []
        grid_labels_list = []
        
        chunk_iter = pd.read_csv(self.csv_path, chunksize=100000)
        for chunk in chunk_iter:
            coords = chunk.iloc[:, 1:4].values
            labels = chunk.iloc[:, 0].values
            
            # 应用像素缩放
            scaled_coords = self._apply_pixel_scaling(coords)
            
            # 使用缩放后的坐标进行网格筛选
            mask = ((scaled_coords[:, 0] >= x_min) & (scaled_coords[:, 0] < x_max) &
                   (scaled_coords[:, 1] >= y_min) & (scaled_coords[:, 1] < y_max))
            
            if mask.any():
                grid_coords_list.append(scaled_coords[mask])  # 使用缩放后的坐标
                grid_labels_list.append(labels[mask])
        
        if not grid_coords_list:
            # 如果网格为空，随机采样
            return self._load_sequential_sample()
        
        # 合并所有块
        coords = np.vstack(grid_coords_list).astype(np.float32)
        labels = np.concatenate(grid_labels_list).astype(np.int64)
        
        # 采样
        if len(coords) > self.num_points:
            sample_idx = np.random.choice(len(coords), self.num_points, replace=False)
            coords = coords[sample_idx]
            labels = labels[sample_idx]
        
        return coords, labels
    
    def __getitem__(self, idx):
        sample_idx = None
        if self.use_chunk:
            if self.spatial_chunk:
                coords, labels = self._load_spatial_sample(idx)
            else:
                coords, labels = self._load_sequential_sample()
        else:
            if self.patch_sampling:
                sample_idx = self._patch_sample_indices()
            elif self.sampling_strategy == 'balanced_boundary':
                sample_idx = self._balanced_boundary_sample_indices()
            elif len(self.coords) > self.num_points:
                sample_idx = np.random.choice(len(self.coords), self.num_points, replace=False)
            else:
                sample_idx = np.arange(len(self.coords))
            
            coords = self.coords[sample_idx]
            labels = self.labels[sample_idx]
            sample_features_2d = None
            if self.use_2d_features and getattr(self, 'features_2d', None) is not None:
                sample_features_2d = self.features_2d[sample_idx]
        
        # 数据增强
        if self.augment:
            coords = augment_pointcloud(coords, self.augment_ratio)
        
        # 归一化坐标
        coords = self.normalize_coords(coords)
        
        coords = self.normalize_coords(coords)
        if self.use_2d_features:
            if 'sample_features_2d' in locals() and sample_features_2d is not None:
                coords = append_precomputed_2d_features(coords, sample_features_2d)
            else:
                coords = build_point_features(
                    coords,
                    use_2d_features=True,
                    knn_2d_k=self.knn_2d_k,
                    radius_2d=self.radius_2d
                )

        if self.return_boundary_mask:
            if sample_idx is None:
                boundary_mask = np.zeros(len(labels), dtype=np.float32)
            else:
                boundary_mask = self._boundary_mask_for_sample(sample_idx)
            return coords, labels, boundary_mask

        return coords, labels
    
    def normalize_coords(self, coords):
        """
        按真实比例归一化：保持 x,y 的物理比例，
        并将 z 轴单独归一化到 [-1, 1]。
        """
        coords = coords.copy()
    
        # 计算整体中心 (x,y 使用真实比例)
        coords_min = np.min(coords, axis=0)
        coords_max = np.max(coords, axis=0)
        coords_center = (coords_max + coords_min) / 2.0
    
        # 对 x,y 使用全局比例缩放
        max_range_xy = np.max(coords_max[:2] - coords_min[:2])
        coords[:, 0:2] = (coords[:, 0:2] - coords_center[0:2]) / (max_range_xy / 2.0 + 1e-8)
    
        # 对 z 单独归一化到 [-1,1]
        z_min, z_max = coords_min[2], coords_max[2]
        coords[:, 2] = 2 * (coords[:, 2] - z_min) / (z_max - z_min + 1e-8) - 1
    
        return coords




class MultiCSVBioPointCloud(Dataset):
    """
    多CSV文件生物点云数据集
    适配main.py的训练流程
    """
    def __init__(self, data_dir, num_points=1024, use_chunk=False, chunk_size=1000000,
                 spatial_chunk=False, grid_size=10, augment=True, augment_ratio=1.0,
                 shuffle=True, seed=42, cache_dir=None, rebuild_cache=False, pixel_size=160.0,
                 skip_short_files=True, sampling_strategy='random', minority_ratio=0.18,
                 boundary_ratio=0.25, boundary_grid_size=48, hard_csv_report='',
                 hard_top_k=100, hard_repeat=1, target_patterns='',
                 target_repeat=1, high_point_repeat=1, high_point_threshold=45000,
                 adaptive_boundary=False, adaptive_boundary_boost=0.10,
                 adaptive_boundary_threshold=0.20, max_boundary_ratio=0.35,
                 return_boundary_mask=False, patch_sampling=False,
                 patch_high_point_only=True, patch_high_point_threshold=45000,
                 patch_local_ratio=0.65, patch_boundary_prob=0.55,
                 patch_class2_prob=0.25, patch_pool_size=45000,
                 use_2d_features=False, knn_2d_k=16, radius_2d=0.10):
        """
        Args:
            data_dir: 包含多个CSV文件的目录
            num_points: 每个样本采样的点数
            use_chunk: 是否使用分块加载
            chunk_size: 每次加载的块大小
            spatial_chunk: 是否使用空间分块
            grid_size: 空间网格大小
            augment: 是否使用数据增强
            augment_ratio: 数据增强倍率
            shuffle: 是否打乱数据
            seed: 随机种子
            cache_dir: 缓存目录
            rebuild_cache: 是否重建缓存
            pixel_size: 像素大小（nm），用于坐标缩放，默认160nm
            skip_short_files: 是否跳过点数少于num_points的CSV文件
            sampling_strategy: random 或 balanced_boundary
            hard_csv_report: csv_error_report/worst_csv路径，用于重复采样低分CSV
        """
        self.num_points = num_points
        self.augment = augment
        self.augment_ratio = augment_ratio
        self.pixel_size = pixel_size
        self.sampling_strategy = sampling_strategy
        self.hard_file_names = self._load_hard_file_names(hard_csv_report, hard_top_k)
        self.hard_repeat = max(1, int(hard_repeat))
        self.target_patterns = [
            p.strip() for p in str(target_patterns).split(',') if p.strip()
        ]
        self.target_repeat = max(1, int(target_repeat))
        self.high_point_repeat = max(1, int(high_point_repeat))
        self.high_point_threshold = int(high_point_threshold)
        self.return_boundary_mask = return_boundary_mask
        self.patch_sampling = patch_sampling
        self.use_2d_features = bool(use_2d_features)
        self.knn_2d_k = int(knn_2d_k)
        self.radius_2d = float(radius_2d)
        np.random.seed(seed)
        
        # 获取所有CSV文件
        csv_files = sorted([f for f in os.listdir(data_dir) if f.endswith('.csv')])
        if not csv_files:
            raise ValueError(f"在目录 {data_dir} 中没有找到CSV文件")
        
        self.csv_files = [os.path.join(data_dir, f) for f in csv_files]
        print(f"找到 {len(self.csv_files)} 个CSV文件")
        
        # 设置缓存目录
        if cache_dir is None:
            cache_dir = os.path.join(data_dir, '.cache')
        
        # 为每个文件创建数据集实例
        self.datasets = []
        self.dataset_sizes = []
        self.skipped_short_files = []
        self.hard_loaded_files = []
        self.target_loaded_files = []
        self.high_point_loaded_files = []
        
        for csv_file in tqdm(self.csv_files, desc="初始化数据集"):
            try:
                dataset = BioPointCloud(
                    csv_path=csv_file,
                    num_points=num_points,
                    use_chunk=use_chunk,
                    chunk_size=chunk_size,
                    spatial_chunk=spatial_chunk,
                    grid_size=grid_size,
                    augment=augment,
                    augment_ratio=augment_ratio,
                    shuffle=shuffle,
                    seed=seed,
                    cache_dir=cache_dir,
                    rebuild_cache=rebuild_cache,
                    pixel_size=pixel_size,  # 传递像素大小参数
                    sampling_strategy=sampling_strategy,
                    minority_ratio=minority_ratio,
                    boundary_ratio=boundary_ratio,
                    boundary_grid_size=boundary_grid_size,
                    adaptive_boundary=adaptive_boundary,
                    adaptive_boundary_boost=adaptive_boundary_boost,
                    adaptive_boundary_threshold=adaptive_boundary_threshold,
                    max_boundary_ratio=max_boundary_ratio,
                    return_boundary_mask=return_boundary_mask,
                    patch_sampling=patch_sampling,
                    patch_high_point_only=patch_high_point_only,
                    patch_high_point_threshold=patch_high_point_threshold,
                    patch_local_ratio=patch_local_ratio,
                    patch_boundary_prob=patch_boundary_prob,
                    patch_class2_prob=patch_class2_prob,
                    patch_pool_size=patch_pool_size,
                    use_2d_features=use_2d_features,
                    knn_2d_k=knn_2d_k,
                    radius_2d=radius_2d
                )
                point_count = None
                if hasattr(dataset, 'coords'):
                    point_count = len(dataset.coords)
                elif hasattr(dataset, 'total_points'):
                    point_count = dataset.total_points
                elif hasattr(dataset, 'grid_point_counts'):
                    point_count = sum(dataset.grid_point_counts.values())

                if skip_short_files and point_count is not None and point_count < num_points:
                    self.skipped_short_files.append((csv_file, point_count))
                    print(f"跳过点数不足的CSV: {csv_file}, 点数={point_count}, 需要={num_points}")
                    continue

                self.datasets.append(dataset)
                self.dataset_sizes.append(len(dataset))

                base_name = os.path.basename(csv_file)
                repeat_count = 1
                if base_name in self.hard_file_names:
                    self.hard_loaded_files.append(base_name)
                    repeat_count = max(repeat_count, self.hard_repeat)
                if self.target_patterns and any(p in base_name for p in self.target_patterns):
                    self.target_loaded_files.append(base_name)
                    repeat_count = max(repeat_count, self.target_repeat)
                if point_count is not None and point_count >= self.high_point_threshold:
                    self.high_point_loaded_files.append(base_name)
                    repeat_count = max(repeat_count, self.high_point_repeat)

                for _ in range(repeat_count - 1):
                    self.datasets.append(dataset)
                    self.dataset_sizes.append(len(dataset))
            except Exception as e:
                print(f"警告: 加载文件 {csv_file} 失败: {str(e)}")
                continue
        
        if not self.datasets:
            raise ValueError("没有成功加载任何数据集")
        
        # 计算累积大小
        self.cumulative_sizes = np.cumsum([0] + self.dataset_sizes)
        self.total_size = self.cumulative_sizes[-1]
        
        print(f"成功加载 {len(self.datasets)} 个数据集，总样本数: {self.total_size}")
        if self.hard_file_names:
            print(f"hard_csv_report匹配到 {len(self.hard_loaded_files)} 个训练CSV; hard_repeat={self.hard_repeat}")
        if self.target_patterns:
            print(f"target_patterns匹配到 {len(self.target_loaded_files)} 个训练CSV; target_repeat={self.target_repeat}")
        if self.high_point_repeat > 1:
            print(f"high_point_repeat匹配到 {len(self.high_point_loaded_files)} 个训练CSV; threshold={self.high_point_threshold}; high_point_repeat={self.high_point_repeat}")
        if self.skipped_short_files:
            print(f"已跳过 {len(self.skipped_short_files)} 个点数少于 {num_points} 的CSV文件")
        print(f"像素大小: {pixel_size}nm，X和Y坐标已应用缩放")

    def _load_hard_file_names(self, report_path, top_k):
        if not report_path:
            return set()
        if not os.path.exists(report_path):
            print(f"警告: hard_csv_report不存在: {report_path}")
            return set()
        hard_names = []
        try:
            with open(report_path, newline='', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    name = row.get('file_name') or os.path.basename(row.get('csv_file', ''))
                    if name:
                        hard_names.append(name)
                    if top_k > 0 and len(hard_names) >= top_k:
                        break
        except Exception as exc:
            print(f"警告: 读取hard_csv_report失败: {exc}")
            return set()
        return set(hard_names)
    
    def __len__(self):
        return self.total_size
    
    def __getitem__(self, idx):
        # 找到对应的数据集
        dataset_idx = np.searchsorted(self.cumulative_sizes[1:], idx, side='right')
        sample_idx = idx - self.cumulative_sizes[dataset_idx]
        
        return self.datasets[dataset_idx][sample_idx]


if __name__ == '__main__':
    # 测试代码
    data_dir = r'G:\20250403\savev4'
    
    print("=" * 60)
    print("测试1: 顺序分块模式（应用像素缩放）")
    print("=" * 60)
    dataset = MultiCSVBioPointCloud(
        data_dir=data_dir,
        num_points=1024,
        use_chunk=True,
        spatial_chunk=False,
        augment=True,
        rebuild_cache=False,
        pixel_size=160.0  # 指定像素大小
    )
    
    print(f"\n数据集大小: {len(dataset)}")
    for i in range(min(3, len(dataset))):
        coords, labels = dataset[i]
        print(f"\n样本 {i}:")
        print(f"  坐标形状: {coords.shape}")
        print(f"  标签形状: {labels.shape}")
        print(f"  坐标范围 - X: [{coords[:, 0].min():.2f}, {coords[:, 0].max():.2f}], "
              f"Y: [{coords[:, 1].min():.2f}, {coords[:, 1].max():.2f}], "
              f"Z: [{coords[:, 2].min():.2f}, {coords[:, 2].max():.2f}]")
        print(f"  唯一标签: {np.unique(labels)}")
