"""
IO工具函数 - NIfTI和骨架文件的读写
"""

from pathlib import Path
from typing import Tuple, Optional, Union
import numpy as np
import pickle

try:
    import nibabel as nib
    HAVE_NIBABEL = True
except ImportError:
    HAVE_NIBABEL = False
    nib = None

try:
    from osteoid import Skeleton
    HAVE_OSTEOID = True
except ImportError:
    HAVE_OSTEOID = False
    Skeleton = None


def ensure_dir(path: Union[str, Path]) -> Path:
    """确保目录存在，不存在则创建"""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_nifti_mask(nii_path: str) -> Tuple[np.ndarray, np.ndarray, tuple]:
    """
    加载NIfTI格式mask文件
    
    Args:
        nii_path: NIfTI文件路径
        
    Returns:
        tuple: (data, affine, spacing)
            - data: numpy数组
            - affine: 4x4仿射矩阵
            - spacing: 体素尺寸 (sz, sy, sx) in mm
    """
    if not HAVE_NIBABEL:
        raise RuntimeError("需要安装 nibabel: pip install nibabel")
    
    img = nib.load(nii_path)
    data = img.get_fdata()
    affine = img.affine
    
    # 提取spacing
    header = img.header
    spacing = tuple(float(x) for x in header.get_zooms()[:3])
    
    # 二值化
    mask = (data > 0).astype(np.uint8)
    
    print(f"[IO] 加载 {nii_path}")
    print(f"[IO] 形状: {mask.shape}, Spacing: {spacing} mm")
    print(f"[IO] 前景体素数: {mask.sum()}")
    
    return mask, affine, spacing


def save_nifti(data: np.ndarray, affine: np.ndarray, output_path: str):
    """
    保存为NIfTI格式
    
    Args:
        data: 数据数组
        affine: 4x4仿射矩阵
        output_path: 输出路径
    """
    if not HAVE_NIBABEL:
        raise RuntimeError("需要安装 nibabel")
    
    ensure_dir(Path(output_path).parent)
    img = nib.Nifti1Image(data.astype(np.float32), affine)
    nib.save(img, output_path)
    print(f"[IO] 保存到 {output_path}")


def load_skeleton_pkl(pkl_path: str) -> 'Skeleton':
    """
    从pkl文件加载骨架对象
    
    Args:
        pkl_path: pickle文件路径
        
    Returns:
        Skeleton对象
    """
    if not HAVE_OSTEOID:
        raise RuntimeError("需要安装 osteoid-skeleton: pip install osteoid-skeleton")
    
    with open(pkl_path, 'rb') as f:
        skel = pickle.load(f)
    
    print(f"[IO] 加载骨架 {pkl_path}")
    print(f"[IO] 顶点数: {len(skel.vertices)}, 边数: {len(skel.edges)}")
    
    return skel


def save_skeleton_pkl(skel: 'Skeleton', output_path: str):
    """
    保存骨架对象为pkl文件
    
    Args:
        skel: Skeleton对象
        output_path: 输出路径
    """
    ensure_dir(Path(output_path).parent)
    
    with open(output_path, 'wb') as f:
        pickle.dump(skel, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    print(f"[IO] 保存骨架到 {output_path}")


def skeleton_to_swc(skel: 'Skeleton', output_path: str, spacing: Optional[tuple] = None):
    """
    将骨架转换为SWC格式文件
    
    SWC格式:
    n T x y z R P
    n: 节点ID
    T: 节点类型 (0=未定义, 1=体细胞, 2=轴突, 3=树突, 4=尖端)
    x,y,z: 坐标 (物理坐标，如果有spacing则转换)
    R: 半径
    P: 父节点ID (-1表示根)
    
    Args:
        skel: Skeleton对象
        output_path: 输出路径
        spacing: 体素尺寸，用于转换到物理坐标 (可选)
    """
    ensure_dir(Path(output_path).parent)
    
    vertices = np.asarray(skel.vertices)  # (N, 3) zyx
    edges = np.asarray(skel.edges).reshape(-1, 2)  # (E, 2)
    radius = np.asarray(skel.radius).reshape(-1)  # (N,)
    
    # 构建父节点映射
    parent_map = {i: -1 for i in range(len(vertices))}
    for u, v in edges:
        # 简单处理: 假设较低的节点ID为父
        # 实际应该基于拓扑排序
        if parent_map[v] == -1:
            parent_map[v] = u + 1  # SWC使用1-based索引
        elif parent_map[u] == -1:
            parent_map[u] = v + 1
    
    # 转换为物理坐标
    if spacing is not None:
        coords = vertices * np.array(spacing)  # zyx -> zyx物理坐标
    else:
        coords = vertices
    
    # 写入SWC (注意: SWC通常使用xyz顺序)
    with open(output_path, 'w') as f:
        f.write("# SWC format\n")
        f.write("# n T x y z R P\n")
        
        for i in range(len(vertices)):
            z, y, x = coords[i]
            r = radius[i] if i < len(radius) else 0.5
            p = parent_map[i]
            f.write(f"{i+1} 2 {x:.6f} {y:.6f} {z:.6f} {r:.6f} {p}\n")
    
    print(f"[IO] 保存SWC到 {output_path}")


def load_config(config_path: str) -> dict:
    """
    加载YAML配置文件
    
    Args:
        config_path: YAML文件路径
        
    Returns:
        配置字典
    """
    try:
        import yaml
    except ImportError:
        raise RuntimeError("需要安装 pyyaml: pip install pyyaml")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    return config


def save_obj(verts: np.ndarray, faces: np.ndarray, output_path: str):
    """
    保存为OBJ格式3D模型
    
    Args:
        verts: 顶点坐标 (N, 3)
        faces: 面片索引 (M, 3)
        output_path: 输出路径
    """
    ensure_dir(Path(output_path).parent)
    
    with open(output_path, 'w') as f:
        # 写入顶点
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        
        # 写入面片 (OBJ使用1-based索引)
        for face in faces:
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")
    
    print(f"[IO] 保存OBJ到 {output_path}")
