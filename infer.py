"""
Windows Inference Script for Dental Crown Generation
Usage:
    python infer.py --prep data/prep.ply --anta data/anta.ply --shell_center 2.94 -17.82 -14.01
    python infer.py --prep data/prep.ply --anta data/anta.ply --shell_center 2.94 -17.82 -14.01 --output_dir ./output
"""
import os
import sys
import argparse
import numpy as np
import torch
import open3d as o3d
# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from easydict import EasyDict
from models.build import build_model_from_cfg
from SAP.src.utils import mc_from_psr, export_mesh
from utils.cpu_ops import furthest_point_sample, gather_operation


def parse_args():
    parser = argparse.ArgumentParser(description='Dental Crown Inference')
    parser.add_argument('--prep', type=str, default='data/dental/crown/2162824020/2162824020_PreparationScan.ply',
                        help='Path to preparation (upper jaw) .ply/.txt file')
    parser.add_argument('--anta', type=str, default='data/dental/crown/2162824020/2162824020_AntagonistScan.ply',
                        help='Path to antagonist (lower jaw) .ply/.txt file')
    parser.add_argument('--shell_center', type=float, nargs=3, default=[2.94, -17.82, -14.01],
                        help='Crown center coordinates (x y z)')
    parser.add_argument('--ckpt', type=str, default='experiments/PoinTr/Tooth_models/default/ckpt-best.pth',
                        help='Path to model checkpoint')
    parser.add_argument('--config', type=str, default='experiments/PoinTr/Tooth_models/default/config.yaml',
                        help='Path to model config yaml')
    parser.add_argument('--output_dir', type=str, default='./output',
                        help='Output directory for results')
    parser.add_argument('--npoints', type=int, default=10240,
                        help='Number of points after downsampling')
    parser.add_argument('--crop_radius', type=float, default=10.0,
                        help='Sphere crop radius around shell_center')
    return parser.parse_args()


def load_point_cloud(file_path):
    """Load point cloud from .ply or .txt file"""
    if file_path.endswith('.txt'):
        data = np.loadtxt(file_path)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(data[:, :3])
        if data.shape[1] >= 6:
            pcd.normals = o3d.utility.Vector3dVector(data[:, 3:6])
        return pcd
    else:
        return o3d.io.read_point_cloud(file_path)

 # 基于冠中心裁剪出基牙立方体，基于中心裁剪固定长宽高的数据box
def crop_point_cloud_cuboid(pc, shell_center):
    x_range = 10
    y_range = 10
    z_range = 8

    """根据指定中心裁剪点云"""
    pc_xyz = pc[:, :3]
    x_min, x_max = shell_center[0] - x_range, shell_center[0] + x_range
    y_min, y_max = shell_center[1] - y_range, shell_center[1] + y_range
    z_min, z_max = shell_center[2] - z_range, shell_center[2] + z_range
    mask = (
            (pc_xyz[:, 0] >= x_min) & (pc_xyz[:, 0] <= x_max) &
            (pc_xyz[:, 1] >= y_min) & (pc_xyz[:, 1] <= y_max) &
            (pc_xyz[:, 2] >= z_min) & (pc_xyz[:, 2] <= z_max)
    )
    cropped_pc = pc[mask]
    if cropped_pc.shape[0] == 0:
        raise ValueError("Cropped point cloud is empty! Adjust crop radius or shell_center.")
    return cropped_pc


def crop_point_cloud_sphere(pc, shell_center, radius=10.0):
    """Crop point cloud to a sphere around shell_center"""
    pc_xyz = pc[:, :3]
    dist_sq = ((pc_xyz[:, 0] - shell_center[0]) ** 2 +
               (pc_xyz[:, 1] - shell_center[1]) ** 2 +
               (pc_xyz[:, 2] - shell_center[2]) ** 2)
    mask = dist_sq <= radius ** 2
    cropped_pc = pc[mask]
    if cropped_pc.shape[0] == 0:
        raise ValueError("Cropped point cloud is empty! Adjust crop radius or shell_center.")
    return cropped_pc


def fps_downsample(points_tensor, npoints, device):
    """Furthest point sampling downsampling"""
    points_tensor = points_tensor.to(device)
    fps_idx = furthest_point_sample(points_tensor, npoints)
    sub_pc = gather_operation(
        points_tensor.transpose(1, 2).contiguous(), fps_idx
    ).transpose(1, 2).contiguous()
    return sub_pc


def normalize_points_mean_std(points):
    """Normalize points using mean and std"""
    context_mean = torch.mean(points, dim=0, keepdim=True)
    context_std = torch.std(points, dim=0, keepdim=True, unbiased=False)
    normalized = (points - context_mean) / context_std
    return normalized, context_mean, context_std


def build_model(ckpt_path, config_path, device):
    """Build model and load checkpoint"""
    import yaml
    if not os.path.exists(config_path):
        raise FileNotFoundError(f'Config not found: {config_path}')
    with open(config_path, 'r') as f:
        full_cfg = yaml.safe_load(f)
    model_cfg = EasyDict(full_cfg['model'])

    model = build_model_from_cfg(model_cfg)

    # Load checkpoint
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f'Checkpoint not found: {ckpt_path}')

    print(f'Loading checkpoint from {ckpt_path}...')
    # Use custom unpickler to remap numpy._core -> numpy.core for checkpoints saved with numpy 2.x
    import pickle
    import types
    _compat_pickle = types.ModuleType('compat_pickle')
    _compat_pickle.__name__ = 'compat_pickle'
    class _NumpyCompatUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module.startswith('numpy._core'):
                module = module.replace('numpy._core', 'numpy.core', 1)
            return super().find_class(module, name)
    _compat_pickle.Unpickler = _NumpyCompatUnpickler
    _compat_pickle.load = pickle.load
    _compat_pickle.UnpicklingError = pickle.UnpicklingError
    state_dict = torch.load(ckpt_path, map_location='cpu', pickle_module=_compat_pickle, weights_only=False)

    # Handle different checkpoint formats
    if 'base_model' in state_dict:
        model_state = state_dict['base_model']
    elif 'model' in state_dict:
        model_state = state_dict['model']
    else:
        model_state = state_dict

    # Remove 'module.' prefix if present
    new_state_dict = {}
    for k, v in model_state.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v

    model.load_state_dict(new_state_dict, strict=False)
    model.to(device)
    model.eval()

    epoch_info = state_dict.get('epoch', 'unknown')
    print(f'Model loaded successfully (epoch: {epoch_info})')
    return model


def get_crown(model, prep_path, anta_path, shell_center, output_dir='./output',
              npoints=10240, crop_radius=10.0, device=None):
    """
    Generate a dental crown from preparation and antagonist point clouds.

    Args:
        model: Pre-loaded PoinTr model (from build_model())
        prep_path: Path to preparation (upper jaw) .ply/.txt file
        anta_path: Path to antagonist (lower jaw) .ply/.txt file
        shell_center: Crown center coordinates [x, y, z]
        output_dir: Output directory for results
        npoints: Number of points after FPS downsampling
        crop_radius: Sphere crop radius around shell_center
        device: torch device (defaults to model's device)

    Returns:
        dict with keys: 'mesh_file', 'points_file', 'dense_file'
    """
    if device is None:
        device = next(model.parameters()).device

    os.makedirs(output_dir, exist_ok=True)

    # 1. Load point clouds
    if not os.path.exists(prep_path):
        raise FileNotFoundError(f'Preparation file not found: {prep_path}')
    if not os.path.exists(anta_path):
        raise FileNotFoundError(f'Antagonist file not found: {anta_path}')

    main_pcd = load_point_cloud(prep_path)
    opposing_pcd = load_point_cloud(anta_path)
    print(f'Preparation: {prep_path}')
    print(f'Antagonist: {anta_path}')

    # 2. Merge upper and lower jaw
    main_opposing = np.concatenate(
        (np.asarray(main_pcd.points), np.asarray(opposing_pcd.points)), axis=0
    )
    print(f'Merged point cloud: {main_opposing.shape[0]} points')

    # 3. Crop by sphere around shell_center
    shell_center = np.array(shell_center)
    main_opposing_partial = crop_point_cloud_sphere(main_opposing, shell_center, crop_radius)
    print(f'After sphere crop (radius={crop_radius}): {main_opposing_partial.shape[0]} points')

    # 4. Compute min/max for normalization
    min_gt = np.min(main_opposing_partial).astype(np.float32)
    max_gt = np.max(main_opposing_partial).astype(np.float32)

    # 5. FPS downsample
    if main_opposing_partial.shape[0] > npoints:
        pts_tensor = torch.from_numpy(main_opposing_partial).float().unsqueeze(0)
        main_opposing_partial = fps_downsample(pts_tensor, npoints, device).squeeze(0).cpu()
    else:
        main_opposing_partial = torch.from_numpy(main_opposing_partial).float()
        print(f'Warning: point count ({main_opposing_partial.shape[0]}) < npoints ({npoints}), skipping FPS')

    # 6. Normalize (mean-std)
    normalized, centroid, std_pc = normalize_points_mean_std(main_opposing_partial)

    # 7. Prepare tensors
    data_partial = normalized.float().unsqueeze(0)
    value_centroid = centroid.float().unsqueeze(0)
    value_std_pc = std_pc.float().unsqueeze(0)
    min_gt_t = torch.tensor([min_gt]).float()
    max_gt_t = torch.tensor([max_gt]).float()

    # 8. Inference
    print('Running inference...')
    with torch.no_grad():
        partial = data_partial.to(device)
        psr_grid, points, rebuild_points, min_depoint, max_depoint = model(
            partial,
            min_gt_t.to(device),
            max_gt_t.to(device),
            value_std_pc.to(device),
            value_centroid.to(device)
        )

    # 9. Post-process: denormalize rebuild_points
    dense_points = torch.multiply(rebuild_points[0].cpu(), value_std_pc.squeeze(0)) + value_centroid.squeeze(0)

    # 10. Marching cubes on PSR grid -> mesh
    threshold = 0
    v, f, _ = mc_from_psr(psr_grid, zero_level=threshold)
    min_dp = min_depoint.cpu().numpy()
    max_dp = max_depoint.cpu().numpy()
    de_p = (v * (max_dp + 1 - min_dp) + min_dp)
    de_point = (points.cpu().numpy() * (max_dp + 1 - min_dp) + min_dp)

    # 11. Generate output name from parent directory (case ID)
    from datetime import datetime
    timestamp = datetime.now().strftime('%Y%m%d%H%M%S')
    data_name = os.path.basename(os.path.dirname(os.path.abspath(prep_path))) + f'_{timestamp}'

    # 12. Save results
    points_file = os.path.join(output_dir, f'{data_name}_points.txt')
    np.savetxt(points_file, dense_points.squeeze(0).numpy(), fmt='%.6f', delimiter=' ')
    print(f'Saved point cloud: {points_file}')

    dense_file = os.path.join(output_dir, f'{data_name}_dense_points.txt')
    np.savetxt(dense_file, de_point.squeeze(0), fmt='%.6f', delimiter=' ')
    print(f'Saved dense points: {dense_file}')

    mesh_file = os.path.join(output_dir, f'{data_name}.ply')
    export_mesh(mesh_file, de_p, f)
    print(f'Saved mesh: {mesh_file}')

    print('Inference completed successfully!')
    return {'mesh_file': mesh_file, 'points_file': points_file, 'dense_file': dense_file}


if __name__ == '__main__':
    args = parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Load model once
    model = build_model(args.ckpt, args.config, device)

    # Run inference
    get_crown(
        model=model,
        prep_path=args.prep,
        anta_path=args.anta,
        shell_center=args.shell_center,
        output_dir=args.output_dir,
        npoints=args.npoints,
        crop_radius=args.crop_radius,
        device=device,
    )
