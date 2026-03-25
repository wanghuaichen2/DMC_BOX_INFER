# 🦷 牙冠自动生成项目（仅推理）

该项目源自[DMC_BOX](https://github.com/wanghuaichen2/DMC_BOX)，提供了一个轻量级的仅用于推理的流程，用于自动生成牙冠。
与原项目相比，此版本更侧重于高效的部署：
- ✅ 无需训练依赖项
- ✅ 在Windows上支持直接运行（支持 CPU/GPU）

### 📥输入
- 上颚点云（.ply/.txt）
- 下颚点云（.ply/.txt）
- 牙冠中心坐标 [x, y, z]
### 📤输出
- 生成的牙冠网格模型（.ply）
- PoinTr 重建点云（.txt）
- SAP 稠密点云（.txt）

## 🚀快速开始

### 单次推理（命令行）

```bash
# 指定输入文件和牙冠中心
python infer.py \
  --prep data/dental/crown/2162824020/2162824020_PreparationScan.ply \
  --anta data/dental/crown/2162824020/2162824020_AntagonistScan.ply \
  --shell_center 2.94 -17.82 -14.01
```

### 批量推理（Python 调用）

```python
from infer import build_model, get_crown
import torch

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = build_model('experiments/PoinTr/Tooth_models/default/ckpt-best.pth',
                     'experiments/PoinTr/Tooth_models/default/config.yaml',
                     device)

# 批量数据
batch = [
    ('data/case1/prep.ply', 'data/case1/anta.ply', [2.94, -17.82, -14.01]),
    ('data/case2/prep.ply', 'data/case2/anta.ply', [1.50, -10.20, -12.30]),
]

for prep, anta, center in batch:
    result = get_crown(model, prep, anta, center, output_dir='./output')
    print(result['mesh_file'])
```

## ⚙️命令行参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--prep` | `data/dental/crown/2162824020/2162824020_AntagonistScan.ply` | 上颚点云文件路径 |
| `--anta` | `data/dental/crown/2162824020/2162824020_AntagonistScan.ply` | 下颚点云文件路径 |
| `--shell_center` | `2.94 -17.82 -14.01` | 牙冠中心坐标 x y z |
| `--ckpt` | `experiments/PoinTr/Tooth_models/default/ckpt-best.pth` | 模型权重路径 |
| `--config` | `experiments/PoinTr/Tooth_models/default/config.yaml` | 模型配置路径 |
| `--output_dir` | `./output` | 输出目录 |
| `--npoints` | `10240` | FPS 下采样点数 |
| `--crop_radius` | `10.0` | 球形裁剪半径（与训练保持一致） |