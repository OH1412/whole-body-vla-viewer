# Whole Body VLA Viewer

使用 Python、Tk 和 MuJoCo 在 Linux 桌面回放本地人形机器人数据。仓库仅包含播放器源码、测试、启动脚本和文档。请自行准备有权使用的数据集及机器人模型。

| 数据源 | 可以查看的内容 |
| --- | --- |
| PHUMA | G1、H1-2 的浮动基座、关节姿态和轨迹，支持筛选、变速、截图和视频导出 |
| BONES-SEED | 同一动作的 G1 和两种 SOMA 表示，可对齐播放并查看交互标注 |
| Humanoid Everyday | 实测机器人姿态、第一视角视频、深度、点云、原始字段和 Dex3-1 双手触觉热图 |
| HUMANO | G1 + Dex3 仿真训练示范，43 个关节、同步第一视角、动作曲线和本地审核标注 |

## 快速开始

```bash
git clone https://github.com/OH1412/whole-body-vla-viewer.git
cd whole-body-vla-viewer
```

使用 Python 3.10 或以上版本，桌面环境需要 Tk 和 OpenGL。若已有可用环境，可直接运行启动脚本。它只检测依赖，不会安装软件。新环境可用 `python -m pip install -r requirements.txt` 准备 Python 包。Tk 需由系统或所用 Python 环境提供。

使用已有环境时，下面的命令可以确认解释器与依赖，并查看两个入口的参数。

```bash
export PHUMA_PYTHON="$(command -v python3)"
"$PHUMA_PYTHON" -c 'import tkinter, mujoco, numpy, glfw, PIL, pyarrow, indexed_gzip, scipy, cv2, OpenGL'
./play.sh --review --help
./play.sh --help
```

### Linux 文字出现锯齿

如果中英文都显示成小号点阵字，请检查 Tk 的构建版本。部分 Conda 环境使用 `noxft`，即使系统已安装中文字体，Tk 也可能只显示 `fixed`。在 Linux 上可安装 Noto Sans CJK SC 字体，并在仓库根目录创建支持 Xft 的独立环境：

```bash
conda create -p ./.viewer-xft --override-channels -c conda-forge python=3.12 'tk=8.6.13=xft*' pip
./.viewer-xft/bin/python -m pip install -r requirements.txt
./play.sh --review
```

若设置了 `PHUMA_PYTHON`，启动脚本会优先使用该解释器。否则优先尝试仓库内的 `.viewer-xft` 环境。切换 Tk 后需重新打开播放器窗口。

### 没有数据集时先试播

以下示例在临时目录生成一段三秒的 G1 腰部转动。第一条播放命令列出动作，第二条打开三维窗口。首次渲染需要本机 G1 模型或可用网络。生成的文件留在临时目录中。

```bash
demo="$(mktemp -d)"
python3 adapt_motion.py "$demo/demo.csv" --demo --robot g1 --fps 30 --output "$demo/motions"
./play.sh --data "$demo/motions" --robot g1 --list
./play.sh --data "$demo/motions" --robot g1
```

### 打开已有数据集

在仓库目录运行以下命令，将路径换成包含各数据源的父目录。可以只准备其中一个数据源。

```bash
./play.sh --data-root /path/to/datasets
```

在动作库选择数据集，输入关键词并回车。播放时可拖动时间轴或逐帧查看。选择带触觉的 G1 动作后，点击 **触觉热图**。也可以用本地已有的 episode 编号直接打开热图并定位到增量峰值。

```bash
./play.sh --data-root /path/to/datasets --tactile 3512
```

### HUMANO 训练示范

安装 `requirements.txt` 中的 PyAV 后，点击 **HUMANO** 或使用下面的命令。默认读取数据根目录下的 `HUMANO/`，也可将 `HUMANO_ROOT` 指向包含 `data/` 和 `resources/` 的[发布目录](https://huggingface.co/datasets/Symbiosis-Robotics/HUMANO)。审核记录写到可写的 `--data-root` 目录。

```bash
HUMANO_ROOT=/path/to/release ./play.sh --data-root /path/to/datasets --humano
```

- 保留 `data/<suite>/<task>.zip` 和 `resources/unitree-g1-urdf.zip`。任务包只读，首次使用时将 G1 的 MJCF 和网格缓存到 `VLA_CACHE_DIR`。仅列出 `train/` 下的示范，评测初始状态不进入动作库。
- 按套件、任务、审核状态筛选。搜索框支持任务名、英文指令、初始条件、示范编号和备注。比如输入 `condition AppleToDrawer 000025`。用左键拖动三维区旋转，滚轮缩放。左侧模型按记录的基座与 43 维关节角做运动学回放，交互物体见右侧原始视频。
- 帧号从 0 起，与 Parquet 的 `frame_index` 一致。曲线可选观测关节角、64 维 SONIC 编码或双手目标，点击或拖动可定位到相应时刻。手指状态与动作目标按各自字段的原始顺序命名，关节姿态按模型关节名称写入。
- 点击 **标注当前示范** 可记录正常、待复核、异常或未审核，以及备注和当前帧。每段保留最新一次标注，重新打开标注窗口可跳回该帧。数据保存在 `统一分类/HUMANO.sqlite`，以发布版本、套件、任务和示范号区分。缺少 `manifest.json` 时，以所在目录的实际路径区分版本。

### 本地目录

```text
datasets/
├── PHUMA/
│   └── data.zip
├── bones-seed/
│   ├── metadata/                  # 需要 *v004.parquet
│   ├── g1.tar.gz
│   ├── soma_proportional.tar.gz
│   ├── soma_uniform.tar.gz
│   └── soma_shapes/               # 可选的人体表面模型
└── humanoid-everyday-partial/
    ├── data/chunk-*/              # episode_*.parquet
    ├── videos/chunk-*/egocentric/ # 可选的同名 MP4
    └── meta/                      # 可选的 tasks.jsonl、episodes.jsonl
```

数据目录依次取自首个参数 `--data-root`、环境变量 `VLA_DATA_ROOT`、仓库中的本地文件 `.data-root` 或当前工作目录。若使用 `.data-root`，只需在文件里写一行绝对路径。首次启动会在数据目录创建 `审核分类/` 存放窗口锁与手动整理的记录，需要写权限。

| 可选设置 | 用途 |
| --- | --- |
| `PHUMA_PYTHON` | 指定已有的 Python 可执行文件 |
| `.deps-path` | 仅本机使用的文本文件，写一行可信的额外 Python 包目录，供审核播放器使用 |
| `VLA_CACHE_DIR` | 模型和归档索引缓存，默认使用数据目录中的 `PHUMA/.player_cache/` |
| `PHUMA_G1_MODEL`、`PHUMA_H1_2_MODEL` | 指定对应机器人的 MJCF 文件 |
| `PHUMA_DEX3_MODEL` | 指向带双手的 `g1_29dof_with_hand.xml`，需要同时保留它引用的 STL 网格 |

播放器优先使用本地模型。未找到全身模型时，会尝试从 [PHUMA 的固定版本](https://github.com/DAVIAN-Robotics/PHUMA/tree/2faf15b52a3498bfcc3352ecb443dc0b5cd642ac/asset/humanoid_model) 获取模型文件并缓存。双手热图使用本地带手模型，默认在本地 G1 模型同目录查找。离线运行前请先确认模型可用。

## 触觉热图的读法

- 双手默认展开，显示指尖、指腹、掌心和各区域的峰值。按住鼠标拖动旋转，勾选 **跟随实测手势** 可根据 [Humanoid Everyday 关节顺序](https://github.com/physical-superintelligence-lab/Humanoid-Everyday#readme) 回放手势。弯曲时被遮挡的点仍会投影到画面上。
- 蓝到红表示压力读数相对该点基线的正增量，灰点表示缺测。基线为该点本段有效读数的第 10 百分位。双手共用整段固定的平方根色标。单位为原始计数，未经牛顿标定。
- 悬停单点可查看硬件位置、来源 ID、列下标、原值和基线。拖动下方左右手峰值曲线可与视频、全身动作同步定位。
- 参考 [Dex3-1 规格](https://www.unitree.com/cn/Dex3-1/) 及 [左手](https://doc-cdn.unitree.com/static/2024/12/25/82cc7af5d0e64162bb0a5c078f87a256_7680x4320.png)、[右手](https://doc-cdn.unitree.com/static/2024/12/25/64b093c7752344e7a8567524fc0c69cd_7680x4320.png) 布点图，每手近似标出 33 个位置。部分记录的触觉字段开头与里程计重合，播放器按 13 个数的偏移推算通道映射并在窗口标注。有效点数依实际数据而定。位置未经逐点实物标定，无法识别排列时请查看原始字段。

## PHUMA 专用播放器

```bash
export VLA_DATA_ROOT=/path/to/datasets
./play.sh --robot g1 --paused
./play.sh --robot h1_2 --list --limit 10
./play.sh --data /path/to/extracted/data --robot g1
./play.sh --robot g1 --snapshot frame.png --frame 0
./play.sh --robot g1 --export motion.mp4
```

空格播放或暂停，左右键切换帧，鼠标拖动旋转，滚轮缩放。MP4 导出使用系统的 FFmpeg。回放使用 MuJoCo 正向运动学，不能用于判断控制策略的动态稳定性。

## 适配其他数据集

按需要保留的模态选择接入方式。仅有机器人轨迹时，可用 CSV 转换器或直接写 NumPy 文件。需要同步视频、深度或触觉时，建议将每条记录转换为一份 Parquet。三种方式都可使用现有播放器，无需修改界面。

### 1. 从 CSV 导入 G1 或 H1-2 轨迹

使用 [adapt_motion.py](adapt_motion.py)。CSV 第一行提供列名，每一行是一帧。列顺序任意，多余列会忽略。输入应当等间隔采样，按实际采样率设置 `--fps`。

| 列名 | 含义 |
| --- | --- |
| `x,y,z` | 基座在世界坐标系的位置，单位为米，Z 轴向上 |
| `qx,qy,qz,qw` | 基座四元数，静止且无旋转时为 `0,0,0,1` |
| 各个关节的名称 | G1 共 29 列，H1-2 共 27 列。使用 MJCF 中的完整关节名，默认单位为弧度 |

打印所需的 CSV 表头，再将自有文件中的列名映射到这些名称。也可以打开快速开始生成的 `demo.csv` 查看格式。

```bash
python3 -c 'from adapt_motion import BASE, JOINTS; print(",".join(BASE + JOINTS["g1"]))'
python3 adapt_motion.py /path/to/walk.csv --robot g1 --fps 60 --output /tmp/my-motions
./play.sh --data /tmp/my-motions --robot g1 --clip walk --paused
```

若源文件的角度单位为度，转换时追加 `--degrees`。H1-2 的转换和播放均使用 `--robot h1_2`。转换器按名称重排各列，输出到 `<output>/<robot>/custom/<文件名>.npy`，拒绝覆盖同名文件。时间戳不均匀时请先重采样，姿态应使用四元数球面插值。

### 2. 从 HDF5、NPZ 或自定义加载器写出 NumPy 字典

先用原数据集的读取器得到下表中的数组，再按 [player.py](player.py) 的 `JOINTS[robot]` 顺序重排关节。以下形状中 `T` 是帧数，`J` 是机器人关节数。

| 字段 | 形状 | 约定 |
| --- | --- | --- |
| `root_trans` | `(T, 3)` | XYZ，米 |
| `root_ori` | `(T, 4)` | XYZW，若源数据为 WXYZ，使用 `quat[:, [1, 2, 3, 0]]` |
| `dof_pos` | `(T, J)` | 关节位置，弧度 |
| `fps` | 标量 | 有限的正数，单位为 Hz |

下例假设读取器已提供位置、四元数和带关节名的角度矩阵。

```python
from pathlib import Path
import numpy as np
from player import JOINTS

def export_motion(path, robot, xyz, quat_xyzw, angles_rad, names, fps):
    order = [list(names).index(joint) for joint in JOINTS[robot]]
    target = Path(path) / robot / "custom" / "take.npy"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        np.save(stream, dict(root_trans=np.asarray(xyz), root_ori=np.asarray(quat_xyzw),
                             dof_pos=np.asarray(angles_rad)[:, order], fps=float(fps)))
```

把 `path` 传给 `./play.sh --data`。如果原始数据只有人体关键点或末端位姿，需先经过动作重定向或逆运动学求出目标机器人的关节角。

### 3. 将多模态记录接入审核台

按上面的目录结构，在独立的数据根目录创建 `humanoid-everyday-partial/data/chunk-000/episode_000001.parquet`。每行对应一帧，列名包含字面上的点号。下表给出 [Episode](review_data.py) 读取的主要字段。向量或矩阵可以用 PyArrow 的普通嵌套列表表示。

| Parquet 列名 | 单帧内容 |
| --- | --- |
| `timestamp` | 秒。正时间差的中位数决定回放帧率，缺省为 30 Hz |
| `observation.leg_joints` | G1 前 15 个关节或 H1-2 前 13 个关节，包括腰部 |
| `observation.arm_joints` | 左右臂共 14 个关节，弧度。与上一行拼接后应对应机器人关节顺序 |
| `observation.odometry.position`、`observation.odometry.quat` | 可选的基座 XYZ 和 **WXYZ** 四元数。缺失时使用固定基座 |
| `observation.hand_joints` | 可选的双手角度。Dex3-1 先左后右，每手依次为拇指 3、中指 2、食指 2 个关节 |
| `observation.depth.egocentric`、`observation.lidar` | 可选的二维深度数组和每行一个 XYZ 点的点云 |
| `observation.tactile.sensor_id`、`observation.tactile.values` | 一维阵列编号及与之逐行匹配的读数矩阵 |

以下代码将快速开始生成的可信 G1 动作转换为最小 Parquet 样例，演示不依赖原始分类索引的多模态入口。在同一终端运行。

```bash
python3 - "$demo" <<'PY'
from pathlib import Path
import sys
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

root = Path(sys.argv[1])
item = np.load(root / "motions/g1/custom/demo.npy", allow_pickle=True).item()
q = item["dof_pos"]
table = pa.table({
    "timestamp": np.arange(len(q)) / item["fps"],
    "observation.leg_joints": q[:, :15].tolist(),
    "observation.arm_joints": q[:, 15:].tolist(),
    "observation.odometry.position": item["root_trans"].tolist(),
    "observation.odometry.quat": item["root_ori"][:, [3, 0, 1, 2]].tolist(),
})
out = root / "humanoid-everyday-partial/data/chunk-000/episode_000001.parquet"
out.parent.mkdir(parents=True, exist_ok=True)
pq.write_table(table, out)
PY
./play.sh --data-root "$demo"
```

配套 RGB 视频放到同一数据根目录的 `humanoid-everyday-partial/videos/chunk-000/egocentric/episode_000001.mp4`。播放器按动作帧号和视频帧率换算时间。请预先对齐起始时刻，并将不均匀时间轴重采样。

Dex3-1 标准直连格式使用左手 ID 1–9、右手 ID 10–18。每手按拇指指腹、拇指指尖、中指指腹、中指指尖、食指指腹、食指指尖、三组掌心排列。指腹和掌心按硬件槽位 `0,2,9,11` 取四个数，指尖按 `3,6,8` 取三个数并在末尾补 NaN。请使用设备原始读数，先核对 [review_tactile.py](review_tactile.py) 中的 `MIN_PRESSURE`、`SLOTS` 和通道识别逻辑。部分旧记录的偏移校正针对其特定导出排列，不应手动套用到新数据。

### 4. 扩展到新机器人或新传感器

1. 新机器人需提供带一个自由根关节的 MJCF，将关节名称顺序加入 [player.py](player.py) 的 `JOINTS`，更新命令行与界面的机器人选项，并用 `--model` 指定 XML。用 `RobotScene.pose` 验证关节地址、转轴、正方向和零位。
2. 新手型需同时调整 [review_tactile.py](review_tactile.py) 的测点布局、有效范围和基线，以及 [review_hand.py](review_hand.py) 的网格、局部坐标和关节映射。现有热图固定为两只 Dex3-1，每手 33 点。更换手型时还需修改分区边界与点数。
3. 新增独立数据源时，在 [viewer_paths.py](viewer_paths.py) 注册目录检测，在 [review_data.py](review_data.py) 实现逐帧读取，在 [review.py](review.py) 连接数据集切换、扫描、加载和绘制。分类和真实文件移动还需分别适配 `review_catalog.py` 与 `review_move.py`。建议先在副本中测试。
4. 检查静止帧、单关节动作、首末帧和已知接触点，再验证缺测帧、两手方向及视频同步。可参考 [转换器测试](test_adapt_motion.py) 和 [触觉测试](test_review_tactile.py)。

## 数据整理和测试

请仅打开可信来源的数据，PHUMA 的 NumPy 字典需要反序列化。**文件夹管理** 中确认移动会改变源文件或重写归档，请先保留备份。整理 ZIP 和 TAR.GZ 分别需要系统的 `zip` 和 `pigz`。BONES-SEED 的全量索引构建脚本另需 `rapidgzip`，普通播放可按需建立索引。

已有 `统一分类/归档/总索引.sqlite` 时可按质量和层级筛选并复审，结果保存在本地 `统一分类/人工终审.sqlite`。补录下载依赖原工作区的可选分类工具。没有分类索引时仍可直接播放和按关键词筛选。

```bash
python -m unittest discover -s . -p 'test*.py' -v
```

默认测试使用合成数据。缺少相应文件时会跳过可选的本地数据和模型测试。设置 `VLA_DATA_ROOT` 可测试本地 PHUMA 归档，设置 `VLA_TEST_EPISODE` 指向含有效触觉的 Parquet 文件可核对峰值和原始列。
