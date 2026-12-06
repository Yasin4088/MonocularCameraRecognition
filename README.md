# 单目相机识别模块

## 目录结构

```text
MonocularCameraRecognition/
├── src/
│   ├── hik_camera_ros2_driver/   # 海康相机驱动
│   ├── tdt_vision/
│   └── interface/
│       ├── camera_interface/
│       ├── vision_interface/
│       └── gimbal_interface/
├── config/
└── model/
```

## 编译与开发

1. 编译工作区

   ```bash
   cd /home/robot/MonocularCameraRecognition
   colcon build --symlink-install
   ```

2. 加载环境：

   ```bash
   source install/setup.bash
   ```

3. 启动视觉相关节点

视觉 launch 文件位于 `src/tdt_vision/launch/`，按需运行对应 launch。

## 相机外参

外参在独立的标定程序中计算。本项目只读取 `config/out_matrix.yaml`，不会重新标定或覆盖该文件。

完成标定后，手动更新 `world_rvec`（旋转向量）和 `world_tvec`（平移向量）的 `data`，
保留两个 `3 × 1` 双精度矩阵的结构。这两个向量表示从场地坐标系到相机坐标系的变换。
从项目根目录启动视觉节点；文件修改后，重启视觉节点载入新外参。

## 海康相机驱动

- MVS SDK 路径使用 `/opt/MVS`
- 驱动包：`src/hik_camera_ros2_driver`
- 对接视觉链路参数：`src/hik_camera_ros2_driver/config/camera_params_tdt.yaml`

启动海康相机（输出到 `camera1/image`）：

```bash
cd /home/robot/MonocularCameraRecognition
source install/setup.bash
ros2 launch hik_camera_ros2_driver hik_camera_launch.py \
  params_file:=/home/robot/MonocularCameraRecognition/src/hik_camera_ros2_driver/config/camera_params_tdt.yaml
```

## 依赖状态说明

- 当前工作区不包含 TensorRT 本地依赖，`tdt_vision` 的 TensorRT 检测模块默认关闭（`ENABLE_TRT_DETECT=OFF`）。