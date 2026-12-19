# MonocularCameraRecognition

运行流程：

1. 从海康相机、已有 ROS 2 图像话题或 rosbag 获取图像。
2. 依次用 `RM2025.onnx` 找车、`armor_yolo.onnx` 找装甲板、`classify.onnx` 细分装甲类别；根据装甲区域颜色判断红蓝。
3. 启用地图投影后，用车框底边中心近似接地点，将该像素对应的视线与地平面求交，得到场地坐标 `(X, Y)`。
4. 发布识别画面和本地地图，供 `rqt_image_view` 查看。

### 场地与标定

1. 划定矩形区域，实测宽、高（米）。以底图右下角对应的场地角点为原点：`+X` 沿地面朝底图上方，`+Y` 沿地面向左，`+Z` 竖直向上，构成右手系。当地图地面为 `Z=0` 时，相机中心的 `Z` 大于零。
2. 固定相机，用[相机标定仓库](https://github.com/Yasin4088/Hikcamera_calibration.git)获取内参和外参，分别更新上述两个文件。

## 编译

编译使用 ROS 2 Humble 和海康 MVS SDK，推理使用 ONNX Runtime。

```bash
cd /home/robot/MonocularCameraRecognition
source /opt/ros/humble/setup.bash
colcon build --symlink-install
```

## 运行

在每个新终端先加载环境：

```bash
cd /home/robot/MonocularCameraRecognition
source /opt/ros/humble/setup.bash
source install/setup.bash
```

### 地图定位

将 `region_width_m` 换成底图水平宽度（沿世界 `+Y`），将 `region_height_m` 换成底图竖直高度（沿世界 `+X`），单位均为米：

```bash
ros2 launch monocular_map rm2027.launch.py device:=auto \
  enable_map_projection:=true region_width_m:=8.0 region_height_m:=5.0 \
  extrinsics_file:="$PWD/config/out_matrix.yaml"
```

使用自定义底图时追加 `map_file:=/path/to/demo_map.png`。用 `ros2 launch monocular_map rm2027.launch.py --show-args` 可查看所有参数。

## 查看结果

另开终端执行：

```bash
ros2 run rqt_image_view rqt_image_view
```

## 录制与回放

实时运行时，用脚本录制 `/monocular/image` 和 `/monocular/camera_info`，按 `Ctrl+C` 停止：

```bash
cd /home/robot/MonocularCameraRecognition
python3 scripts/record_bag.py lab_run01
```

脚本优先写入已挂载、可写的外置硬盘的 `bags/` 目录;没有挂载外置硬盘时，写入项目根目录的 `bags/`。如果外置盘已挂载但不能写入，脚本会报错，不会改写到系统盘。

回放前先停止实时启动的节点，再用 `start_camera:=false` 启动识别，避免打开相机：

```bash
cd /home/robot/MonocularCameraRecognition
ros2 launch monocular_map rm2027.launch.py start_camera:=false
```
回放时使用脚本打印的包目录，并限制预读队列以减少内存占用：

```bash
cd /home/robot/MonocularCameraRecognition
ros2 bag play "/media/robot/硬盘/bags/lab_run01" --read-ahead-queue-size 20
```

另开终端执行：

```bash
ros2 run rqt_image_view rqt_image_view
```