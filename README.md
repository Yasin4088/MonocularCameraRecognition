# MonocularCameraRecognition

## 项目结构

`src/` 按职责归类，每个 ROS 2 包仍有自己的 `package.xml` 和构建入口：

- [`src/drivers/`](src/drivers/)：海康相机驱动 `hik_camera_ros2_driver`，设备参数、相机标定和驱动启动文件随包存放。
- [`src/interfaces/`](src/interfaces/)：`camera_interface`、`gimbal_interface`、`vision_interface`，集中存放 ROS 消息和服务定义。
- [`src/perception/`](src/perception/)：当前 RM2027 单目识别、地图显示及其启动和测试，入口是 `monocular_map`。
- [`src/legacy/`](src/legacy/)：旧版 C++ 视觉包 `monocular_vision`，仍可被 `colcon` 发现，但不属于 `monocular_map` 的构建依赖。

运行配置和地图资源仍在仓库根目录的 [`config/`](config/)，模型文件仍在 [`model/`](model/)；默认启动路径不变。
分包方式参考 [Nav2](https://github.com/ros-navigation/navigation2) 和
[RealSense ROS](https://github.com/realsenseai/realsense-ros)。

## 编译与 GPU 相机预览

如果此前用旧目录编译过，请在未加载旧 `install/setup.bash` 的终端中，
将原有 `build/` 和 `install/` 改名备份后重新构建；CMake 缓存和符号链接会引用旧源码路径。

连接一台海康 USB 相机。驱动使用 `camera_params_monocular.yaml`，默认 `device_index: 0`、BayerRG8、
自由运行、10 Hz。从仓库根目录执行：

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-up-to monocular_map
source install/setup.bash
ros2 launch monocular_map rm2027.launch.py device:=cuda team_color:=red
```

`team_color` 指**己方**：填 `red` 或 `blue` 就会区分己方和对方；默认 `both` 只显示红蓝标签。
三种设置都显示双方。

另开终端，从同一目录加载环境并打开查看器：

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 run rqt_image_view rqt_image_view
```

在下拉框选择 `/monocular/camera_view` 看识别框和红蓝判断，选择 `/monocular/map_view` 看地图。
默认的原始图像和相机信息话题分别为 `/monocular/image` 和 `/monocular/camera_info`。
已有驱动或用 rosbag 回放时，追加
`start_camera:=false image_topic:=/相机图像话题`，避免重复打开同一台相机。
可用 `ros2 launch monocular_map rm2027.launch.py --show-args` 查看模型路径、检测阈值及其他参数。

录制新包和回放旧包的示例（回放时先停掉实时驱动）：

```bash
ros2 bag record -o lab_run01 /monocular/image /monocular/camera_info
ros2 bag play old_bag --remap /camera1/image:=/monocular/image /camera1/camera_info:=/monocular/camera_info
```

## 验证

```bash
colcon test --packages-select monocular_map
colcon test-result --test-result-base build/monocular_map --verbose
```