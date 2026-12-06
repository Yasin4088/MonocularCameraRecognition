# MonocularCameraRecognition

用于 RoboMaster 雷达完整形态功能展示中的[模拟雷达识别](docs/功能展示细则.png)：在队伍自定的调试场地区域内，检测移动、旋转的机器人并在区域地图上标出位置。


## 编译与 GPU 相机预览

```bash
source /opt/ros/humble/setup.bash
colcon --log-base log/demo build --build-base build/demo --install-base install/demo --symlink-install
source install/demo/setup.bash
ros2 launch monocular_map rm2027.launch.py device:=cuda team_color:=red
```
另开终端，从同一目录加载环境并打开查看器：

```bash
source /opt/ros/humble/setup.bash
source install/demo/setup.bash
ros2 run rqt_image_view rqt_image_view
```

在 `/monocular/camera_view` 查看检测框、类别、阵营和框底部的定位采样点。完成下面的标定并启用投影后，相机图像会标上有效的 `(X, Y) m`，`/monocular/map_view` 则显示区域内的位置点。
默认的原始图像和相机信息话题分别为 `/monocular/image` 和 `/monocular/camera_info`。
已有驱动或用 rosbag 回放时，追加`start_camera:=false image_topic:=/相机图像话题`，避免重复打开同一台相机。
回放使用不同标定时，用 `intrinsics_file` 指向对应的内参文件。
可用 `ros2 launch monocular_map rm2027.launch.py --show-args` 查看模型路径、检测阈值及其他参数。

## 调试场地定位展示

1. 在调试场地划定矩形区域，量出两条边，单位用米。以底图右下角为 `(0, 0)`，向左为 `+X`，向上为 `+Y`。左下角为 `(区宽, 0)`，右上角为 `(0, 区高)`。

2. 固定相机，用[相机标定仓库](https://github.com/Yasin4088/Hikcamera_calibration.git)标定相机内参与外参，写入`config/camera_params.yaml`与`config/out_matrix.yaml`。

```bash
ros2 launch monocular_map rm2027.launch.py device:=cuda \
  enable_map_projection:=true region_width_m:=8.0 region_height_m:=5.0 \
  extrinsics_file:=/path/to/demo_extrinsics.yaml
```

不传 `map_file` 会按区域比例生成底图；传 `map_file:=/path/to/demo_map.png` 可使用自己的俯视图，图像四边应与区域四边对齐，不留边、不镜像。没有有效标定或图像分辨率不匹配时，仍可预览检测，但不绘制位置；超出区域的点也不上图。

演示前，用未参与标定的实测点检查地图轴向和定位误差，再用实际的步兵、重装和哨兵做移动与旋转回放或现场走测。位置用检测框底部采样点与地平面求交估计；遮挡或检测框变化会带来误差。

## 录制与回放

录制新包和回放旧包的示例（回放时先停掉实时驱动）：

```bash
ros2 bag record -o lab_run01 /monocular/image /monocular/camera_info
ros2 bag play old_bag --remap /camera1/image:=/monocular/image /camera1/camera_info:=/monocular/camera_info
```

## 验证

```bash
colcon --log-base log/demo test --build-base build/demo --install-base install/demo --packages-select monocular_map
colcon test-result --test-result-base build/demo/monocular_map --verbose
```