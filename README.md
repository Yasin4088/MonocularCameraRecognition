# 单目相机识别模块

## 目录结构

```text
MonocularCameraRecognition/
├── src/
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
+
2. 加载环境：

   ```bash
   source install/setup.bash
   ```

3. 启动视觉相关节点

视觉 launch 文件位于 `src/tdt_vision/launch/`，按需运行对应 launch。