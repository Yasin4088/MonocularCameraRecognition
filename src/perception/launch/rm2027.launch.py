"""Launch the local radar recognition demo (existing launch name retained)."""

import os
from pathlib import Path

import yaml

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


class _CameraConfigLoader(yaml.SafeLoader):
    pass


_CameraConfigLoader.add_constructor(
    "tag:yaml.org,2002:opencv-matrix", yaml.SafeLoader.construct_mapping
)


def _start_camera(context):
    path = LaunchConfiguration("camera_params").perform(context)
    text = Path(path).read_text(encoding="utf-8")
    # OpenCV writes "%YAML:1.0", which is not a standard YAML directive.
    if text.startswith("%YAML:1.0"):
        text = text.partition("\n")[2]
    config = yaml.load(text, Loader=_CameraConfigLoader)
    if not isinstance(config, dict):
        raise ValueError(f"{path}: expected a camera YAML mapping")

    if "camera_driver" in config:
        params = config["camera_driver"]
        if not isinstance(params, dict) or not params:
            raise ValueError(f"{path}: camera_driver must be a non-empty mapping")
        # Publish CameraInfo from the same calibration used for ground projection.
        params = {
            **params,
            "intrinsics_file": ParameterValue(LaunchConfiguration("intrinsics_file"), value_type=str),
        }
    else:
        # Preserve overrides that use a standalone ROS 2 parameter file.
        params = path

    return [Node(
        package="hik_camera_ros2_driver",
        executable="hik_camera_ros2_driver_node",
        name="hik_camera_ros2_driver",
        output="screen",
        parameters=[params, {
            "camera_topic": ParameterValue(LaunchConfiguration("image_topic"), value_type=str),
        }],
    )]


def generate_launch_description():
    root = LaunchConfiguration("project_dir")
    camera_topic = LaunchConfiguration("image_topic")
    camera_config = PathJoinSubstitution([root, "config", "camera_params.yaml"])

    def file(argument, *parts):
        return DeclareLaunchArgument(argument, default_value=PathJoinSubstitution([root, *parts]))

    return LaunchDescription([
        DeclareLaunchArgument("project_dir", default_value=os.getcwd()),
        DeclareLaunchArgument("start_camera", default_value="true",
                              description="Start one Hikrobot camera; false for ROS bag/existing camera."),
        DeclareLaunchArgument("camera_params", default_value=camera_config,
                              description="Camera YAML with camera_driver, or a ROS 2 params file."),
        DeclareLaunchArgument("image_topic", default_value="/monocular/image"),
        DeclareLaunchArgument("team_color", default_value="both", choices=["red", "blue", "both"],
                              description="Own team for ALLY/ENEMY labels; both shows just RED/BLUE."),
        DeclareLaunchArgument("device", default_value="auto", choices=["auto", "cpu", "cuda"]),
        DeclareLaunchArgument("enable_map_projection", default_value="false",
                              description="Enable with measured demo region size and local extrinsics."),
        DeclareLaunchArgument("region_width_m", default_value="0.0",
                              description="Measured horizontal map span along world +Y, in meters."),
        DeclareLaunchArgument("region_height_m", default_value="0.0",
                              description="Measured vertical map span along world +X, in meters."),
        DeclareLaunchArgument("map_file", default_value="",
                              description="Optional top-down map image; empty uses a generated map."),
        DeclareLaunchArgument("extrinsics_file", default_value="",
                              description="OpenCV world_rvec/world_tvec in the selected extrinsics_frame."),
        DeclareLaunchArgument("extrinsics_frame", default_value="bottom_right_z_up",
                              choices=["bottom_right_z_up", "bottom_right", "bottom_left"],
                              description="Calibration frame: bottom_right_z_up (X map up, Y left, Z up), "
                                          "bottom_right (X left, Y map up, Z down), or "
                                          "bottom_left (X right, Y map up, Z up)."),
        DeclareLaunchArgument("ground_z_m", default_value="0.0",
                              description="Ground plane Z in the extrinsics frame, in meters."),
        DeclareLaunchArgument("car_input_size", default_value="1280"),
        DeclareLaunchArgument("car_confidence", default_value="0.65"),
        DeclareLaunchArgument("armor_confidence", default_value="0.40"),
        DeclareLaunchArgument("class_confidence", default_value="0.65"),
        DeclareLaunchArgument("cpu_threads", default_value="4"),
        DeclareLaunchArgument("intrinsics_file", default_value=camera_config,
                              description="OpenCV intrinsics YAML for projection and the demo driver."),
        file("car_model", "model", "ONNX", "RM2025.onnx"),
        file("armor_model", "model", "ONNX", "armor_yolo.onnx"),
        file("class_model", "model", "ONNX", "classify.onnx"),
        OpaqueFunction(
            function=_start_camera,
            condition=IfCondition(LaunchConfiguration("start_camera")),
        ),
        Node(
            package="monocular_map",
            executable="monocular_map_node",
            name="monocular_map",
            output="screen",
            parameters=[{
                "image_topic": ParameterValue(camera_topic, value_type=str),
                "team_color": LaunchConfiguration("team_color"),
                "device": LaunchConfiguration("device"),
                "enable_map_projection": ParameterValue(LaunchConfiguration("enable_map_projection"),
                                                        value_type=bool),
                "region_width_m": ParameterValue(LaunchConfiguration("region_width_m"),
                                                 value_type=float),
                "region_height_m": ParameterValue(LaunchConfiguration("region_height_m"),
                                                  value_type=float),
                "ground_z_m": ParameterValue(LaunchConfiguration("ground_z_m"), value_type=float),
                "car_input_size": ParameterValue(LaunchConfiguration("car_input_size"), value_type=int),
                "car_confidence": ParameterValue(LaunchConfiguration("car_confidence"), value_type=float),
                "armor_confidence": ParameterValue(LaunchConfiguration("armor_confidence"), value_type=float),
                "class_confidence": ParameterValue(LaunchConfiguration("class_confidence"), value_type=float),
                "cpu_threads": ParameterValue(LaunchConfiguration("cpu_threads"), value_type=int),
                "map_file": ParameterValue(LaunchConfiguration("map_file"), value_type=str),
                "intrinsics_file": LaunchConfiguration("intrinsics_file"),
                "extrinsics_file": ParameterValue(LaunchConfiguration("extrinsics_file"), value_type=str),
                "extrinsics_frame": LaunchConfiguration("extrinsics_frame"),
                "car_model": LaunchConfiguration("car_model"),
                "armor_model": LaunchConfiguration("armor_model"),
                "class_model": LaunchConfiguration("class_model"),
            }],
        ),
    ])
