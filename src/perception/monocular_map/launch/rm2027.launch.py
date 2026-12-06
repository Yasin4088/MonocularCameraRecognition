import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    root = LaunchConfiguration("project_dir")
    camera_topic = LaunchConfiguration("image_topic")
    camera_params = PathJoinSubstitution(
        [FindPackageShare("hik_camera_ros2_driver"), "config", "camera_params_monocular.yaml"]
    )

    def file(argument, *parts):
        return DeclareLaunchArgument(argument, default_value=PathJoinSubstitution([root, *parts]))

    return LaunchDescription([
        DeclareLaunchArgument("project_dir", default_value=os.getcwd()),
        DeclareLaunchArgument("start_camera", default_value="true",
                              description="Start one Hikrobot camera; false for ROS bag/existing camera."),
        DeclareLaunchArgument("camera_params", default_value=camera_params),
        DeclareLaunchArgument("image_topic", default_value="/monocular/image"),
        DeclareLaunchArgument("team_color", default_value="both", choices=["red", "blue", "both"],
                              description="Own team for ALLY/ENEMY labels; both shows just RED/BLUE."),
        DeclareLaunchArgument("device", default_value="auto", choices=["auto", "cpu", "cuda"]),
        DeclareLaunchArgument("enable_map_projection", default_value="false",
                              description="Enable after validating RM2027 extrinsics."),
        DeclareLaunchArgument("ground_z_m", default_value="0.0"),
        DeclareLaunchArgument("car_input_size", default_value="1280"),
        DeclareLaunchArgument("car_confidence", default_value="0.65"),
        DeclareLaunchArgument("armor_confidence", default_value="0.40"),
        DeclareLaunchArgument("cpu_threads", default_value="4"),
        file("map_file", "config", "RM2027_map.png"),
        file("intrinsics_file", "config", "camera_params.yaml"),
        file("extrinsics_file", "config", "out_matrix.yaml"),
        file("car_model", "model", "ONNX", "RM2025.onnx"),
        file("armor_model", "model", "ONNX", "armor_yolo.onnx"),
        Node(
            package="hik_camera_ros2_driver",
            executable="hik_camera_ros2_driver_node",
            name="hik_camera_ros2_driver",
            output="screen",
            condition=IfCondition(LaunchConfiguration("start_camera")),
            parameters=[LaunchConfiguration("camera_params"), {
                "camera_topic": ParameterValue(camera_topic, value_type=str),
            }],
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
                "ground_z_m": ParameterValue(LaunchConfiguration("ground_z_m"), value_type=float),
                "car_input_size": ParameterValue(LaunchConfiguration("car_input_size"), value_type=int),
                "car_confidence": ParameterValue(LaunchConfiguration("car_confidence"), value_type=float),
                "armor_confidence": ParameterValue(LaunchConfiguration("armor_confidence"), value_type=float),
                "cpu_threads": ParameterValue(LaunchConfiguration("cpu_threads"), value_type=int),
                "map_file": LaunchConfiguration("map_file"),
                "intrinsics_file": LaunchConfiguration("intrinsics_file"),
                "extrinsics_file": LaunchConfiguration("extrinsics_file"),
                "car_model": LaunchConfiguration("car_model"),
                "armor_model": LaunchConfiguration("armor_model"),
            }],
        ),
    ])
