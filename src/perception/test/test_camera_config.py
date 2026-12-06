import importlib.util
from pathlib import Path

import cv2
import pytest
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch_ros.utilities import evaluate_parameters, normalize_parameters


PACKAGE_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = PACKAGE_DIR.parents[1]


@pytest.fixture
def camera_launch(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "demo_launch", PACKAGE_DIR / "launch" / "rm2027.launch.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    description = module.generate_launch_description()
    monkeypatch.setattr(module, "Node", lambda **kwargs: kwargs)

    def run_camera_action(**overrides):
        context = LaunchContext()
        context.launch_configurations.update(project_dir=str(PROJECT_DIR), **overrides)
        for action in description.entities:
            if isinstance(action, DeclareLaunchArgument):
                action.execute(context)
        action, = [item for item in description.entities if isinstance(item, OpaqueFunction)]
        return context, action.visit(context)

    return run_camera_action


def test_default_config_shares_opencv_intrinsics_with_driver(camera_launch):
    context, [driver_node] = camera_launch(image_topic="/demo/input")
    camera_config = PROJECT_DIR / "config" / "camera_params.yaml"
    assert context.launch_configurations["camera_params"] == str(camera_config)
    assert context.launch_configurations["intrinsics_file"] == str(camera_config)
    driver_params, topic_override = evaluate_parameters(
        context, normalize_parameters(driver_node["parameters"])
    )
    assert "camera_info_url" not in driver_params
    assert driver_params["intrinsics_file"] == str(camera_config)
    assert type(driver_params["exposure_time"]) is int
    assert type(driver_params["acquisition_frame_rate"]) is float
    assert type(driver_params["use_sensor_data_qos"]) is bool
    assert topic_override["camera_topic"] == "/demo/input"

    storage = cv2.FileStorage(str(camera_config), cv2.FILE_STORAGE_READ)
    try:
        assert storage.getNode("camera_matrix").mat().shape == (3, 3)
        assert storage.getNode("dist_coeffs").mat().size >= 4
        assert storage.getNode("image_width").real() > 0
        assert storage.getNode("image_height").real() > 0
    finally:
        storage.release()


def test_intrinsics_override_also_applies_to_demo_driver(camera_launch, tmp_path):
    intrinsics = str(tmp_path / "custom_calibration.yaml")
    context, [driver_node] = camera_launch(intrinsics_file=intrinsics)
    driver_params, _ = evaluate_parameters(
        context, normalize_parameters(driver_node["parameters"])
    )
    assert driver_params["intrinsics_file"] == context.launch_configurations["intrinsics_file"]
    assert driver_params["intrinsics_file"] == intrinsics


def test_pasted_opencv_calibration_does_not_break_driver_launch(camera_launch, tmp_path):
    config = tmp_path / "camera_params.yaml"
    config.write_text(
        "%YAML:1.0\n---\n"
        "camera_matrix: !!opencv-matrix\n"
        "   rows: 3\n   cols: 3\n   dt: d\n"
        "   data: [800., 0., 640., 0., 800., 480., 0., 0., 1.]\n"
        "camera_driver:\n   camera_type: 1\n",
        encoding="utf-8",
    )

    context, [driver_node] = camera_launch(camera_params=str(config), intrinsics_file=str(config))
    driver_params, _ = evaluate_parameters(
        context, normalize_parameters(driver_node["parameters"])
    )
    assert driver_params["intrinsics_file"] == str(config)
    assert driver_params["camera_type"] == 1


def test_standalone_launch_reads_project_intrinsics(monkeypatch):
    driver_dir = PROJECT_DIR / "src" / "drivers" / "hik_camera_ros2_driver"
    spec = importlib.util.spec_from_file_location(
        "standalone_launch", driver_dir / "launch" / "hik_camera_launch.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.chdir(PROJECT_DIR)
    monkeypatch.setattr(module, "get_package_share_directory", lambda _: str(driver_dir))
    monkeypatch.setattr(module, "Node", lambda **kwargs: kwargs)

    context = LaunchContext()
    description = module.generate_launch_description()
    for action in description.entities:
        if isinstance(action, DeclareLaunchArgument):
            action.execute(context)
    driver_node = description.entities[-1]
    _, launch_params = evaluate_parameters(context, normalize_parameters(driver_node["parameters"]))
    assert launch_params["intrinsics_file"] == str(PROJECT_DIR / "config" / "camera_params.yaml")


def test_standalone_ros_parameter_override_does_not_change_default_intrinsics(camera_launch):
    standalone = (PROJECT_DIR / "src" / "drivers" / "hik_camera_ros2_driver" /
                  "config" / "camera_params.yaml")
    context, [driver_node] = camera_launch(camera_params=str(standalone))
    assert driver_node["parameters"][0] == str(standalone)
    assert "intrinsics_file" not in driver_node["parameters"][1]
    assert context.launch_configurations["intrinsics_file"] == str(
        PROJECT_DIR / "config" / "camera_params.yaml"
    )


def test_replay_does_not_load_camera_driver_config(camera_launch, tmp_path):
    _, actions = camera_launch(start_camera="false", camera_params=str(tmp_path / "missing.yaml"))
    assert actions is None
