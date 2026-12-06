import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

from .pipeline import (
    DemoRegion, GroundProjector, VehicleDetector, draw_camera_detections, draw_markers,
    locate_vehicles,
)


def _resize_width(image, width):
    if image.shape[1] <= width:
        return image
    height = max(1, round(image.shape[0] * width / image.shape[1]))
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def _status(image, text):
    cv2.putText(image, text, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(image, text, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1,
                cv2.LINE_AA)


class MonocularMapNode(Node):
    def __init__(self):
        super().__init__("monocular_map")
        defaults = {
            "image_topic": "/monocular/image",
            "team_color": "both",
            "device": "auto",
            "car_model": "model/ONNX/RM2025.onnx",
            "armor_model": "model/ONNX/armor_yolo.onnx",
            "class_model": "model/ONNX/classify.onnx",
            "map_file": "",
            "region_width_m": 0.0,
            "region_height_m": 0.0,
            "intrinsics_file": "config/camera_params.yaml",
            "extrinsics_file": "",
            "extrinsics_frame": "bottom_right",
            "enable_map_projection": False,
            "ground_z_m": 0.0,
            "car_input_size": 1280,
            "car_confidence": 0.65,
            "armor_confidence": 0.40,
            "class_confidence": 0.65,
            "cpu_threads": 4,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

        def param(name):
            return self.get_parameter(name).value

        self.own_team = param("team_color").lower()
        if self.own_team not in ("both", "red", "blue"):
            raise ValueError("team_color must be red, blue, or both")
        self.bridge = CvBridge()
        region_size = (param("region_width_m"), param("region_height_m"))
        self.region = DemoRegion(*region_size) if region_size != (0.0, 0.0) else None
        map_file = param("map_file")
        if map_file:
            map_image = cv2.imread(map_file, cv2.IMREAD_COLOR)
            if map_image is None or min(map_image.shape[:2]) < 2:
                raise ValueError(f"Cannot read a usable map image: {map_file}")
            self.map_base = _resize_width(map_image, 1400)
        elif self.region is not None:
            self.map_base = self.region.blank_map()
        else:
            self.map_base = np.full((480, 640, 3), 32, dtype=np.uint8)

        self.projector = None
        self.projection_status = "Camera preview only (map projection disabled)"
        if param("enable_map_projection"):
            try:
                extrinsics = param("extrinsics_file")
                if self.region is None or not extrinsics:
                    raise ValueError("Set region_width_m, region_height_m and extrinsics_file")
                frame = param("extrinsics_frame")
                if frame not in ("bottom_right", "bottom_left"):
                    raise ValueError("extrinsics_frame must be bottom_right or bottom_left")
                self.projector = GroundProjector.load(
                    param("intrinsics_file"), extrinsics, param("ground_z_m"),
                    legacy_region_width_m=self.region.width_m if frame == "bottom_left" else None,
                )
            except (OSError, ValueError, cv2.error, SystemError) as error:
                self.projection_status = "Map projection unavailable: check region and calibration"
                self.get_logger().error(f"{self.projection_status}: {error}")
        else:
            self.get_logger().info(self.projection_status)
        self._load_detector(param)

        sensor_qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                                reliability=ReliabilityPolicy.BEST_EFFORT)
        self.map_pub = self.create_publisher(Image, "/monocular/map_view", 1)
        self.camera_pub = self.create_publisher(Image, "/monocular/camera_view", 1)
        self.subscription = self.create_subscription(Image, param("image_topic"), self.on_image,
                                                     sensor_qos)
        self.last_frame_at = None
        self.create_timer(1.0, self.on_idle)
        self.get_logger().info(f"Listening on {param('image_topic')}; team_color={self.own_team}")

    def _load_detector(self, param):
        import onnxruntime as ort

        device = param("device").lower()
        if device not in ("auto", "cpu", "cuda"):
            raise ValueError("device must be auto, cpu, or cuda")
        available = ort.get_available_providers()
        cuda_available = "CUDAExecutionProvider" in available
        if device == "cuda" and not cuda_available:
            raise RuntimeError("CUDAExecutionProvider unavailable; use device:=cpu or install ORT GPU")
        cpu = ["CPUExecutionProvider"]
        providers = ["CUDAExecutionProvider", *cpu] if device != "cpu" and cuda_available else cpu

        def detector(selected):
            return VehicleDetector(param("car_model"), param("armor_model"), param("class_model"),
                                   param("car_input_size"), param("car_confidence"),
                                   param("armor_confidence"), param("class_confidence"),
                                   selected, param("cpu_threads"))

        try:
            preload = getattr(ort, "preload_dlls", None)
            if providers != cpu and preload is not None:
                # The CUDA/cuDNN wheels may be installed without their libraries on LD_LIBRARY_PATH.
                preload(directory="")
            self.detector = detector(providers)
        except Exception as error:
            if device != "auto" or providers == cpu:
                raise
            self.get_logger().warn(f"CUDA initialization failed; falling back to CPU: {error}")
            self.detector = detector(cpu)
            providers = cpu
        self.get_logger().info(f"ONNX Runtime inference: {providers[0]}")

    def on_idle(self):
        if self.last_frame_at is None or time.monotonic() - self.last_frame_at > 2.0:
            self._publish_map(self.map_base.copy(), "Waiting for camera frames")

    def _publish_map(self, canvas, status, stamp=None):
        _status(canvas, status)
        msg = self.bridge.cv2_to_imgmsg(canvas, encoding="bgr8")
        msg.header.stamp = self.get_clock().now().to_msg() if stamp is None else stamp
        msg.header.frame_id = "demo_map"
        self.map_pub.publish(msg)

    def on_image(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            vehicles = self.detector.detect(frame)
            height, width = frame.shape[:2]
            canvas = self.map_base.copy()
            status = self.projection_status
            projector = self.projector
            if projector is not None and projector.image_size != (width, height):
                expected = " x ".join(map(str, projector.image_size))
                status = f"Projection disabled: stream {width} x {height}, calibrated {expected}"
                self.get_logger().error(status, throttle_duration_sec=5.0)
                projector = None
            positions = locate_vehicles(vehicles, frame.shape, projector)
            if projector is not None:
                counts = draw_markers(canvas, positions, self.own_team, self.region)
                status = (f"Demo | red: {counts['red']} | blue: {counts['blue']} "
                          f"| unknown: {counts['unknown']}")
            self._publish_map(canvas, status, msg.header.stamp)

            if self.camera_pub.get_subscription_count() > 0:
                preview = _resize_width(frame, 1280).copy()
                draw_camera_detections(preview, positions, frame.shape, self.own_team)
                _status(preview, f"{width} x {height} | vehicles: {len(vehicles)}")
                output = self.bridge.cv2_to_imgmsg(preview, encoding="bgr8")
                output.header = msg.header
                self.camera_pub.publish(output)
            self.last_frame_at = time.monotonic()
        except (CvBridgeError, cv2.error, ValueError, RuntimeError) as error:
            self.get_logger().error(f"Could not process camera frame: {error}",
                                    throttle_duration_sec=5.0)


def main():
    rclpy.init()
    node = None
    try:
        node = MonocularMapNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
