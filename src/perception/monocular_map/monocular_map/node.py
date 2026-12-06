import time

import cv2
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

from .pipeline import GroundProjector, TEAM_COLORS, VehicleDetector, draw_markers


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
            "map_file": "config/RM2027_map.png",
            "intrinsics_file": "config/camera_params.yaml",
            "extrinsics_file": "config/out_matrix.yaml",
            "enable_map_projection": False,
            "ground_z_m": 0.0,
            "car_input_size": 1280,
            "car_confidence": 0.65,
            "armor_confidence": 0.40,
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
        self.map_base = cv2.imread(param("map_file"), cv2.IMREAD_COLOR)
        if self.map_base is None:
            raise ValueError(f"Cannot read map: {param('map_file')}")
        self.map_base = _resize_width(self.map_base, 1400)
        self.projector = None
        self.projection_status = "Map projection disabled (enable after RM2027 calibration)"
        if param("enable_map_projection"):
            try:
                self.projector = GroundProjector.load(param("intrinsics_file"),
                                                      param("extrinsics_file"),
                                                      param("ground_z_m"))
            except (OSError, ValueError, cv2.error, SystemError) as error:
                self.projection_status = "Map projection unavailable: invalid calibration"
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
            return VehicleDetector(param("car_model"), param("armor_model"), param("car_input_size"),
                                   param("car_confidence"), param("armor_confidence"), selected,
                                   param("cpu_threads"))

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
        msg.header.frame_id = "rm2027_map"
        self.map_pub.publish(msg)

    def on_image(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            vehicles = self.detector.detect(frame)
            height, width = frame.shape[:2]
            canvas = self.map_base.copy()
            status = self.projection_status
            if self.projector is not None:
                if self.projector.image_size == (width, height):
                    counts = draw_markers(canvas, vehicles, self.projector, self.own_team,
                                          frame.shape)
                    status = f"RM2027 | red: {counts['red']} | blue: {counts['blue']}"
                else:
                    expected = " x ".join(map(str, self.projector.image_size))
                    status = f"Projection disabled: stream {width} x {height}, calibrated {expected}"
                    self.get_logger().error(status, throttle_duration_sec=5.0)
            self._publish_map(canvas, status, msg.header.stamp)

            if self.camera_pub.get_subscription_count() > 0:
                preview = _resize_width(frame, 1280).copy()
                sx, sy = preview.shape[1] / width, preview.shape[0] / height
                for vehicle in vehicles:
                    b = vehicle.box
                    p1 = (round(b.x1 * sx), round(b.y1 * sy))
                    p2 = (round(b.x2 * sx), round(b.y2 * sy))
                    color = TEAM_COLORS[vehicle.team]
                    cv2.rectangle(preview, p1, p2, color, 2)
                    cv2.putText(preview, f"{vehicle.team} {b.score:.2f}", (p1[0], max(24, p1[1] - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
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
