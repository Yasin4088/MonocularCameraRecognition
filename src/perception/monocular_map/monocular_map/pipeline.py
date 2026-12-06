"""ONNX vehicle/armor inference and passive RM2027 map projection."""

import math
from dataclasses import dataclass

import cv2
import numpy as np


TEAM_COLORS = {"red": (50, 50, 255), "blue": (255, 150, 30), "unknown": (180, 180, 180)}


@dataclass(frozen=True)
class Box:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float

    def crop(self, image):
        return image[self.y1:self.y2, self.x1:self.x2]

    def ground_sample(self, image_shape):
        height, width = image_shape[:2]
        # A clipped box does not give a reliable bottom-center contact point.
        if self.x1 <= 0 or self.x2 >= width or self.y2 >= height:
            return None
        return ((self.x1 + self.x2) / 2.0, float(self.y2))


@dataclass(frozen=True)
class Vehicle:
    box: Box
    team: str


def decode_boxes(output, image_shape, scale, pad, confidence, iou=0.45, limit=16):
    """Decode the exported one-class YOLO outputs [1, N, 5]."""
    if output.ndim != 3 or output.shape[0] != 1 or output.shape[2] != 5:
        raise ValueError(f"Expected a single-class YOLO tensor [1, N, 5], got {output.shape}")
    rows = output[0]
    rows = rows[np.isfinite(rows).all(axis=1) & (rows[:, 4] >= confidence)]
    if not len(rows):
        return []
    centers, sizes = rows[:, :2], rows[:, 2:4]
    height, width = image_shape[:2]
    image_size = [width, height]
    origin = np.asarray(pad)
    starts = np.floor(np.clip((centers - sizes / 2 - origin) / scale, 0, image_size))
    ends = np.ceil(np.clip((centers + sizes / 2 - origin) / scale, 0, image_size))
    boxes = []
    for (x1, y1), (x2, y2), score in zip(starts.astype(int), ends.astype(int), rows[:, 4]):
        if x2 > x1 and y2 > y1:
            boxes.append(Box(x1, y1, x2, y2, float(score)))
    if not boxes:
        return []
    rects = [(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1) for b in boxes]
    indices = cv2.dnn.NMSBoxes(rects, [b.score for b in boxes], confidence, iou)
    return [boxes[int(index)] for index in np.asarray(indices).ravel()[:limit]]


class Yolo:
    def __init__(self, path, size, confidence, providers, threads):
        import onnxruntime as ort

        if size < 32 or size % 32 or not 0 < confidence < 1:
            raise ValueError("YOLO input size must be divisible by 32 and 0 < confidence < 1")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
        if providers[0] not in self.session.get_providers():
            raise RuntimeError(f"ONNX Runtime could not initialize {providers[0]} for {path}")
        model_input = self.session.get_inputs()[0]
        model_output = self.session.get_outputs()[0]
        if len(model_input.shape) != 4 or model_input.shape[1] != 3 or model_output.shape[-1] != 5:
            raise ValueError(f"{path} is not a compatible single-class car/armor model")
        self.input_name = model_input.name
        self.size = size
        self.confidence = confidence

    def detect(self, image, limit=16):
        height, width = image.shape[:2]
        scale = min(self.size / width, self.size / height)
        w, h = max(1, round(width * scale)), max(1, round(height * scale))
        left, top = (self.size - w) // 2, (self.size - h) // 2
        prepared = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
        prepared[top:top + h, left:left + w] = cv2.resize(image, (w, h))
        blob = cv2.dnn.blobFromImage(prepared, 1.0 / 255.0, swapRB=True)
        result = self.session.run(None, {self.input_name: blob})[0]
        return decode_boxes(result, image.shape, (w / width, h / height), (left, top),
                            self.confidence, limit=limit)


def armor_team(bgr):
    """Classify illuminated red/blue pixels; abstain on weak or conflicting color."""
    if not bgr.size:
        return "unknown"
    hue, saturation, value = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))
    lit = (saturation >= 80) & (value >= 110)
    red = np.count_nonzero(lit & ((hue <= 12) | (hue >= 165)))
    blue = np.count_nonzero(lit & (hue >= 90) & (hue <= 135))
    if max(red, blue) < max(3, math.ceil(hue.size * 0.02)):
        return "unknown"
    if red > blue * 1.5:
        return "red"
    if blue > red * 1.5:
        return "blue"
    return "unknown"


class VehicleDetector:
    def __init__(self, car_model, armor_model, car_size, car_conf, armor_conf, providers, threads):
        self.cars = Yolo(car_model, car_size, car_conf, providers, threads)
        self.armor = Yolo(armor_model, 192, armor_conf, providers, threads)

    def detect(self, image):
        vehicles = []
        for box in self.cars.detect(image):
            crop = box.crop(image)
            colors = {armor_team(a.crop(crop)) for a in self.armor.detect(crop, limit=4)}
            colors.discard("unknown")
            vehicles.append(Vehicle(box, next(iter(colors)) if len(colors) == 1 else "unknown"))
        return vehicles


def _read_matrices(path, names, read_size=False):
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    try:
        if not fs.isOpened():
            raise ValueError(f"Could not open calibration: {path}")
        matrices = tuple(fs.getNode(name).mat() for name in names)
        if any(m is None or not np.isfinite(m).all() for m in matrices):
            raise ValueError(f"Missing or non-finite matrix in {path}: {', '.join(names)}")
        if read_size:
            size = tuple(fs.getNode(key).real() for key in ("image_width", "image_height"))
            if any(not math.isfinite(v) or v <= 0 or not float(v).is_integer() for v in size):
                raise ValueError(f"Set image_width and image_height to the calibrated resolution in {path}")
            return (*matrices, tuple(map(int, size)))
        return matrices
    finally:
        fs.release()


class GroundProjector:
    def __init__(self, camera_matrix, distortion, rvec, tvec, image_size, ground_z):
        if camera_matrix.shape != (3, 3) or min(camera_matrix[0, 0], camera_matrix[1, 1]) <= 0:
            raise ValueError("Invalid 3x3 camera_matrix")
        if distortion.size not in (4, 5, 8, 12, 14) or rvec.size != 3 or tvec.size != 3:
            raise ValueError("Invalid OpenCV distortion, rotation or translation vector")
        self.camera_matrix = camera_matrix.astype(np.float64)
        self.distortion = distortion.astype(np.float64)
        rotation, _ = cv2.Rodrigues(rvec.astype(np.float64).reshape(3, 1))
        self.camera_to_world = rotation.T
        self.center = -(self.camera_to_world @ tvec.ravel())
        self.image_size = image_size
        self.ground_z = ground_z
        if not math.isfinite(ground_z) or self.center[2] <= ground_z:
            raise ValueError(
                f"Camera center Z={self.center[2]:.3f} m is not above ground Z={ground_z:.3f} m; "
                "check the extrinsics and RM2027 world axes"
            )

    @classmethod
    def load(cls, intrinsics, extrinsics, ground_z=0.0):
        k, d, size = _read_matrices(intrinsics, ("camera_matrix", "dist_coeffs"), read_size=True)
        r, t = _read_matrices(extrinsics, ("world_rvec", "world_tvec"))
        return cls(k, d, r, t, size, ground_z)

    def project(self, uv):
        image_point = np.asarray(uv, dtype=np.float64).reshape(1, 1, 2)
        x, y = cv2.undistortPoints(image_point, self.camera_matrix, self.distortion)[0, 0]
        ray = self.camera_to_world @ [x, y, 1.0]
        if not np.isfinite(ray).all() or ray[2] >= -1e-8:
            return None
        world = self.center + ray * ((self.ground_z - self.center[2]) / ray[2])
        return tuple(world[:2]) if np.isfinite(world).all() else None


def map_pixel(xy, image_shape):
    """RM2027 nominal map: (0,0) bottom right, X left, Y up."""
    x, y = xy
    if not (0 <= x <= 28 and 0 <= y <= 15):
        return None
    height, width = image_shape[:2]
    return (round((1 - x / 28) * (width - 1)), round((1 - y / 15) * (height - 1)))


def draw_markers(canvas, vehicles, projector, own_team, camera_shape):
    """Draw both teams with valid ground positions. The own-team setting only labels roles."""
    counts = {"red": 0, "blue": 0}
    markers = []
    height, width = canvas.shape[:2]
    for vehicle in vehicles:
        if vehicle.team not in counts:
            continue
        sample = vehicle.box.ground_sample(camera_shape)
        xy = projector.project(sample) if sample is not None else None
        pixel = map_pixel(xy, canvas.shape) if xy is not None else None
        if pixel is None:
            continue
        markers.append((pixel, TEAM_COLORS[vehicle.team]))
        role = "" if own_team == "both" else (" ALLY" if vehicle.team == own_team else " ENEMY")
        label = f"{vehicle.team.upper()}{role} ({xy[0]:.1f}, {xy[1]:.1f})"
        text_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0]
        x, y = pixel
        if x + 13 + text_width < width:
            offset = (x + 13, max(y, 17))
        elif x - 13 - text_width >= 3:
            offset = (x - 13 - text_width, max(y, 17))
        else:
            offset = (max(3, min(x, width - text_width - 3)),
                      y + 24 if y + 28 < height else max(y - 14, 17))
        cv2.putText(canvas, label, offset, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, label, offset, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                    cv2.LINE_AA)
        counts[vehicle.team] += 1
    for pixel, color in markers:
        cv2.circle(canvas, pixel, 11, (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(canvas, pixel, 8, color, -1, cv2.LINE_AA)
    return counts
