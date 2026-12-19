"""ONNX vehicle/armor inference and local demonstration map projection."""

import math
from dataclasses import dataclass

import cv2
import numpy as np


TEAM_COLORS = {"red": (50, 50, 255), "blue": (255, 150, 30), "unknown": (180, 180, 180)}
MAP_BACKGROUND_COLOR = (177, 207, 229)  # BGR, light tan (#E5CFB1)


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
    armor_class: int | None = None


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


def _onnx_session(path, providers, threads):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
    if providers[0] not in session.get_providers():
        raise RuntimeError(f"ONNX Runtime could not initialize {providers[0]} for {path}")
    return session


class Yolo:
    def __init__(self, path, size, confidence, providers, threads):
        if size < 32 or size % 32 or not 0 < confidence < 1:
            raise ValueError("YOLO input size must be divisible by 32 and 0 < confidence < 1")
        self.session = _onnx_session(path, providers, threads)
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


class ArmorClassifier:
    """Classify armor crops with the bundled seven-output ONNX model."""

    def __init__(self, path, confidence, providers, threads):
        if not 0 < confidence < 1:
            raise ValueError("class_confidence must be between 0 and 1")
        self.session = _onnx_session(path, providers, threads)
        model_input = self.session.get_inputs()[0]
        model_output = self.session.get_outputs()[0]
        # This model accepts dynamic batches of 224 x 224 RGB crops.
        if (len(model_input.shape) != 4 or model_input.shape[1:] != [3, 224, 224]
                or isinstance(model_input.shape[0], int)
                or len(model_output.shape) != 2 or model_output.shape[1] != 7):
            raise ValueError(f"{path} is not a compatible seven-class armor model")
        self.input_name = model_input.name
        self.confidence = confidence

    @staticmethod
    def _preprocess(bgr):
        # Match the bundled model's original affine letterbox and RGB normalization.
        height, width = bgr.shape[:2]
        scale = 224 / max(width, height)
        affine = np.array([[scale, 0, (224 - scale * width + scale - 1) / 2],
                           [0, scale, (224 - scale * height + scale - 1) / 2]])
        crop = cv2.warpAffine(bgr, affine, (224, 224), borderValue=(114, 114, 114))
        rgb = crop[:, :, ::-1].astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        return ((rgb - mean) / std).transpose(2, 0, 1)

    def classify(self, crops):
        if not crops:
            return []
        batch = np.stack([self._preprocess(crop) for crop in crops])
        logits = self.session.run(None, {self.input_name: batch})[0]
        if logits.shape != (len(crops), 7):
            raise ValueError(f"Unexpected armor classifier output shape: {logits.shape}")
        labels = []
        for row in logits:
            if not np.isfinite(row).all():
                labels.append(None)
                continue
            label = int(np.argmax(row))
            confidence = 1.0 / np.exp(row - row[label]).sum()
            # The original classifier caller excluded 0 and 5 from vehicle labels.
            labels.append(label if label not in (0, 5) and confidence >= self.confidence else None)
        return labels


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
    def __init__(self, car_model, armor_model, class_model, car_size, car_conf, armor_conf,
                 class_conf, providers, threads):
        self.cars = Yolo(car_model, car_size, car_conf, providers, threads)
        self.armor = Yolo(armor_model, 192, armor_conf, providers, threads)
        self.classifier = ArmorClassifier(class_model, class_conf, providers, threads)

    def detect(self, image):
        boxes = self.cars.detect(image)
        crops = []
        crop_counts = []
        for box in boxes:
            car = box.crop(image)
            armors = [armor.crop(car) for armor in self.armor.detect(car, limit=4)]
            crops.extend(armors)
            crop_counts.append(len(armors))

        labels = self.classifier.classify(crops)
        vehicles = []
        start = 0
        for box, count in zip(boxes, crop_counts):
            end = start + count
            colors = {armor_team(crop) for crop in crops[start:end]}
            colors.discard("unknown")
            classes = set(labels[start:end]) - {None}
            vehicles.append(Vehicle(box, next(iter(colors)) if len(colors) == 1 else "unknown",
                                    next(iter(classes)) if len(classes) == 1 else None))
            start = end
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
    """Project to the bottom-right world frame: X map up, Y map left, Z vertically up."""

    def __init__(self, camera_matrix, distortion, rvec, tvec, image_size, ground_z, *,
                 extrinsics_frame=None, legacy_region_width_m=None):
        if camera_matrix.shape != (3, 3) or min(camera_matrix[0, 0], camera_matrix[1, 1]) <= 0:
            raise ValueError("Invalid 3x3 camera_matrix")
        if distortion.size not in (4, 5, 8, 12, 14) or rvec.size != 3 or tvec.size != 3:
            raise ValueError("Invalid OpenCV distortion, rotation or translation vector")
        if extrinsics_frame is None:
            extrinsics_frame = "bottom_left" if legacy_region_width_m is not None else "bottom_right_z_up"
        if extrinsics_frame == "bottom_right_z_up":
            world_from_calibration = np.eye(3)
        elif extrinsics_frame == "bottom_right":
            # Same origin: (X, Y, Z) = (Y_old, X_old, -Z_old).
            world_from_calibration = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
            ground_z = -ground_z
        elif extrinsics_frame == "bottom_left":
            if (legacy_region_width_m is None or not math.isfinite(legacy_region_width_m)
                    or legacy_region_width_m <= 0):
                raise ValueError("bottom_left extrinsics require a finite, positive region width")
            # (X, Y, Z) = (Y_old, width - X_old, Z_old).
            world_from_calibration = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        else:
            raise ValueError("extrinsics_frame must be bottom_right_z_up, bottom_right, or bottom_left")

        self.camera_matrix = camera_matrix.astype(np.float64)
        self.distortion = distortion.astype(np.float64)
        rotation, _ = cv2.Rodrigues(rvec.astype(np.float64).reshape(3, 1))
        self.camera_to_map = world_from_calibration @ rotation.T
        self.center = -(self.camera_to_map @ tvec.ravel())
        if extrinsics_frame == "bottom_left":
            self.center[1] += legacy_region_width_m
        self.image_size = image_size
        self.ground_z = ground_z
        if not math.isfinite(ground_z) or self.center[2] <= ground_z:
            raise ValueError(
                f"Camera center Z={self.center[2]:.3f} m is not above ground Z={ground_z:.3f} m "
                f"in map coordinates; check extrinsics_frame={extrinsics_frame} and ground_z_m"
            )

    @classmethod
    def load(cls, intrinsics, extrinsics, ground_z=0.0, *,
             extrinsics_frame=None, legacy_region_width_m=None):
        k, d, size = _read_matrices(intrinsics, ("camera_matrix", "dist_coeffs"), read_size=True)
        r, t = _read_matrices(extrinsics, ("world_rvec", "world_tvec"))
        return cls(k, d, r, t, size, ground_z, extrinsics_frame=extrinsics_frame,
                   legacy_region_width_m=legacy_region_width_m)

    def project(self, uv):
        image_point = np.asarray(uv, dtype=np.float64).reshape(1, 1, 2)
        x, y = cv2.undistortPoints(image_point, self.camera_matrix, self.distortion)[0, 0]
        ray = self.camera_to_map @ [x, y, 1.0]
        if not np.isfinite(ray).all() or ray[2] >= -1e-8:
            return None
        point = self.center + ray * ((self.ground_z - self.center[2]) / ray[2])
        return tuple(point[:2]) if np.isfinite(point).all() else None


@dataclass(frozen=True)
class DemoRegion:
    """Local rectangle in meters: width along world Y, height along world X."""

    width_m: float
    height_m: float

    def __post_init__(self):
        if not all(math.isfinite(v) and v > 0 for v in (self.width_m, self.height_m)):
            raise ValueError("region_width_m and region_height_m must be finite and positive")

    def pixel(self, xy, image_shape):
        x, y = xy
        if not (0 <= x <= self.height_m and 0 <= y <= self.width_m):
            return None
        height, width = image_shape[:2]
        return (round((1 - y / self.width_m) * (width - 1)),
                round((1 - x / self.height_m) * (height - 1)))

    def blank_map(self):
        scale = max(self.width_m, self.height_m)
        ratio = (self.width_m / scale, self.height_m / scale)
        pixels = min(960 / ratio[0] if ratio[0] else math.inf,
                     640 / ratio[1] if ratio[1] else math.inf)
        width, height = (max(2, round(v * pixels)) for v in ratio)
        canvas = np.full((height, width, 3), MAP_BACKGROUND_COLOR, dtype=np.uint8)
        self._draw_grid(canvas)
        return canvas

    def _draw_grid(self, canvas):
        height, width = canvas.shape[:2]
        # Use 1 m when there is room, or a coarser interval on larger maps.
        step = max(1, math.ceil(56 * max(self.width_m / (width - 1), self.height_m / (height - 1))))
        x_ticks = [(x, self.pixel((x, 0), canvas.shape)[1])
                   for x in range(step, math.ceil(self.height_m), step)]
        y_ticks = [(y, self.pixel((0, y), canvas.shape)[0])
                   for y in range(step, math.ceil(self.width_m), step)]
        grid_color = (125, 157, 186)
        for _, row in x_ticks:
            cv2.line(canvas, (0, row), (width - 1, row), grid_color)
        for _, col in y_ticks:
            cv2.line(canvas, (col, 0), (col, height - 1), grid_color)
        cv2.rectangle(canvas, (0, 0), (width - 1, height - 1), (80, 109, 140), 2)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.45

        def label(text, col, row, align=0.0):
            (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, 1)
            if text_width + 8 > width or text_height + baseline + 8 > height:
                return
            col = max(4, min(col - round(align * text_width), width - text_width - 4))
            row = max(text_height + 4, min(row, height - baseline - 4))
            cv2.putText(canvas, text, (col, row), font, font_scale, (45, 61, 82), 1, cv2.LINE_AA)

        for x, row in x_ticks:
            if row > 24:
                label(f"{x:g}", width - 7, row + 4, align=1.0)
        for y, col in y_ticks:
            label(f"{y:g}", col, height - 8, align=0.5)
        label("+X (m)", width - 7, 17, align=1.0)
        label("+Y (m)", 7, height - 25)
        label("(0, 0)", width - 7, height - 8, align=1.0)


@dataclass(frozen=True)
class LocatedVehicle:
    vehicle: Vehicle
    sample: tuple[float, float] | None
    xy: tuple[float, float] | None


def locate_vehicles(vehicles, camera_shape, projector=None):
    results = []
    for vehicle in vehicles:
        sample = vehicle.box.ground_sample(camera_shape)
        xy = projector.project(sample) if projector is not None and sample is not None else None
        results.append(LocatedVehicle(vehicle, sample, xy))
    return results


def _label(vehicle, xy, own_team):
    label = vehicle.team.upper()
    if own_team != "both" and vehicle.team != "unknown":
        label += " ALLY" if own_team == vehicle.team else " ENEMY"
    if vehicle.armor_class is not None:
        label += f" A{vehicle.armor_class}"
    if xy is not None:
        label += f" ({xy[0]:.1f}, {xy[1]:.1f}) m"
    return label


def draw_camera_detections(preview, positions, camera_shape, own_team):
    height, width = preview.shape[:2]
    sx, sy = width / camera_shape[1], height / camera_shape[0]
    for position in positions:
        vehicle = position.vehicle
        box = vehicle.box
        color = TEAM_COLORS[vehicle.team]
        p1 = (round(box.x1 * sx), round(box.y1 * sy))
        p2 = (round(box.x2 * sx), round(box.y2 * sy))
        cv2.rectangle(preview, p1, p2, color, 2)
        if position.sample is not None:
            u, v = position.sample
            point = (round(u * sx), round(v * sy))
            cv2.circle(preview, point, 5, (20, 20, 20), -1, cv2.LINE_AA)
            cv2.circle(preview, point, 3, color, -1, cv2.LINE_AA)
        label = f"{_label(vehicle, position.xy, own_team)} {box.score:.2f}"
        label_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0][0]
        origin = (max(0, min(p1[0], width - label_width - 2)),
                  min(height - 1, max(24, p1[1] - 4)))
        cv2.putText(preview, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(preview, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)


def draw_markers(canvas, positions, own_team, region):
    """Draw in-region positions regardless of whether a team or class was identified."""
    counts = dict.fromkeys(TEAM_COLORS, 0)
    markers = []
    height, width = canvas.shape[:2]
    for position in positions:
        vehicle = position.vehicle
        pixel = region.pixel(position.xy, canvas.shape) if position.xy is not None else None
        if pixel is None:
            continue
        markers.append((pixel, TEAM_COLORS[vehicle.team]))
        label = _label(vehicle, position.xy, own_team)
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
