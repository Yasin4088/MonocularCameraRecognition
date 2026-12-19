import cv2
import numpy as np
import pytest

from monocular_map.pipeline import (
    ArmorClassifier,
    Box,
    DemoRegion,
    GroundProjector,
    LocatedVehicle,
    Vehicle,
    VehicleDetector,
    armor_team,
    decode_boxes,
    draw_camera_detections,
    draw_markers,
    locate_vehicles,
)


def test_yolo_decoding_reverses_letterbox_and_suppresses_duplicate():
    rows = np.array([[
        [25, 30, 20, 10, 0.9],
        [25, 30, 20, 10, 0.8],
        [45, 37, 10, 10, 0.7],
        [20, 25, 20, 10, 0.1],
        [25, 30, 0, 0, 0.9],
        [np.nan, 30, 20, 10, 0.9],
    ]], dtype=np.float32)
    boxes = decode_boxes(rows, (80, 100, 3), (0.5, 0.5), (0, 10), 0.5)
    assert [(b.x1, b.y1, b.x2, b.y2) for b in boxes] == [
        (30, 30, 70, 50), (80, 44, 100, 64),
    ]
    assert boxes[0].ground_sample((80, 100, 3)) == (50, 50)
    assert boxes[1].ground_sample((80, 100, 3)) is None


def test_use_only_sufficient_color_evidence():
    image = np.full((10, 10, 3), 255, dtype=np.uint8)
    assert armor_team(image) == "unknown"
    image[:3, :] = (10, 20, 230)
    assert armor_team(image) == "red"
    image[-3:, :] = (230, 20, 10)
    assert armor_team(image) == "unknown"
    image[:3, :] = (230, 20, 10)
    assert armor_team(image) == "blue"


def test_armor_classifier_batches_rgb_crops_and_handles_uncertain_labels():
    class FixtureSession:
        def run(self, _outputs, inputs):
            batch = inputs["input"]
            assert batch.shape == (5, 3, 224, 224)
            assert batch.dtype == np.float32
            assert batch[0, :, 112, 112] == pytest.approx((2.25, -2.04, -1.80), abs=0.01)
            assert batch[0, 0, 0, 0] == pytest.approx((114 / 255 - 0.485) / 0.229)
            logits = np.zeros((5, 7), dtype=np.float32)
            logits[0, 3] = logits[1, 0] = logits[2, 5] = 12
            logits[4, 1] = np.nan
            return [logits]

    classifier = ArmorClassifier.__new__(ArmorClassifier)
    classifier.session = FixtureSession()
    classifier.input_name = "input"
    classifier.confidence = 0.65
    red = np.full((8, 24, 3), (0, 0, 255), dtype=np.uint8)
    assert classifier.classify([]) == []
    assert classifier.classify([red] * 5) == [3, None, None, None, None]


def test_vehicle_detector_keeps_unclassified_vehicles_and_crops_in_order(monkeypatch):
    class FixtureYolo:
        def __init__(self, path, *_args):
            self.path = path

        def detect(self, image, limit=16):
            if self.path == "car":
                return [Box(x, 0, x + 20, 20, 0.9) for x in (0, 20, 40, 60)]
            value = image[0, 0]
            if value[2]:
                return [Box(0, 0, 10, 10, 0.9)]
            if value[0]:
                return [Box(0, 0, 10, 10, 0.9), Box(10, 0, 20, 10, 0.9)]
            if value[1]:
                return [Box(0, 0, 10, 10, 0.9)]
            return []

    class FixtureClassifier:
        def __init__(self, *_args):
            pass

        def classify(self, crops):
            assert [tuple(crop[0, 0]) for crop in crops] == [(0, 0, 255), (255, 0, 0),
                                                           (255, 0, 0), (0, 255, 0)]
            return [3, 1, 4, 6]

    monkeypatch.setattr("monocular_map.pipeline.Yolo", FixtureYolo)
    monkeypatch.setattr("monocular_map.pipeline.ArmorClassifier", FixtureClassifier)
    image = np.zeros((20, 80, 3), dtype=np.uint8)
    image[:, 20:40] = (0, 0, 255)
    image[:, 40:60] = (255, 0, 0)
    image[:, 60:80] = (0, 255, 0)
    detector = VehicleDetector("car", "armor", "class", 1280, 0.65, 0.4, 0.65, ["provider"], 1)
    assert [(v.team, v.armor_class) for v in detector.detect(image)] == [
        ("unknown", None), ("red", 3), ("blue", None), ("unknown", 6),
    ]


def test_ground_projection_inverts_distorted_image_and_pose():
    k = np.array([[550, 0, 320], [0, 550, 240], [0, 0, 1]], dtype=np.float64)
    d = np.array([-0.15, 0.12, 0, 0, 0], dtype=np.float64)
    rvec = np.array([np.pi, 0.0, 0.0])
    center = np.array([8.0, 5.0, 4.0])
    r, _ = cv2.Rodrigues(rvec)
    t = -(r @ center)
    target = np.array([[9.0, 6.0, 0.0]])
    uv, _ = cv2.projectPoints(target, rvec, t, k, d)

    projector = GroundProjector(k, d, rvec, t, (640, 480), ground_z=0.0)
    assert projector.project(uv.reshape(2)) == pytest.approx((9.0, 6.0), abs=1e-5)
    away = GroundProjector(k, d, np.zeros(3), -center, (640, 480), 0.0)
    assert away.project((320, 240)) is None
    with pytest.raises(ValueError, match="not above"):
        GroundProjector(k, d, rvec, t, (640, 480), ground_z=5.0)


@pytest.mark.parametrize("frame, calibration_center, calibration_point", [
    (None, (3.0, 2.0, 4.5), (4.0, 3.5, 0.5)),
    ("bottom_right_z_up", (3.0, 2.0, 4.5), (4.0, 3.5, 0.5)),
    ("bottom_right", (2.0, 3.0, -4.5), (3.5, 4.0, -0.5)),
    ("bottom_left", (4.0, 3.0, 4.5), (2.5, 4.0, 0.5)),
])
def test_extrinsics_frames_project_to_same_world_point(tmp_path, frame, calibration_center,
                                                       calibration_point):
    k = np.array([[200, 0, 320], [0, 200, 240], [0, 0, 1]], dtype=float)
    d = np.array([-0.15, 0.12, 0, 0, 0], dtype=float)
    rvec = np.array([0.2 if frame == "bottom_right" else np.pi - 0.2, 0.15, 0.12])
    rotation, _ = cv2.Rodrigues(rvec)
    tvec = -(rotation @ calibration_center)
    intrinsics = tmp_path / "intrinsics.yaml"
    extrinsics = tmp_path / "extrinsics.yaml"

    fs = cv2.FileStorage(str(intrinsics), cv2.FILE_STORAGE_WRITE)
    for key, value in (("camera_matrix", k), ("dist_coeffs", d),
                       ("image_width", 640), ("image_height", 480)):
        fs.write(key, value)
    fs.release()
    fs = cv2.FileStorage(str(extrinsics), cv2.FILE_STORAGE_WRITE)
    fs.write("world_rvec", rvec)
    fs.write("world_tvec", tvec)
    fs.release()

    projector = GroundProjector.load(
        intrinsics, extrinsics, ground_z=calibration_point[2], extrinsics_frame=frame,
        legacy_region_width_m=6 if frame == "bottom_left" else None,
    )
    assert projector.center == pytest.approx((3.0, 2.0, 4.5))
    assert projector.ground_z == 0.5
    uv, _ = cv2.projectPoints(np.array([calibration_point]), rvec, tvec, k, d)
    xy = projector.project(uv.reshape(2))
    assert xy == pytest.approx((4.0, 3.5), abs=1e-5)
    assert DemoRegion(6, 5).pixel(xy, (151, 181, 3)) == (75, 30)


def test_local_map_axes_match_measured_region():
    region = DemoRegion(12, 6)
    shape = (121, 241, 3)
    assert region.pixel((0, 0), shape) == (240, 120)
    assert region.pixel((6, 12), shape) == (0, 0)
    assert region.pixel((6, 0), shape) == (240, 0)
    assert region.pixel((0, 12), shape) == (0, 120)
    assert region.pixel((-0.01, 0), shape) is None
    assert region.pixel((0, -0.01), shape) is None
    assert region.pixel((6.01, 0), shape) is None
    assert region.pixel((0, 12.01), shape) is None
    assert region.pixel((float("nan"), 1), shape) is None
    assert region.blank_map().shape == (480, 960, 3)
    assert DemoRegion(3, 6).blank_map().shape == (640, 320, 3)


def test_generated_map_grid_and_markers_share_metric_scale():
    region = DemoRegion(7, 8)
    canvas = region.blank_map()
    assert canvas.shape == (640, 560, 3)
    # From the bottom-right, 5 m up and 4 m left are both 1 m grid crossings.
    xy = (5.0, 4.0)
    col, row = region.pixel(xy, canvas.shape)
    assert (col, row) == (240, 240)
    grid_color = [125, 157, 186]
    assert canvas[row, col + 10].tolist() == grid_color
    assert canvas[row + 10, col].tolist() == grid_color
    assert canvas[row + 10, col + 10].tolist() == [177, 207, 229]
    assert canvas[row + 80, col + 10].tolist() == grid_color
    assert canvas[row + 10, col - 80].tolist() == grid_color

    vehicle = Vehicle(Box(10, 10, 30, 30, 0.9), "red")
    counts = draw_markers(canvas, [LocatedVehicle(vehicle, None, xy)], "both", region)
    assert counts["red"] == 1
    assert canvas[row, col].tolist() == [50, 50, 255]


def test_generated_map_widens_grid_spacing_for_large_region():
    region = DemoRegion(96, 64)
    canvas = region.blank_map()
    first_meter = region.pixel((0.0, 1.0), canvas.shape)[0]
    first_tick = region.pixel((0.0, 6.0), canvas.shape)[0]
    assert canvas[20, first_meter].tolist() == [177, 207, 229]
    assert canvas[20, first_tick].tolist() == [125, 157, 186]


@pytest.mark.parametrize("width,height", [(0, 5), (5, 0), (-1, 5), (5, float("inf"))])
def test_local_map_rejects_invalid_size(width, height):
    with pytest.raises(ValueError, match="finite and positive"):
        DemoRegion(width, height)


@pytest.mark.parametrize("xy,expected_pixel", [((1, 2), (120, 90)), ((3, 4), (60, 30))])
def test_calibrated_detections_mark_known_ground_points(xy, expected_pixel, monkeypatch):
    k = np.array([[200, 0, 320], [0, 200, 240], [0, 0, 1]], dtype=float)
    distortion = np.zeros(5)
    rvec = np.array([np.pi, 0.0, 0.0])
    tvec = np.array([-2.0, 3.0, 4.0])
    control_points = np.array([[0, 0, 0], [4, 0, 0], [0, 6, 0], [4, 6, 0]], dtype=float)
    controls_uv, _ = cv2.projectPoints(control_points, rvec, tvec, k, distortion)
    solved, calibrated_r, calibrated_t = cv2.solvePnP(control_points, controls_uv, k, distortion)
    assert solved
    projector = GroundProjector(k, distortion, calibrated_r, calibrated_t, (640, 480), 0.0)
    uv, _ = cv2.projectPoints(np.array([[*xy, 0.0]]), rvec, tvec, k, distortion)
    u, v = map(round, uv.ravel())
    vehicle = Vehicle(Box(u - 15, v - 20, u + 15, v, 0.9), "red", 3)

    positions = locate_vehicles([vehicle], (480, 640, 3), projector)
    assert positions[0].xy == pytest.approx(xy)
    canvas = np.zeros((121, 181, 3), dtype=np.uint8)
    counts = draw_markers(canvas, positions, "both", DemoRegion(6, 4))
    assert counts["red"] == 1
    px, py = expected_pixel
    assert canvas[py, px].tolist() == [50, 50, 255]

    labels = []
    monkeypatch.setattr(cv2, "putText", lambda _image, label, *_: labels.append(label))
    preview = np.zeros((240, 320, 3), dtype=np.uint8)
    draw_camera_detections(preview, positions, (480, 640, 3), "red")
    assert preview[round(v / 2), round(u / 2)].tolist() == [50, 50, 255]
    assert labels[0] == f"RED ALLY A3 ({xy[0]:.1f}, {xy[1]:.1f}) m 0.90"


@pytest.mark.parametrize("own_team", ["red", "blue", "both"])
def test_map_draws_valid_locations_even_when_team_is_unknown(own_team):
    region = DemoRegion(12, 6)

    class FixtureProjector:
        def project(self, pixel):
            return (pixel[1] / 40, pixel[0] / 20)

    blank = np.zeros((121, 241, 3), dtype=np.uint8)
    vehicles = [
        Vehicle(Box(75, 55, 85, 80, 0.9), "red"),
        Vehicle(Box(155, 20, 165, 40, 0.9), "blue"),
        Vehicle(Box(225, 80, 235, 104, 0.9), "unknown"),
        Vehicle(Box(295, 20, 305, 40, 0.9), "blue"),
        Vehicle(Box(0, 20, 20, 40, 0.9), "red"),
    ]
    positions = locate_vehicles(vehicles, (300, 400, 3), FixtureProjector())
    counts = draw_markers(blank, positions, own_team, region)
    assert counts == {"red": 1, "blue": 1, "unknown": 1}
    assert blank[80, 160].tolist() == [50, 50, 255]
    assert blank[100, 80].tolist() == [255, 150, 30]
    assert blank[68, 10].tolist() == [180, 180, 180]
