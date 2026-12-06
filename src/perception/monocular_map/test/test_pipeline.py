import cv2
import numpy as np
import pytest

from monocular_map.pipeline import (
    Box,
    GroundProjector,
    Vehicle,
    armor_team,
    decode_boxes,
    draw_markers,
    map_pixel,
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
    assert GroundProjector(k, d, np.zeros(3), -center, (640, 480), 0.0).project((320, 240)) is None
    with pytest.raises(ValueError, match="not above"):
        GroundProjector(k, d, rvec, t, (640, 480), ground_z=5.0)


@pytest.mark.parametrize("own_team", ["red", "blue", "both"])
def test_rm2027_map_axes_and_both_teams_render(own_team):
    shape = (151, 281, 3)
    assert map_pixel((0, 0), shape) == (280, 150)
    assert map_pixel((28, 15), shape) == (0, 0)
    assert map_pixel((0, 15), shape) == (280, 0)
    assert map_pixel((28, 0), shape) == (0, 150)
    assert map_pixel((-1, 0), shape) is None

    class FixtureProjector:
        def project(self, pixel):
            return (pixel[0] / 10, pixel[1] / 8)

    blank = np.zeros(shape, dtype=np.uint8)
    vehicles = [
        Vehicle(Box(75, 55, 85, 80, 0.9), "red"),
        Vehicle(Box(155, 20, 165, 40, 0.9), "blue"),
        Vehicle(Box(225, 80, 235, 104, 0.9), "unknown"),
        Vehicle(Box(295, 20, 305, 40, 0.9), "blue"),
    ]
    counts = draw_markers(blank, vehicles, FixtureProjector(), own_team, (300, 400, 3))
    assert counts == {"red": 1, "blue": 1}
    assert blank[50, 200].tolist() == [50, 50, 255]
    assert blank[100, 120].tolist() == [255, 150, 30]
    assert not blank[20, 50].any()
