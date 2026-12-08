import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from src.core import PoseEstimationModule as pm


@pytest.fixture(scope="module")
def detector():
    # Uses the real model (downloaded to the cache on first run) so a breaking
    # mediapipe upgrade fails here instead of only at app startup.
    d = pm.poseDetector()
    yield d
    d.close()


def test_detector_runs_inference_on_a_frame(detector):
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    detector.findPose(blank, draw=False)
    assert detector.getPosition(blank, draw=False) == []


def test_detector_tolerates_non_increasing_timestamps(detector):
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    detector.findPose(blank, draw=False, timestamp_ms=10_000)
    detector.findPose(blank, draw=False, timestamp_ms=10_000)
    detector.findPose(blank, draw=False, timestamp_ms=5_000)


@pytest.mark.parametrize("p1, p2, p3, expected", [
    ((0, -1), (0, 0), (1, 0), 90),    # right angle
    ((0, -1), (0, 0), (0, 1), 180),   # straight limb
    ((1, 1), (0, 0), (1, 0), 45),
])
def test_joint_angle_is_interior(p1, p2, p3, expected):
    assert pm.joint_angle(p1, p2, p3) == pytest.approx(expected)


def test_joint_angle_is_the_same_for_a_mirrored_view():
    # The same elbow seen from the other side is mirrored left-right; the
    # interior angle must not change (the old signed angle read 360 - x).
    shoulder, elbow, wrist = (0, -10), (0, 0), (7, 5)
    mirror = lambda p: (-p[0], p[1])
    assert pm.joint_angle(shoulder, elbow, wrist) == pytest.approx(
        pm.joint_angle(mirror(shoulder), mirror(elbow), mirror(wrist)))


REPO = Path(__file__).resolve().parent.parent


@pytest.fixture
def pin_lite(monkeypatch):
    """Pins lite to the bytes b"model", so cache tests need no real download."""
    monkeypatch.setitem(pm.POSE_MODELS, "lite", {
        "url": "https://example.invalid/pose_landmarker_lite.task",
        "sha256": hashlib.sha256(b"model").hexdigest(),
    })


def test_ensure_model_reuses_cached_file(tmp_path, monkeypatch, pin_lite):
    cached = tmp_path / "pose_landmarker_lite.task"
    cached.write_bytes(b"model")

    def fail_download(*args):
        raise AssertionError("should not download when the model is cached")

    monkeypatch.setattr(pm, "_download", fail_download)
    assert pm.ensure_model(0, cache_dir=tmp_path) == cached


def test_ensure_model_downloads_when_missing(tmp_path, monkeypatch, pin_lite):
    def fake_download(url, dest):
        assert "pose_landmarker_lite" in url
        dest.write_bytes(b"model")

    monkeypatch.setattr(pm, "_download", fake_download)
    path = pm.ensure_model(0, cache_dir=tmp_path)
    assert path == tmp_path / "pose_landmarker_lite.task"
    assert path.read_bytes() == b"model"
    assert list(tmp_path.glob("*.part")) == []


def test_ensure_model_failed_download_raises_and_leaves_no_partial_file(tmp_path, monkeypatch, pin_lite):
    def broken_download(url, dest):
        dest.write_bytes(b"half a mod")
        raise OSError("network unreachable")

    monkeypatch.setattr(pm, "_download", broken_download)
    with pytest.raises(pm.ModelDownloadError):
        pm.ensure_model(0, cache_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_ensure_model_refuses_a_download_that_is_not_the_pinned_model(tmp_path, monkeypatch, pin_lite):
    monkeypatch.setattr(pm, "_download", lambda url, dest: dest.write_bytes(b"a newer model"))
    with pytest.raises(pm.ModelHashError):
        pm.ensure_model(0, cache_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_ensure_model_replaces_a_cached_model_that_is_not_the_pinned_one(tmp_path, monkeypatch, pin_lite):
    # e.g. one cached from the old "latest" URL before the model changed there.
    (tmp_path / "pose_landmarker_lite.task").write_bytes(b"some other model")
    monkeypatch.setattr(pm, "_download", lambda url, dest: dest.write_bytes(b"model"))
    assert pm.ensure_model(0, cache_dir=tmp_path).read_bytes() == b"model"


def test_full_model_is_the_vendored_pinned_file(tmp_path, monkeypatch):
    monkeypatch.setattr(pm, "_download", lambda *args: pytest.fail("the full model is vendored, not downloaded"))
    path = pm.ensure_model(1, cache_dir=tmp_path)
    assert path == REPO / "web" / "public" / "models" / "pose_landmarker_full.task"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == pm.POSE_MODELS["full"]["sha256"]


def test_no_model_is_fetched_from_a_moving_latest_url():
    for spec in pm.POSE_MODELS.values():
        assert "latest" not in spec["url"]


def test_model_table_matches_the_web_app():
    web = json.loads((REPO / "web" / "src" / "poseModels.json").read_text())
    assert web == pm.POSE_MODELS


def test_model_source_records_variant_and_hash(detector):
    assert pm.model_source(1) == "mediapipe-pose-full@" + pm.POSE_MODELS["full"]["sha256"][:12]
    assert detector.source == pm.model_source(1)
