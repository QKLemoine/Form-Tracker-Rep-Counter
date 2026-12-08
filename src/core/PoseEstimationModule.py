import hashlib
import math
import os
import shutil
import ssl
import sys
import time
import urllib.request
from pathlib import Path

import certifi
import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    PoseLandmarker,
    PoseLandmarkerOptions,
    PoseLandmarksConnections,
    RunningMode,
    drawing_utils,
)

MODEL_VARIANTS = {0: "lite", 1: "full", 2: "heavy"}
# The pose models, pinned: each is one exact file, checked against its SHA-256
# before use, so the model can't change under the app. The same table as
# web/src/poseModels.json (a test checks they agree). Full is vendored under
# web/public/models: it is the "latest" file Google serves, which differs from
# its only versioned one (float16/1), and the fixtures were recorded with it.
# Lite and heavy use their versioned URLs, the same bytes as "latest".
_MODEL_BASE = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
POSE_MODELS = {
    "lite": {
        "url": _MODEL_BASE + "pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        "sha256": "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
    },
    "full": {
        "url": "models/pose_landmarker_full.task",
        "sha256": "4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad",
    },
    "heavy": {
        "url": _MODEL_BASE + "pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
        "sha256": "64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b",
    },
}
# Where a model whose url is a relative path is vendored.
VENDORED_DIR = Path(__file__).resolve().parents[2] / "web" / "public"


# mediapipe 1.0.1's macOS build aborts on the CPU delegate (a Metal helper
# fails with "Service is unavailable"), so macOS uses the Metal GPU delegate,
# which only accepts 4-channel RGBA frames.
USE_GPU = sys.platform == "darwin"


class ModelDownloadError(RuntimeError):
    pass


class ModelHashError(RuntimeError):
    """The model file isn't the pinned one."""


def model_source(complexity=1):
    """The model as recorded in PoseTrack `source`, as poseSource() in
    web/src/poseModels.ts: e.g. "mediapipe-pose-full@4eaa5eb7a983"."""
    variant = MODEL_VARIANTS[complexity]
    return f"mediapipe-pose-{variant}@{POSE_MODELS[variant]['sha256'][:12]}"


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def joint_angle(p1, p2, p3):
    """Interior angle in degrees (0-180) at p2 between the segments to p1 and
    p3. Unsigned, so a limb reads the same whichever side faces the camera."""
    angle = abs(math.degrees(math.atan2(p3[1] - p2[1], p3[0] - p2[0])
                             - math.atan2(p1[1] - p2[1], p1[0] - p2[0])))
    return 360 - angle if angle > 180 else angle


def _download(url, dest):
    # certifi's CA bundle, because python.org macOS builds don't use the system
    # certificate store and would otherwise fail HTTPS verification.
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(url, context=context) as response, open(dest, "wb") as f:
        shutil.copyfileobj(response, f)


def default_cache_dir():
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "form-trainer"


def ensure_model(complexity=1, cache_dir=None):
    """Return the path to the pinned pose model for `complexity` (0=lite,
    1=full, 2=heavy): the vendored file, or one downloaded into `cache_dir` on
    first use. Raises ModelHashError if the file isn't the pinned one."""
    variant = MODEL_VARIANTS[complexity]
    url, sha256 = POSE_MODELS[variant]["url"], POSE_MODELS[variant]["sha256"]
    if not url.startswith(("https://", "http://")):
        path = VENDORED_DIR / url
        if not path.exists():
            raise ModelDownloadError(f"vendored pose model {path} is missing")
        if _sha256(path) != sha256:
            raise ModelHashError(f"{path} is not the pinned {variant} model (SHA-256 {sha256})")
        return path

    cache_dir = Path(cache_dir) if cache_dir else default_cache_dir()
    path = cache_dir / f"pose_landmarker_{variant}.task"
    if path.exists():
        if _sha256(path) == sha256:
            return path
        # Cached before pinning, or corrupted: fetch the pinned file instead.
        path.unlink()

    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".task.part")
    try:
        _download(url, tmp_path)
    except OSError as e:
        tmp_path.unlink(missing_ok=True)
        raise ModelDownloadError(f"could not download pose model from {url}: {e}") from e
    if _sha256(tmp_path) != sha256:
        tmp_path.unlink()
        raise ModelHashError(f"pose model downloaded from {url} is not the pinned one (SHA-256 {sha256})")
    # Rename only after a complete, verified download so an interrupted one never leaves a corrupt model.
    tmp_path.replace(path)
    return path


class poseDetector:
    def __init__(self, complexity=1, min_detection_confidence=0.5,
                 min_tracking_confidence=0.5, model_path=None):
        # The model as recorded in PoseTrack `source`; unknown for a model file passed in.
        self.source = "mediapipe-pose-custom" if model_path else model_source(complexity)
        model_path = model_path or ensure_model(complexity)
        options = PoseLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=str(model_path),
                delegate=BaseOptions.Delegate.GPU if USE_GPU else BaseOptions.Delegate.CPU,
            ),
            running_mode=RunningMode.VIDEO,
            min_pose_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.landmarker = PoseLandmarker.create_from_options(options)
        self.results = None
        self.lmList = []
        self._start_time = time.monotonic()
        self._last_timestamp_ms = -1

    def findPose(self, img, draw=True, timestamp_ms=None):
        """Run pose detection on a BGR frame. `timestamp_ms` should be the
        frame's position in the stream (e.g. from a video file); when omitted,
        elapsed wall-clock time is used, which suits a live camera."""
        if timestamp_ms is None:
            timestamp_ms = int((time.monotonic() - self._start_time) * 1000)
        # VIDEO mode rejects timestamps that don't strictly increase.
        timestamp_ms = max(int(timestamp_ms), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms

        if USE_GPU:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGBA,
                                data=cv2.cvtColor(img, cv2.COLOR_BGR2RGBA))
        else:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        self.results = self.landmarker.detect_for_video(mp_image, timestamp_ms)

        if draw and self.results.pose_landmarks:
            drawing_utils.draw_landmarks(img, self.results.pose_landmarks[0],
                                         PoseLandmarksConnections.POSE_LANDMARKS)

        return img

    def getPosition(self, img, draw=True):
        self.lmList = []
        if self.results and self.results.pose_landmarks:
            h, w, _ = img.shape
            for id, lm in enumerate(self.results.pose_landmarks[0]):
                cx, cy = int(lm.x * w), int(lm.y * h)
                self.lmList.append([id, cx, cy])
                if draw:
                    cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED)
        return self.lmList

    def findAngle(self, img, p1, p2, p3, draw=True):

        #Get the landmarks
        x1, y1 = self.lmList[p1][1:]
        x2, y2 = self.lmList[p2][1:]
        x3, y3 = self.lmList[p3][1:]

        angle = joint_angle((x1, y1), (x2, y2), (x3, y3))

        #Draw
        if draw:
            cv2.line(img, (x1,y1),(x2,y2), (255,255,0),3)
            cv2.line(img, (x3,y3),(x2,y2), (255,255,0),3)
            cv2.circle(img, (x1, y1), 5, (255, 0, 0), cv2.FILLED)
            cv2.circle(img, (x1, y1), 10, (255, 0, 0), 2)
            cv2.circle(img, (x2, y2), 5, (255, 0, 0), cv2.FILLED)
            cv2.circle(img, (x2, y2), 10, (255, 0, 0), 2)
            cv2.circle(img, (x3, y3), 5, (255, 0, 0), cv2.FILLED)
            cv2.circle(img, (x3, y3), 10, (255, 0, 0), 2)
            cv2.putText(img, str(int(angle)),(x2-20,y2+50),cv2.FONT_HERSHEY_SIMPLEX,2,(255,0,255),2)

        return angle

    def close(self):
        self.landmarker.close()


def main():
    cap = cv2.VideoCapture(0)
    pTime = 0
    detector = poseDetector()
    while True:
        success, img = cap.read()
        if not success:
            break
        img = detector.findPose(img)
        detector.getPosition(img)

        cTime = time.time()
        fps = 1 / (cTime - pTime)
        pTime = cTime

        cv2.putText(img, str(int(fps)), (70, 50), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 0, 0), 3)

        cv2.imshow("Image", img)
        if cv2.waitKey(1) == ord('q'):
            break

    cap.release()
    detector.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
