"""What recognition compares: a vector for how somebody looks (clothes, build),
and one for their face. Model files are downloaded once, checked, and then used
offline.

| File | Job | Licence of the weights |
|---|---|---|
| person-reidentification-retail-0265.onnx | appearance | Apache-2.0 (Intel, Open Model Zoo) |
| face_detection_yunet_2026may.onnx | finds faces | MIT (Shiqi Yu, OpenCV Zoo) |
| face_recognition_sface_2021dec.onnx | compares faces | Apache-2.0 (OpenCV Zoo) |

The appearance model is an OSNet (Zhou et al., the network behind torchreid and
boxmot), published as part of person-reidentification-retail-0277. On 18
people of MEVID, same camera, at 1 false match in 1000 pairs, it recognised 90%
of the pairs; ultralytics' yolo26n-reid.onnx (AGPL-3.0, trained on the
research-only MSMT17) 67%. OpenCV can't run it, hence onnxruntime. Its
documentation asks for BGR pictures, but that is for the OpenVINO version of it:
this file wants RGB.
"""

from __future__ import annotations

import hashlib
import logging
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

_ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models"


@dataclass(frozen=True)
class ModelFile:
    name: str
    url: str
    sha256: str


BODY = ModelFile(
    "person-reidentification-retail-0265.onnx",
    "https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/"
    "person-reidentification-retail-0277/person-reidentification-retail-0265.onnx",
    "e87c21b80d3dfafd6197c2830faeb1abf8d09e608b94cd90c3c7763b65bfbead",
)
FACE_FINDER = ModelFile(
    "face_detection_yunet_2026may.onnx",
    f"{_ZOO}/face_detection_yunet/face_detection_yunet_2026may.onnx",
    "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0",
)
FACE = ModelFile(
    "face_recognition_sface_2021dec.onnx",
    f"{_ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
    "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
)

BODY_SIZE = (128, 256)  # width, height
MIN_FACE_SCORE = 0.85
MIN_FACE_PIXELS = 40  # width; smaller faces are mostly guesswork
MAX_FACE_TURN = 0.35  # nose this far off the middle of the eyes (in eye distances): turned away
HEAD_PART = 0.4  # the face is in the top part of a standing person's box


def fetch(model: ModelFile, folder: Path, timeout: float = 300.0) -> Path:
    """The model's path, downloading it if needed. Raises OSError if that fails
    or the file isn't the expected one."""
    path = Path(folder) / model.name
    if path.exists() and _sha256(path) == model.sha256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    log.info("downloading %s", model.url)
    try:
        # curl is part of macOS and trusts the certificates that the Mac trusts. Python
        # has its own list, and fails on networks that add a certificate.
        done = subprocess.run(
            ["curl", "--fail", "--silent", "--show-error", "--location", "--proto", "=https",
             "--connect-timeout", "15", "--max-time", str(timeout), "--output", str(part), model.url],
            capture_output=True, text=True, stdin=subprocess.DEVNULL)
        if done.returncode:
            raise OSError(f"could not download {model.name}: {done.stderr.strip() or done.returncode}")
        if _sha256(part) != model.sha256:
            raise OSError(f"{model.name}: the download has the wrong checksum, so it isn't used")
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)
    return path


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float32).ravel()
    return v / max(float(np.linalg.norm(v)), 1e-9)


class BodyEncoder:
    """Appearance: picture of one person -> unit vector. Compare with a dot product."""

    model = BODY.name

    def __init__(self, folder: Path) -> None:
        import onnxruntime

        options = onnxruntime.SessionOptions()
        # One thread: this has all the time in the world, and the detector doesn't.
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self._session = onnxruntime.InferenceSession(str(fetch(BODY, folder)), options,
                                                     providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name

    def __call__(self, crop: np.ndarray) -> np.ndarray:
        rgb = cv2.resize(crop, BODY_SIZE, interpolation=cv2.INTER_LINEAR)[..., ::-1]
        batch = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], np.float32)
        return unit(self._session.run(None, {self._input: batch})[0])


class FaceEncoder:
    """Face: picture of one person -> unit vector, or None without a clear face."""

    model = FACE.name

    def __init__(self, folder: Path) -> None:
        self._finder = cv2.FaceDetectorYN.create(str(fetch(FACE_FINDER, folder)), "", (320, 320), MIN_FACE_SCORE)
        self._encoder = cv2.FaceRecognizerSF.create(str(fetch(FACE, folder)), "")

    def __call__(self, crop: np.ndarray) -> np.ndarray | None:
        head = np.ascontiguousarray(crop[: max(int(crop.shape[0] * HEAD_PART), 1)])
        if head.shape[1] < MIN_FACE_PIXELS or head.shape[0] < MIN_FACE_PIXELS:
            return None
        self._finder.setInputSize((head.shape[1], head.shape[0]))
        faces = self._finder.detect(head)[1]
        if faces is None or len(faces) != 1:  # two faces: can't tell whose is whose
            return None
        face = faces[0]
        right_eye, left_eye, nose = face[4:6], face[6:8], face[8:10]
        eyes = float(np.linalg.norm(left_eye - right_eye))
        if face[2] < MIN_FACE_PIXELS or eyes < 1:
            return None
        if abs(float(nose[0] - (right_eye[0] + left_eye[0]) / 2)) > MAX_FACE_TURN * eyes:
            return None
        return unit(self._encoder.feature(self._encoder.alignCrop(head, face)))
