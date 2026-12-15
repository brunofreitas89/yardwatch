"""Person detector + tracker: ultralytics YOLO (track mode, ByteTrack) ->
supervision Detections (class 0 only, with `tracker_id` set for tracked people)."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import supervision as sv

log = logging.getLogger(__name__)

PERSON_CLASS_ID = 0
TRACKER_CONFIG = Path(__file__).with_name("trackers") / "bytetrack.yaml"


def pick_device(requested: str) -> str:
    import torch

    if requested in ("auto", "mps"):
        if torch.backends.mps.is_available():
            return "mps"
        if requested == "mps":
            log.warning("MPS requested but not available; falling back to CPU")
    return "cpu"


class PersonDetector:
    def __init__(self, model_path: str, confidence: float, imgsz: int, device: str = "auto") -> None:
        from ultralytics import YOLO

        p = Path(model_path)
        if p.parent != Path(".") and not p.exists():
            # ultralytics downloads official weights into the given path's folder.
            p.parent.mkdir(parents=True, exist_ok=True)
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.imgsz = imgsz
        self.device = pick_device(device)
        self._warmup()
        self.reset_tracks()
        log.info("model loaded path=%s device=%s", model_path, self.device)

    def _warmup(self) -> None:
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        try:
            self._predict(dummy)
        except Exception:
            if self.device == "cpu":
                raise
            log.exception("inference failed on %s; falling back to CPU", self.device)
            self.device = "cpu"
            self._predict(dummy)

    def _predict(self, frame: np.ndarray):
        # persist=True keeps track IDs across calls (one stream per detector).
        return self.model.track(
            frame,
            persist=True,
            tracker=str(TRACKER_CONFIG),
            classes=[PERSON_CLASS_ID],
            conf=self.confidence,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )[0]

    def reset_tracks(self) -> None:
        """Forget all track IDs (e.g. after warmup or a source change)."""
        predictor = getattr(self.model, "predictor", None)
        for tracker in getattr(predictor, "trackers", None) or []:
            tracker.reset()

    def detect(self, frame: np.ndarray) -> sv.Detections:
        detections = sv.Detections.from_ultralytics(self._predict(frame))
        # Defensive: keep persons only even if the class filter is bypassed.
        return detections[detections.class_id == PERSON_CLASS_ID]
