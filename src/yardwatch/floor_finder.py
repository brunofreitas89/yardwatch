"""Find ground surfaces (driveway, lawn, path, paving, indoor floor) in one frame.

Used only by the area editor, when asked: the model is loaded, run once and
released, so it costs nothing while watching.

The model is Ultralytics' YOLO26l semantic segmentation trained on ADE20K, which
has named ground classes both outdoors and indoors. It names every ground pixel
in one pass, where click-to-segment models (SAM) tend to return a single slab of
a paved surface. Its weak spot is telling hard surfaces apart (one gravel drive
can be part "road", part "earth"), so small patches are merged into the surface
around them and the names shown are only hints.
"""

from __future__ import annotations

import gc
import hashlib
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

MODEL_NAME = "yolo26l-sem-ade20k.pt"
MODEL_MB = 36
MODEL_URL = f"https://github.com/ultralytics/assets/releases/download/v8.4.0/{MODEL_NAME}"
# As published with the release; the download is rejected if it differs.
MODEL_SHA256 = "65ecf5868462685379ef9ef4f1c484867980c3736cd299cf0665b2d25c49235d"
IMGSZ = 512            # the size it was trained at; larger was no better on test scenes

# ADE20K class -> what the editor calls it.
GROUND = {
    "grass": "lawn", "field": "lawn",
    "road": "driveway/road", "runway": "driveway/road",
    "sidewalk": "paving",
    "path": "path", "dirt track": "path",
    "earth": "bare ground", "sand": "bare ground", "land": "bare ground",
    "floor": "floor", "rug": "rug",
    "stairs": "steps", "stairway": "steps", "step": "steps",
}
# Things that stand on the ground and hide it (see polygon.fill_under_objects).
# Not plants, walls or buildings: the ground really does end there.
OBJECTS = {
    "person", "car", "truck", "van", "bus", "minibike", "bicycle", "animal", "plaything",
    "table", "coffee table", "chair", "armchair", "swivel chair", "seat", "sofa", "bench",
    "stool", "ottoman", "box", "bag", "basket", "barrel", "ashcan", "pot", "ball",
    "pole", "streetlight", "column", "signboard",
}
MERGE_BELOW = 0.01    # patches under this fraction of the frame join their neighbour
DROP_BELOW = 0.003    # isolated patches under this are ignored


@dataclass
class Surface:
    label: str
    mask: np.ndarray


@dataclass
class FloorScan:
    surfaces: list[Surface]     # don't overlap; largest first
    objects: np.ndarray         # things standing on the ground


def surfaces_from_classes(class_map: np.ndarray, names: dict[int, str]) -> FloorScan:
    """Per-pixel class ids -> separate, clickable ground surfaces."""
    labels = sorted(set(GROUND.values()))
    ground = np.zeros(class_map.shape, np.uint8)  # 0 = not ground, else 1 + index into labels
    objects = np.zeros(class_map.shape, bool)
    for i in np.unique(class_map):
        name = names.get(int(i), "")
        if name in GROUND:
            ground[class_map == i] = 1 + labels.index(GROUND[name])
        elif name in OBJECTS:
            objects |= class_map == i

    # One id per connected patch of one label.
    patches = np.zeros(class_map.shape, np.int32)
    kind = [0]
    for value in np.unique(ground[ground > 0]):
        n, cc = cv2.connectedComponents((ground == value).astype(np.uint8), connectivity=4)
        patches[cc > 0] = cc[cc > 0] + len(kind) - 1
        kind += [int(value)] * (n - 1)

    # Merge small patches, smallest first, into the neighbour they share most border with.
    # A heap isn't needed: one pass in size order settles everything that matters.
    area = np.bincount(patches.ravel(), minlength=len(kind))
    limit = MERGE_BELOW * class_map.size
    ring = np.ones((3, 3), np.uint8)
    for i in sorted(range(1, len(kind)), key=lambda k: area[k]):
        if area[i] >= limit:
            continue
        ys, xs = np.nonzero(patches == i)
        if not len(ys):
            continue
        window = (slice(max(0, ys.min() - 1), ys.max() + 2), slice(max(0, xs.min() - 1), xs.max() + 2))
        local = patches[window]
        mine = local == i
        around = local[(cv2.dilate(mine.astype(np.uint8), ring) > 0) & ~mine]
        around = around[around > 0]
        if len(around):
            into = int(np.bincount(around).argmax())
            local[mine] = into
            area[into] += area[i]
            area[i] = 0

    # Merging can leave two patches of one label touching: label them afresh.
    merged = np.asarray(kind, np.uint8)[patches]
    surfaces = []
    for value in np.unique(merged[merged > 0]):
        n, cc, stats, _ = cv2.connectedComponentsWithStats((merged == value).astype(np.uint8), connectivity=4)
        surfaces += [Surface(labels[value - 1], cc == k) for k in range(1, n)
                     if stats[k, cv2.CC_STAT_AREA] >= DROP_BELOW * class_map.size]
    surfaces.sort(key=lambda s: -int(s.mask.sum()))
    return FloorScan(surfaces, objects)


class DownloadError(RuntimeError):
    """The model file couldn't be fetched, or wasn't the published one."""


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ensure_weights(folder: Path) -> Path:
    """Path to the model file, downloading it the first time.

    A file that's already there is checked too (about 20 ms), so a damaged one
    is replaced instead of failing every time.
    """
    path = Path(folder) / MODEL_NAME
    if path.exists() and _sha256(path) != MODEL_SHA256:
        log.warning("%s is damaged; downloading it again", path)
        path.unlink()
    if not path.exists():
        from torch.hub import download_url_to_file

        path.parent.mkdir(parents=True, exist_ok=True)
        log.info("downloading %s (%d MB)", MODEL_NAME, MODEL_MB)
        # Writes to a temporary file and moves it into place only if the hash matches.
        try:
            download_url_to_file(MODEL_URL, str(path), hash_prefix=MODEL_SHA256, progress=False)
        except Exception as e:
            raise DownloadError(f"could not download {MODEL_NAME}: {e}") from e
    return path


def find_floor(frame: np.ndarray, models_folder: Path, device: str = "auto",
               cancelled: Callable[[], bool] = lambda: False) -> FloorScan:
    """Load the model, segment one BGR frame, and release the model's memory.

    Raises if the model can't be downloaded or run; the editor reports that and
    carries on with manual drawing.
    """
    weights = ensure_weights(models_folder)
    if cancelled():  # don't load a model nobody is waiting for, next to live detection
        raise InterruptedError("cancelled")
    import torch
    from ultralytics import YOLO

    from .detector import pick_device

    chosen = pick_device(device)
    model = result = None
    try:
        model = YOLO(str(weights))
        try:
            result = model.predict(frame, imgsz=IMGSZ, device=chosen, verbose=False)[0]
        except Exception:
            if chosen == "cpu":
                raise
            log.exception("floor model failed on %s; trying the CPU", chosen)
            model = YOLO(str(weights))
            result = model.predict(frame, imgsz=IMGSZ, device="cpu", verbose=False)[0]
        class_map = result.semantic_mask.data.cpu().numpy().squeeze()
        names = dict(result.names)
    finally:
        # The model and its predictor refer to each other, so collect explicitly.
        del model, result
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    return surfaces_from_classes(class_map, names)
