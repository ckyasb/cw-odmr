"""Loading of the CW-ODMR camera frames.

Layout on disk (as delivered in cw数据.7z):
    <root>/loop_001/Image1.tif ... Image100.tif
    <root>/loop_002/...
Each loop is one full frequency sweep: 2 frames per frequency point,
frame 2k-1 = signal (MW on), frame 2k = reference, k = 1..n_points.
Frames are 96x96 uint16 baseline TIFFs.

NOTE: file names must be sorted *numerically* (Image2 before Image10); a
lexical sort silently scrambles the frequency axis.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    import tifffile

    def _imread(p: Path) -> np.ndarray:
        return tifffile.imread(p)
except ImportError:  # fallback: Pillow reads 16-bit greyscale TIFF as mode "I;16"
    from PIL import Image

    def _imread(p: Path) -> np.ndarray:
        with Image.open(p) as im:
            return np.array(im)

_IMG_RE = re.compile(r"^Image(\d+)\.tiff?$", re.IGNORECASE)
_LOOP_RE = re.compile(r"^loop_(\d+)$")


@dataclass
class CWDataset:
    frames: np.ndarray          # (n_loops, 2*n_points, H, W) uint16
    loop_ids: list[int]         # e.g. [1, 2, ..., 13]
    skipped: dict[int, str]     # loop id -> reason it was not used

    @property
    def n_points(self) -> int:
        return self.frames.shape[1] // 2


def _image_files(d: Path) -> list[tuple[int, Path]]:
    items = []
    for p in d.iterdir():
        m = _IMG_RE.match(p.name)
        if m:
            items.append((int(m.group(1)), p))
    items.sort()
    return items


def load_dataset(root: str | Path, n_points: int = 50) -> CWDataset:
    root = Path(root)
    n_frames = 2 * n_points
    loops = sorted((int(m.group(1)), d) for d in root.iterdir()
                   if d.is_dir() and (m := _LOOP_RE.match(d.name)))
    if not loops:
        raise FileNotFoundError(f"no loop_XXX directories under {root}")
    stacks, ids, skipped = [], [], {}
    shape = None
    for lid, d in loops:
        files = _image_files(d)
        idx = [i for i, _ in files]
        if idx != list(range(1, n_frames + 1)):
            skipped[lid] = f"expected Image1..Image{n_frames}, found {len(files)} files"
            continue
        arr = np.stack([_imread(p) for _, p in files])
        if arr.dtype != np.uint16 or arr.ndim != 3:
            raise ValueError(f"{d}: unexpected frame dtype/shape {arr.dtype} {arr.shape}")
        if shape is None:
            shape = arr.shape
        elif arr.shape != shape:
            raise ValueError(f"{d}: frame stack shape {arr.shape} != {shape}")
        stacks.append(arr)
        ids.append(lid)
    if ids != list(range(ids[0], ids[0] + len(ids))):
        raise ValueError(f"complete loops are not contiguous: {ids}")
    for lid, why in skipped.items():
        if lid < ids[-1]:
            raise ValueError(f"loop {lid} incomplete but later loops exist: {why}")
        warnings.warn(f"skipping loop_{lid:03d}: {why}")
    return CWDataset(frames=np.stack(stacks), loop_ids=ids, skipped=skipped)
