"""Digitize the 50 data markers from the reference CW_ODMR_live_loop_XXX.png plots.

The reference PNGs are matplotlib figures (dpi=300) with:
  * data line/markers colour #2E86AB (alpha 0.85)  -> RGB ~ (77,152,183) on white
  * Lorentz fit colour #A23B72
  * y ticks every 0.02, x ticks every 20 MHz (2800..2940)
  * a grey dashed axhline at the flat baseline (1.000000)

Approach: locate the axes spines and tick marks to build the pixel<->data map,
build a "blueness" mask, correlate it with a disk template matching the marker
size, and take the arg-max along each expected marker column.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

FREQS = np.linspace(2800.0, 2940.0, 50)


def _runs(idx: np.ndarray) -> list[float]:
    """Group consecutive integer indices and return the centre of each run."""
    if idx.size == 0:
        return []
    splits = np.where(np.diff(idx) > 1)[0] + 1
    return [float(g.mean()) for g in np.split(idx, splits)]


def _disk(r: int) -> np.ndarray:
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (yy ** 2 + xx ** 2) <= r * r


def _legend_box(a: np.ndarray, g: dict):
    """Bounding box (rows, cols) of the lower-left legend frame (light grey, rounded)."""
    sub = a[g["top"]:g["bottom"], g["left"]:g["right"]]
    lg = (np.abs(sub - 204).max(2) < 6)  # legend edge colour 0.8 grey
    # the legend sits in the lower-left quadrant
    h, w = lg.shape
    q = lg[h // 2:, : w // 2]
    rows = np.where(q.sum(1) > 0.5 * q.sum(1).max())[0]
    cols = np.where(q.sum(0) > 0.5 * q.sum(0).max())[0]
    if rows.size < 2 or cols.size < 2:
        return None
    return (g["top"] + h // 2 + rows.min(), g["top"] + h // 2 + rows.max(),
            g["left"] + cols.min(), g["left"] + cols.max())


def axes_geometry(a: np.ndarray) -> dict:
    dark = a.sum(2) < 150
    colc = dark.sum(0)
    rowc = dark.sum(1)
    vcols = np.where(colc > 0.6 * a.shape[0] * 0.8)[0]
    hrows = np.where(rowc > 0.6 * a.shape[1] * 0.8)[0]
    left = int(vcols[vcols < a.shape[1] // 2].min())
    right = int(vcols[vcols > a.shape[1] // 2].max())
    top = int(hrows[hrows < a.shape[0] // 2].min())
    bottom = int(hrows[hrows > a.shape[0] // 2].max())
    # y ticks: dark pixels in the strip just left of the left spine
    strip = dark[top:bottom + 1, left - 12:left - 2].all(1)
    yticks = [top + r for r in _runs(np.where(strip)[0])]
    strip = dark[bottom + 3:bottom + 12, left:right + 1].all(0)
    xticks = [left + c for c in _runs(np.where(strip)[0])]
    return dict(left=left, right=right, top=top, bottom=bottom, yticks=yticks, xticks=xticks)


def baseline_row(a: np.ndarray, g: dict) -> float:
    """Row of the grey dashed axhline (y = 1.0) -- used to anchor tick values."""
    sub = a[g["top"] + 3:g["bottom"] - 3, g["left"] + 3:g["right"] - 3]
    grey = (np.abs(sub[:, :, 0] - 170) < 12) & (np.abs(sub[:, :, 1] - 170) < 12) & (np.abs(sub[:, :, 2] - 170) < 12)
    cnt = grey.sum(1)
    rows = np.where(cnt > 0.5 * cnt.max())[0]
    return g["top"] + 3 + float(np.mean(rows))


def digitize(png: Path) -> dict:
    a = np.asarray(Image.open(png).convert("RGB")).astype(float)
    g = axes_geometry(a)
    # x map from x ticks (2800..2940 step 20)
    xt = np.array(g["xticks"])
    assert len(xt) == 8, f"expected 8 x ticks, got {len(xt)}"
    xv = np.arange(2800, 2941, 20.0)
    bx = np.polyfit(xv, xt, 1)
    # y map from y ticks (step 0.02), anchored on the y=1.0 baseline line
    yt = np.array(g["yticks"])
    y1 = baseline_row(a, g)
    k1 = int(np.argmin(np.abs(yt - y1)))
    assert abs(yt[k1] - y1) < 3, "baseline does not coincide with a tick"
    yv = 1.0 - 0.02 * (np.arange(len(yt)) - k1)  # rows increase downward
    by = np.polyfit(yv, yt, 1)
    res_y = yt - np.polyval(by, yv)
    assert np.abs(res_y).max() < 1.0, f"y ticks not equally spaced: {res_y}"

    # blueness mask (data line + markers, also the faded ones behind the text box)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    blue = np.clip((B - R) / (171 - 46), 0, 1) * ((B - R) > 10) * (B > G)
    blue[: g["top"] + 2] = 0
    blue[g["bottom"] - 1:] = 0
    blue[:, : g["left"] + 2] = 0
    blue[:, g["right"] - 1:] = 0
    # Pass 1: blue-only mask -> close small holes (text over faded markers) -> open with
    # a disk wider than the ~6 px data line but narrower than the ~27 px markers, so only
    # marker blobs survive; take blob centroids.
    # Pass 2 (columns still missing): overlays drawn on top of markers (Lorentz fit
    # #A23B72, grey baseline) cut blobs apart, so treat overlay pixels as fill, but accept
    # only blobs whose area / bbox look like one marker.
    purple = ((R - B) > 25) & ((R - G) > 40)
    greyl = (np.abs(R - G) < 8) & (np.abs(G - B) < 8) & (R > 120) & (R < 235)
    xs_pix = np.polyval(bx, FREQS)
    legend = _legend_box(a, g)

    def blobs(m):
        m = ndimage.binary_closing(m, structure=_disk(2))
        m = ndimage.binary_opening(m, structure=_disk(6))
        lab, n = ndimage.label(m)
        idx = np.arange(1, n + 1)
        cyx = np.array(ndimage.center_of_mass(m, lab, idx)).reshape(-1, 2)
        area = np.asarray(ndimage.sum(m, lab, idx))
        sl = ndimage.find_objects(lab)
        hw = np.array([(s_[0].stop - s_[0].start, s_[1].stop - s_[1].start) for s_ in sl]).reshape(-1, 2)
        if legend is not None:
            r0, r1, c0, c1 = legend
            inleg = (cyx[:, 0] > r0) & (cyx[:, 0] < r1) & (cyx[:, 1] > c0) & (cyx[:, 1] < c1)
            cyx, area, hw = cyx[~inleg], area[~inleg], hw[~inleg]
        return cyx, area, hw

    base = blue > 0.08
    p1 = blobs(base)
    p2 = blobs(base | purple | greyl)
    found = []
    for xp in xs_pix:
        cyx, area, hw = p1
        cand = np.where(np.abs(cyx[:, 1] - xp) < 12)[0]
        found.append((cyx[cand[np.argmax(area[cand])]], area[cand].max(), 1) if cand.size else None)
    ref_area = np.median([f[1] for f in found if f is not None])
    for k, xp in enumerate(xs_pix):
        if found[k] is not None:
            continue
        cyx, area, hw = p2
        cand = np.where((np.abs(cyx[:, 1] - xp) < 12) & (area > 0.7 * ref_area) & (area < 1.4 * ref_area)
                        & (hw.max(1) < 40))[0]
        if cand.size == 1:
            found[k] = (cyx[cand[0]], area[cand[0]], 2)
    out = []
    for f, fd in zip(FREQS, found):
        if fd is None:
            out.append(dict(freq=float(f), contrast=float("nan"), n_blobs=0, area=0.0, pass_=0))
        else:
            out.append(dict(freq=float(f), contrast=float((fd[0][0] - by[1]) / by[0]), n_blobs=1,
                            area=float(fd[1]), pass_=fd[2]))
    return dict(png=str(png), geometry=g, ypix_per_unit=float(by[0]),
                points=out)


def main(argv: list[str]) -> None:
    pngs = [Path(p) for p in argv[1:-1]]
    outp = Path(argv[-1])
    res = {}
    for p in pngs:
        d = digitize(p)
        loop = int(p.stem.split("_")[-1])
        res[loop] = d
        nb = [q["n_blobs"] for q in d["points"]]
        ar = [q["area"] for q in d["points"]]
        print(f"loop {loop:2d}: ypix/unit={d['ypix_per_unit']:.1f}  blobs/col min={min(nb)} max={max(nb)}  "
              f"area min={min(ar):.0f} max={max(ar):.0f}  legend={_legend_box(np.asarray(Image.open(p).convert('RGB')).astype(float), d['geometry'])}")
    outp.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv)
