#!/usr/bin/env python
"""One complete summary figure of a CW-ODMR run (96x96 field of view).

Row 1 (images of the whole field of view)
  a  PL image (mean counts of all frames)
  b  resonance-frequency map, shown as f0 - median(f0)   (diverging, grey = median)
  c  FWHM map                                           (sequential)
  d  contrast-depth map                                 (sequential)
Row 2 (spectra / numbers)
  e  whole-image spectrum after all loops + Lorentz fit, fit window shaded, numbers vs reference PNG
  f  three example pixels (marked P1-P3 on b) with their fits
  g  whole-image peak position vs number of loops: reproduced vs reference PNG boxes
  h  whole-image FWHM vs number of loops: reproduced vs reference PNG boxes

usage: python final_figure.py --results RESULTS_DIR --raw RAW_DIR --reference reference_from_png.json --out FIG.png
       [--maps other_engine_maps.npz]  (keys peak_MHz, fwhm_MHz, depth_pct, offset, amplitude, ok)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cw_io  # noqa: E402
from cw_fit import HALF_WINDOW_MHZ, lorentz_dip  # noqa: E402

# reference palette (dataviz skill, light mode)
TEXT, TEXT2, GRID, SURF = "#191919", "#666666", "#e3e3e3", "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894"]           # categorical slots 1-3 (validated all-pairs)
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ)
DIV_CMAP = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#0e3d7e", "#338ced", "#9dc8f7", "#efefef", "#f6a4a4", "#ec4647", "#a51f20"])

L10N = {
    "zh": dict(
        title="CW-ODMR 完整结果 · 96×96 视场 · 由原始 TIFF 帧复现（累加 {L} 个 loop）",
        a="a  荧光强度 (PL) 图", a_cb="平均计数 (ADU)",
        b="b  共振频率图  f₀ − 中位数", b_cb="Δf₀ (MHz)，中位数 = {m:.3f} MHz",
        c="c  线宽 FWHM 图", c_cb="FWHM (MHz)",
        d="d  对比度深度图", d_cb="深度 (%)",
        e="e  整图谱线（累加 {L} 个 loop；峰位/FWHM 单位 MHz，深度 %）", e_data="数据（整图）", e_fit="洛伦兹拟合", e_win="拟合窗口 ±50 MHz",
        e_box="复现 / 参考PNG\n峰位 {p:.3f} / {pr:.3f}\n深度 {d:.3f} / {dr:.3f}\nFWHM {w:.3f} / {wr:.3f}",
        f="f  单像素谱线（位置见 b；点 = 数据，线 = 拟合）", f_fit="拟合",
        g="g  峰位随 loop 数收敛", h="h  FWHM 随 loop 数收敛",
        rep="复现", ref="参考 PNG 标注", xl_loop="累加 loop 数", xl_f="微波频率 (MHz)",
        yl_c="对比度  Σ信号 / Σ参考", yl_p="峰位 (MHz)", yl_w="FWHM (MHz)",
        foot="拟合：y = c − A·(w/2)²/((f−f₀)²+(w/2)²)，每个像素只用 |f − f(argmin)| ≤ 50 MHz 的点；深度 = A/c。"
             "  像素拟合成功 {ok}/{n}。",
    ),
    "en": dict(
        title="CW-ODMR full result · 96×96 field of view · reproduced from raw TIFF frames ({L} loops)",
        a="a  PL image", a_cb="mean counts (ADU)",
        b="b  resonance frequency  f₀ − median", b_cb="Δf₀ (MHz), median = {m:.3f} MHz",
        c="c  FWHM map", c_cb="FWHM (MHz)",
        d="d  contrast depth map", d_cb="depth (%)",
        e="e  whole image, {L} loops (peak/FWHM in MHz, depth in %)", e_data="data (whole image)", e_fit="Lorentz fit", e_win="fit window ±50 MHz",
        e_box="repro / ref. PNG\npeak {p:.3f} / {pr:.3f}\ndepth {d:.3f} / {dr:.3f}\nFWHM {w:.3f} / {wr:.3f}",
        f="f  single pixels (see b; dots = data, lines = fit)", f_fit="fit",
        g="g  peak position vs loops", h="h  FWHM vs loops",
        rep="reproduced", ref="reference PNG box", xl_loop="loops accumulated", xl_f="MW frequency (MHz)",
        yl_c="contrast  Σsignal / Σreference", yl_p="peak (MHz)", yl_w="FWHM (MHz)",
        foot="Fit: y = c − A·(w/2)²/((f−f₀)²+(w/2)²) on points with |f − f(argmin)| ≤ 50 MHz per pixel; depth = A/c."
             "  Pixel fits ok {ok}/{n}.",
    ),
}


def style_axes(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def image_panel(fig, ax, img, cmap, title, cb_label, norm=None, vlim=None):
    kw = dict(cmap=cmap, interpolation="nearest", origin="upper")
    if norm is not None:
        kw["norm"] = norm
    elif vlim is not None:
        kw["vmin"], kw["vmax"] = vlim
    im = ax.imshow(img, **kw)
    ax.set_title(title, loc="left", fontsize=11, color=TEXT, fontweight="bold")
    ax.set_xticks([0, 47, 95])
    ax.set_yticks([0, 47, 95])
    ax.tick_params(colors=TEXT2, labelsize=8, length=2)
    for s in ax.spines.values():
        s.set_color(GRID)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(cb_label, color=TEXT2, fontsize=9)
    cb.ax.tick_params(colors=TEXT2, labelsize=8)
    cb.outline.set_edgecolor(GRID)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--maps", help="optional per-pixel maps npz from another engine")
    ap.add_argument("--lang", choices=["zh", "en", "auto"], default="auto")
    ap.add_argument("--font", help="path to a CJK .ttf/.otf, loaded for this process only (system fonts untouched)")
    a = ap.parse_args()

    cjk_family = None
    if a.font:
        fm.fontManager.addfont(a.font)
        cjk_family = fm.FontProperties(fname=a.font).get_name()
        fp = Path(a.font)
        for bold in fp.parent.glob(fp.stem.split("-")[0] + "-Bold" + fp.suffix):   # e.g. NotoSansSC-Bold.ttf
            fm.fontManager.addfont(str(bold))
    else:
        for name in ("Noto Sans SC", "Noto Sans CJK SC", "Source Han Sans SC", "WenQuanYi Micro Hei"):
            if any(f.name == name for f in fm.fontManager.ttflist):
                cjk_family = name
                break
    lang = ("zh" if cjk_family else "en") if a.lang == "auto" else a.lang
    if lang == "zh" and not cjk_family:
        raise SystemExit("--lang zh needs a CJK font (pass --font PATH)")
    T = L10N[lang]
    plt.rcParams.update({"font.family": [cjk_family, "DejaVu Sans"] if lang == "zh" else ["DejaVu Sans"],
                         "axes.unicode_minus": False, "text.color": TEXT, "axes.labelcolor": TEXT2})

    res = Path(a.results)
    rj = json.loads((res / "results.json").read_text())
    ref = json.loads(Path(a.reference).read_text())["loops"]
    freqs = np.load(res / "freqs_MHz.npy")
    cube_all = np.load(res / "pixel_contrast_cumulative.npy").astype(np.float64)   # (L, N, H, W)
    L = cube_all.shape[0]
    cube = cube_all[-1]
    maps = dict(np.load(a.maps)) if a.maps else dict(np.load(res / f"pixel_fit_loop{L:03d}.npz"))
    ok = maps["ok"].astype(bool)
    whole_csv = np.loadtxt(res / "spectra_whole_image_cumulative.csv", delimiter=",", skiprows=1)
    whole = whole_csv[:, 1:].T                                                  # (L, N)
    fits = [r["fit"] for r in rj["whole_image"]]
    loops = [r["loop"] for r in rj["whole_image"]]
    ds = cw_io.load_dataset(a.raw)
    pl = ds.frames.astype(np.float64).mean(axis=(0, 1))

    fig = plt.figure(figsize=(20, 10.5), facecolor=SURF)
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1], hspace=0.38, wspace=0.32,
                          left=0.045, right=0.985, top=0.9, bottom=0.1)

    # ---------------- row 1: images ----------------
    ax = fig.add_subplot(gs[0, 0])
    image_panel(fig, ax, pl, LinearSegmentedColormap.from_list("grey", ["#111111", "#f5f5f5"]), T["a"], T["a_cb"])

    f0 = np.where(ok, maps["peak_MHz"], np.nan)
    med = float(np.nanmedian(f0))
    dev = f0 - med
    lim = float(np.nanpercentile(np.abs(dev), 99))
    axb = fig.add_subplot(gs[0, 1])
    image_panel(fig, axb, dev, DIV_CMAP, T["b"], T["b_cb"].format(m=med), norm=TwoSlopeNorm(0.0, -lim, lim))

    for k, (key, title, cbl) in enumerate((("fwhm_MHz", T["c"], T["c_cb"]), ("depth_pct", T["d"], T["d_cb"]))):
        m = np.where(ok, maps[key], np.nan)
        axm = fig.add_subplot(gs[0, 2 + k])
        image_panel(fig, axm, m, SEQ_CMAP, title, cbl, vlim=tuple(np.nanpercentile(m, [1, 99])))

    # example pixels: lowest / median / highest-depth-ish locations, chosen deterministically
    pix = [(20, 20), (48, 48), (80, 80)]
    for k, (i, j) in enumerate(pix):
        axb.plot(j, i, marker="o", ms=9, mfc="none", mec=TEXT, mew=2)
        axb.annotate(f"P{k + 1}", (j, i), xytext=(7, -7), textcoords="offset points", color=TEXT,
                     fontsize=10, fontweight="bold")

    # ---------------- row 2: spectra / numbers ----------------
    fx = np.linspace(freqs[0], freqs[-1], 1000)
    axe = fig.add_subplot(gs[1, 0])
    style_axes(axe)
    fit = fits[-1]
    fmin = freqs[int(np.argmin(whole[-1]))]
    axe.axvspan(fmin - HALF_WINDOW_MHZ, fmin + HALF_WINDOW_MHZ, color="#f2f2f2", zorder=0, label=T["e_win"])
    axe.plot(freqs, whole[-1], "o", ms=5, color=SERIES[0], label=T["e_data"], zorder=3)
    axe.plot(fx, lorentz_dip(fx, fit["offset"], fit["amplitude"], fit["peak_MHz"], fit["fwhm_MHz"]),
             "-", lw=2, color=SERIES[1], label=T["e_fit"], zorder=2)
    r13 = ref[str(loops[-1])]
    axe.text(0.985, 0.03, T["e_box"].format(p=fit["peak_MHz"], pr=r13["peak_MHz"], d=fit["depth_pct"],
                                           dr=r13["depth_pct"], w=fit["fwhm_MHz"], wr=r13["fwhm_MHz"]),
             transform=axe.transAxes, ha="right", va="bottom", fontsize=8.5, color=TEXT, linespacing=1.35,
             bbox=dict(boxstyle="round,pad=0.4", fc=SURF, ec=GRID))
    axe.set_title(T["e"].format(L=loops[-1]), loc="left", fontsize=11, fontweight="bold")
    axe.set_xlabel(T["xl_f"])
    axe.set_ylabel(T["yl_c"])
    axe.legend(loc="lower left", fontsize=8, frameon=False)

    axf = fig.add_subplot(gs[1, 1])
    style_axes(axf)
    for k, (i, j) in enumerate(pix):
        axf.plot(freqs, cube[:, i, j], "o", ms=4, color=SERIES[k], label=f"P{k + 1} ({i},{j})")
        if ok[i, j]:
            axf.plot(fx, lorentz_dip(fx, maps["offset"][i, j], maps["amplitude"][i, j], maps["peak_MHz"][i, j],
                                     maps["fwhm_MHz"][i, j]), "-", lw=1.5, color=SERIES[k])
    axf.set_title(T["f"], loc="left", fontsize=11, fontweight="bold")
    axf.set_xlabel(T["xl_f"])
    axf.set_ylabel(T["yl_c"])
    axf.legend(loc="lower left", fontsize=8, frameon=False)

    for col, key, title, yl in ((2, "peak_MHz", T["g"], T["yl_p"]), (3, "fwhm_MHz", T["h"], T["yl_w"])):
        axg = fig.add_subplot(gs[1, col])
        style_axes(axg)
        axg.plot(loops, [f[key] for f in fits], "-", lw=2, color=SERIES[0], label=T["rep"], zorder=2)
        axg.plot([int(k) for k in ref], [ref[k][key] for k in ref], "o", ms=8, mfc="none", mec=SERIES[1], mew=2,
                 label=T["ref"], zorder=3)
        axg.set_title(title, loc="left", fontsize=11, fontweight="bold")
        axg.set_xlabel(T["xl_loop"])
        axg.set_ylabel(yl)
        axg.set_xticks(loops)
        axg.ticklabel_format(axis="y", useOffset=False)
        axg.legend(loc="best", fontsize=8, frameon=False)

    fig.suptitle(T["title"].format(L=loops[-1]), x=0.045, ha="left", fontsize=15, fontweight="bold", color=TEXT)
    fig.text(0.045, 0.03, T["foot"].format(ok=int(ok.sum()), n=ok.size), fontsize=9, color=TEXT2)
    fig.savefig(a.out, dpi=130, facecolor=SURF)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
