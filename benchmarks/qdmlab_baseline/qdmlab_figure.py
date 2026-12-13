#!/usr/bin/env python
"""Overview figure: unmodified qdmpy-core vs QDMlab on the Dataverse QDMlab data + baseline timings.

usage: qdmlab_figure.py --figdata fig_data.npz --summary summary.json --out PNG
                        [--title-run TAG] [--font NotoSansSC.ttf] [--lang zh|en|auto]
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

TEXT, TEXT2, GRID, SURF = "#191919", "#666666", "#e3e3e3", "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894"]
DIV_CMAP = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#0e3d7e", "#338ced", "#9dc8f7", "#efefef", "#f6a4a4", "#ec4647", "#a51f20"])
GREY = LinearSegmentedColormap.from_list("grey", ["#111111", "#f5f5f5"])
STAGE_COLORS = ["#0e3d7e", "#6aabf1", "#f47230", "#00b894", "#999999"]
AHYP_MHZ = 2.158
OUTLIER_MHZ = 0.5

L10N = {
    "zh": dict(
        a="a  LED 图像（样品）", b="b  QDMlab：B111 剩磁", c="c  qdmpy-core：B111 剩磁",
        d="d  差值 qdmpy-core − QDMlab", ut="µT", led="计数",
        e="e  共振中心不一致的像素（|Δ| > 0.5 MHz）", e_hf="≈ 一个超精细间距（2.16 MHz）", e_other="其他",
        f="f  共振中心差值分布（4 组谱合并）", f_x="qdmpy-core − QDMlab 中心频率 (MHz)", f_y="像素数",
        f_hf="±2.158 MHz（¹⁴N 超精细）",
        g="g  基线耗时分解（未修改的 qdmpy-core，A100）", g_x="时间 (s)",
        stages=["读取 .mat (HDF5)", "预处理（合并/归一化/荧光校正）", "初值估计与结果整理",
                "后端拟合本身", "B111"],
        spectra="条谱", foot=("数据：Harvard Dataverse doi:10.7910/DVN/MPMNZI（QDMlab 测试数据，CC0），"
                             "1200×1920 像素 × 2 极性 × 2 共振支 × 51 频点。qdmpy-core 输出已翻转 y 轴以对齐 QDMlab。"),
    ),
    "en": dict(
        a="a  LED image (sample)", b="b  QDMlab: B111 remanent", c="c  qdmpy-core: B111 remanent",
        d="d  difference qdmpy-core − QDMlab", ut="µT", led="counts",
        e="e  pixels whose resonance centre disagrees (|Δ| > 0.5 MHz)", e_hf="≈ one hyperfine spacing (2.16 MHz)",
        e_other="other",
        f="f  resonance-centre differences (4 spectra groups pooled)", f_x="qdmpy-core − QDMlab centre (MHz)",
        f_y="pixels", f_hf="±2.158 MHz (¹⁴N hyperfine)",
        g="g  baseline time split (unmodified qdmpy-core, A100)", g_x="time (s)",
        stages=["read .mat (HDF5)", "preprocess (bin/normalise/fluor. corr.)", "initial guess & assembly",
                "backend fit itself", "B111"],
        spectra="spectra", foot=("Data: Harvard Dataverse doi:10.7910/DVN/MPMNZI (QDMlab test data, CC0), "
                                 "1200×1920 px × 2 polarities × 2 branches × 51 freqs. qdmpy-core output y-flipped to QDMlab."),
    ),
}


def setup_font(font, lang):
    fam = None
    if font:
        fm.fontManager.addfont(font)
        fam = fm.FontProperties(fname=font).get_name()
        fp = Path(font)
        for bold in fp.parent.glob(fp.stem.split("-")[0] + "-Bold" + fp.suffix):
            fm.fontManager.addfont(str(bold))
    lang = ("zh" if fam else "en") if lang == "auto" else lang
    if lang == "zh" and not fam:
        raise SystemExit("--lang zh needs --font")
    plt.rcParams.update({"font.family": [fam, "DejaVu Sans"] if lang == "zh" else ["DejaVu Sans"],
                         "axes.unicode_minus": False, "text.color": TEXT, "axes.labelcolor": TEXT2})
    return L10N[lang]


def image_panel(fig, ax, img, cmap, title, cb_label, norm=None, vlim=None):
    kw = dict(cmap=cmap, interpolation="nearest", origin="upper")
    if norm is not None:
        kw["norm"] = norm
    elif vlim is not None:
        kw["vmin"], kw["vmax"] = vlim
    im = ax.imshow(img, **kw)
    ax.set_title(title, loc="left", fontsize=11, color=TEXT, fontweight="bold")
    ax.tick_params(colors=TEXT2, labelsize=8, length=2)
    for s in ax.spines.values():
        s.set_color(GRID)
    cb = fig.colorbar(im, ax=ax, fraction=0.046 * img.shape[0] / img.shape[1], pad=0.02)
    cb.set_label(cb_label, color=TEXT2, fontsize=9)
    cb.ax.tick_params(colors=TEXT2, labelsize=8)
    cb.outline.set_edgecolor(GRID)
    return im


def style_axes(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def run_label(r, T):
    ds = {"dipole": "Spherule", "blank": "Blank"}.get(r["dataset"], r["dataset"])
    h, w = r["scan"]
    return f"{ds} {h}×{w} · {r['backend']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figdata", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="default", help="which config's runs to show in the timing panel")
    ap.add_argument("--font")
    ap.add_argument("--lang", choices=["zh", "en", "auto"], default="auto")
    a = ap.parse_args()
    T = setup_font(a.font, a.lang)

    d = np.load(a.figdata)
    ref_rem, ours_rem, flag = d["ref_rem"], d["ours_rem"], d["ref_flag"]
    cdiff = d["center_diff"]
    good = ~flag & np.isfinite(ref_rem) & np.isfinite(ours_rem)

    fig = plt.figure(figsize=(18, 9.6), facecolor=SURF)
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.05], hspace=0.32, wspace=0.28,
                          left=0.04, right=0.985, top=0.95, bottom=0.08)

    # row 1: maps
    ax = fig.add_subplot(gs[0, 0])
    led = d["led"]
    lo, hi = np.percentile(led, [1, 99.5])
    image_panel(fig, ax, led, GREY, T["a"], T["led"], vlim=(lo, hi))
    lim = float(np.nanpercentile(np.abs(ref_rem[good]), 99.5))
    norm = TwoSlopeNorm(0.0, -lim, lim)
    image_panel(fig, fig.add_subplot(gs[0, 1]), np.where(good, ref_rem, np.nan), DIV_CMAP, T["b"], T["ut"], norm=norm)
    image_panel(fig, fig.add_subplot(gs[0, 2]), np.where(good, ours_rem, np.nan), DIV_CMAP, T["c"], T["ut"], norm=norm)
    dif = np.where(good, ours_rem - ref_rem, np.nan)
    dl = float(np.nanpercentile(np.abs(dif), 99))
    image_panel(fig, fig.add_subplot(gs[0, 3]), dif, DIV_CMAP, T["d"], T["ut"], norm=TwoSlopeNorm(0.0, -dl, dl))

    # row 2, e: disagreement map on a faint LED background
    ax = fig.add_subplot(gs[1, 0])
    absd = np.abs(cdiff)
    dis = np.nanmax(np.where(np.isfinite(absd), absd, 0), axis=0) > OUTLIER_MHZ
    hf = np.any(np.abs(absd - AHYP_MHZ) < 0.3, axis=0) & dis
    cat = np.zeros(dis.shape, np.uint8)
    cat[dis & ~hf] = 1
    cat[hf] = 2
    ax.imshow(led, cmap=LinearSegmentedColormap.from_list("faint", ["#d9d9d9", "#ffffff"]), vmin=lo, vmax=hi,
              interpolation="nearest")
    ov = np.ma.masked_where(cat == 0, cat)
    ax.imshow(ov, cmap=ListedColormap([SERIES[0], SERIES[1]]), vmin=1, vmax=2, interpolation="nearest")
    ax.set_title(T["e"], loc="left", fontsize=11, color=TEXT, fontweight="bold")
    ax.tick_params(colors=TEXT2, labelsize=8, length=2)
    for s in ax.spines.values():
        s.set_color(GRID)
    n = dis.size
    ax.legend(handles=[Patch(color=SERIES[1], label=f"{T['e_hf']}  {hf.sum() / n:.2%}"),
                       Patch(color=SERIES[0], label=f"{T['e_other']}  {(dis & ~hf).sum() / n:.2%}")],
              loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=1, fontsize=9, frameon=False,
              labelcolor=TEXT)

    # f: histogram of centre differences
    ax = fig.add_subplot(gs[1, 1])
    style_axes(ax)
    v = cdiff[:, good].ravel()
    v = v[np.isfinite(v)]
    bins = np.linspace(-8, 8, 321)
    ax.hist(np.clip(v, -8, 8), bins=bins, histtype="stepfilled", color=SERIES[0], alpha=0.85, lw=0)
    ax.set_yscale("log")
    for s in (-1, 1):
        ax.axvline(s * AHYP_MHZ, color=SERIES[1], lw=1.2, ls="--")
    ax.text(AHYP_MHZ + 0.15, 0.97, T["f_hf"], transform=ax.get_xaxis_transform(), color=TEXT2, fontsize=9,
            va="top")
    ax.set_xlabel(T["f_x"], fontsize=10)
    ax.set_ylabel(T["f_y"], fontsize=10)
    ax.set_title(T["f"], loc="left", fontsize=11, color=TEXT, fontweight="bold")

    # g: timing split
    ax = fig.add_subplot(gs[1, 2:])
    style_axes(ax)
    ax.grid(True, axis="x", color=GRID, lw=0.8)
    ax.grid(False, axis="y")
    runs = [r for r in json.loads(Path(a.summary).read_text())
            if r["config"] == a.config or r["backend"] == "scipy"]
    order = {("dipole", 1): 0, ("dipole", 4): 1, ("blank", 4): 2}
    be_order = {"gpufit": 0, "torch": 1, "scipy": 2}
    runs.sort(key=lambda r: (order.get((r["dataset"], r["bin"]), 9), be_order[r["backend"]]))
    keys = ["read_mat", "preprocess", "fit_other", "backend_fit", "b111"]
    y = np.arange(len(runs))[::-1]
    for i, r in enumerate(runs):
        left = 0.0
        for k, col in zip(keys, STAGE_COLORS):
            w = r["stages"][k] or 0.0
            ax.barh(y[i], w, left=left, color=col, height=0.62, edgecolor=SURF, lw=1)
            left += w
        ax.text(left * 1.01 + 1, y[i], f"{r['total_s']:.0f} s · {r['n_spectra'] / 1e6:.2f} M {T['spectra']}",
                va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels([run_label(r, T) for r in runs], fontsize=9, color=TEXT)
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlim(0, max(r["total_s"] for r in runs) * 4)
    ax.set_xlabel(T["g_x"], fontsize=10)
    ax.set_title(T["g"], loc="left", fontsize=11, color=TEXT, fontweight="bold")
    ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(STAGE_COLORS, T["stages"])], loc="lower right",
              fontsize=8.5, frameon=False, ncol=1, labelcolor=TEXT)

    fig.text(0.04, 0.015, T["foot"], fontsize=8.5, color=TEXT2)
    fig.savefig(a.out, dpi=150, facecolor=SURF)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
