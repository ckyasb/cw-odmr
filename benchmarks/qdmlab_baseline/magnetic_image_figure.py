#!/usr/bin/env python
"""Final figure: the complete magnetic image of one QDM field of view from the GPU-resident pipeline,
compared with the CPU versions of unmodified qdmpy-core and with QDMlab's own result.

Sample: QDMlab Dataverse 'dipole_inversion/Spherule_IRM1T', 1200x1920 camera pixels.
  row 1  magnetic image from the GPU pipeline: optical image, B111 remanent, reconstructed Bz, spherule zoom
  row 2  checks: QDMlab's own 1x1 result, the CPU (scipy) result, GPU pipeline - CPU, pixels that disagree
         with QDMlab
  row 3  end-to-end wall time of every version and the share of each stage

usage: magnetic_image_figure.py --data final_data.npz --out PNG [--font NotoSansSC.ttf] [--lang zh|en|auto]
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from scipy import ndimage  # noqa: E402

TEXT, TEXT2, GRID, SURF = "#191919", "#666666", "#e3e3e3", "#ffffff"
GPU_COL, CPU_COL = "#257de0", "#f47230"
HF_COL, MISFIT_COL = "#6a4ce2", "#f2a600"      # panel h classes; categorical slots 7 and 4, validated
STAGE_RAMP = ["#a3a3a3", "#6b6b6b", "#333333"]          # ordinal (pipeline order), validated --ordinal
STAGE_TEXT = [TEXT, SURF, SURF]
DIV = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#0e3d7e", "#338ced", "#9dc8f7", "#efefef", "#f6a4a4", "#ec4647", "#a51f20"])
GREY = LinearSegmentedColormap.from_list("grey", ["#111111", "#f5f5f5"])
FAINT = LinearSegmentedColormap.from_list("faint", ["#cfcfcf", "#ffffff"])
MAIN, MAIN_LSE, CPU_RUN = "gpu_pipeline_v3_mle", "gpu_pipeline_v3_lse", "cpu_scipy_1"
RUN_ORDER = ("gpu_pipeline_v3_mle", "gpu_pipeline_v3_lse", "gpu_pipeline_v2_mle", "orig_gpufit", "orig_gpufit_lse",
             "orig_torch_cuda", "cpu_torch_best", "cpu_scipy_w104", "cpu_scipy_1")
NEW_RUNS = ("gpu_pipeline_v3_mle", "gpu_pipeline_v3_lse", "gpu_pipeline_v2_mle")
MATCHING_ORIG = {"gpu_pipeline_v3_mle": "orig_gpufit", "gpu_pipeline_v3_lse": "orig_gpufit_lse",
                 "gpu_pipeline_v2_mle": "orig_gpufit"}
GPU_RUNS = NEW_RUNS + ("orig_gpufit", "orig_gpufit_lse", "orig_torch_cuda")
CPU_MULTI = ("cpu_torch_best", "cpu_scipy_w104")
ZOOM_ROWS, ZOOM_COLS = (470, 700), (880, 1248)    # around the spherule, same 1.6:1 aspect as the FOV

L10N = {
    "zh": dict(
        sup="单视场 QDM 磁成像：qdmpy-core 整条流程搬到 GPU 后，与 CPU 版本对比（1200×1920 像素，921.6 万条 ODMR 谱）",
        a="a  光学图像（LED）", b="b  B₁₁₁ 剩磁（GPU 全流程）", c="c  重建的 Bz（GPU 全流程）",
        d="d  磁性小球放大：Bz 与颗粒轮廓",
        e="e  参考：QDMlab 原作者结果（1×1）", f="f  B₁₁₁ 剩磁（CPU · scipy）", g="g  差值：GPU 全流程 − CPU",
        h="h  与 QDMlab 不一致的像素",
        i="i  整条流程耗时（读取 → 预处理 → 拟合 → B₁₁₁ → Bz）", j="j  各阶段占整条流程的比例",
        ut="µT", led="计数", clip="色标截断于 ±{v:.0f} µT",
        artefact="侧峰误拟合区（见 h）",
        h_hf="差约一个 ¹⁴N 超精细间距（2.16 MHz）", h_other="其他 > 0.5 MHz",
        stages=["读取 .mat + 预处理", "其余步骤（模型判断、初值、B₁₁₁/Bz）", "拟合后端本身"],
        runs={"gpu_pipeline_v3_mle": "本工作 v3 · GPU 全流程（MLE）",
              "gpu_pipeline_v3_lse": "本工作 v3 · GPU 全流程（LSE）",
              "gpu_pipeline_v2_mle": "本工作 v2 · 上一版（MLE）",
              "orig_gpufit": "原版 · GPU gpufit（MLE，库默认）", "orig_gpufit_lse": "原版 · GPU gpufit（LSE）",
              "orig_torch_cuda": "原版 · GPU torch（LSE）", "cpu_torch_best": "原版 · CPU torch（{n} 线程，LSE）",
              "cpu_scipy_w104": "原版 · CPU scipy（104 进程，LSE）", "cpu_scipy_1": "原版 · CPU scipy（单核，LSE）"},
        vs_orig="  比同估计器的原版 GPU 快 {x:.0f} 倍", vs_cpu="  比最快的 CPU 多核版本快 {x:.0f} 倍", sep="，",
        secs="时间 (s，对数轴)", diff_note="两边都是最小二乘（LSE）",
        legend_gpu="GPU：A100 80GB", legend_cpu="CPU：2× Xeon Gold 5320（52 核）",
        foot=("数据：Harvard Dataverse doi:10.7910/DVN/MPMNZI（QDMlab 测试数据，CC0），样品 Spherule_IRM1T；像素 1.175 µm（取自 QDMlab Bz_uc0.mat）。"
              "GPU 全流程：读取（nvCOMP 在 GPU 上解压）、预处理、模型判断、初值估计、拟合、B₁₁₁、Bz 全在 GPU 上，结果与原版逐像素一致。"
              "\n改进 Gpufit：只迭代未收敛的拟合、每个拟合一个线程解方程、ESR 模型的求值合并为每个拟合一个 warp 且按估计器模板化，输出与原版 Gpufit 逐位相同。"
              "本工作 MLE 行取 3 次独立进程运行的中位数、LSE 行为 1 次，均为进程内首次调用（含 CUDA 初始化）；原版各行均为独立进程、不挂分析器。"
              "\nv3 相对 v2：读取与拷贝、解压流水线重叠（锁页环形缓冲），像素中位数用样本夹逼的精确选择代替整体排序并在模型判断与初值间共用，top-3 改为行内排序，图像解析挪到 Gpufit 运行期间；输出与 v2 逐位相同。"
              "\nqdmpy-core 的输出已上下翻转以与光学图对齐。左侧强梯度区是拟合锁到 ¹⁴N 超精细侧峰的像素：原版算法本身的行为，QDMlab 结果（e）中基本没有。"),
    ),
    "en": dict(
        sup="Single-FOV QDM magnetic image: the whole qdmpy-core pipeline on the GPU vs the CPU versions "
            "(1200×1920 px, 9.216 M ODMR spectra)",
        a="a  optical image (LED)", b="b  B₁₁₁ remanent (GPU pipeline)", c="c  reconstructed Bz (GPU pipeline)",
        d="d  spherule zoom: Bz with particle outline",
        e="e  reference: original QDMlab result (1×1)", f="f  B₁₁₁ remanent (CPU · scipy)",
        g="g  difference GPU pipeline − CPU", h="h  pixels disagreeing with QDMlab",
        i="i  end-to-end wall time (read → preprocess → fit → B₁₁₁ → Bz)", j="j  share of each stage",
        ut="µT", led="counts", clip="colour scale clipped at ±{v:.0f} µT",
        artefact="side-dip mis-fits (see h)",
        h_hf="off by ~one ¹⁴N hyperfine spacing (2.16 MHz)", h_other="other > 0.5 MHz",
        stages=["read .mat + preprocess", "other steps (model detection, initial guess, B₁₁₁/Bz)",
                "fit backend itself"],
        runs={"gpu_pipeline_v3_mle": "this work v3 · GPU pipeline (MLE)",
              "gpu_pipeline_v3_lse": "this work v3 · GPU pipeline (LSE)",
              "gpu_pipeline_v2_mle": "this work v2 · previous version (MLE)",
              "orig_gpufit": "original · GPU gpufit (MLE, default)", "orig_gpufit_lse": "original · GPU gpufit (LSE)",
              "orig_torch_cuda": "original · GPU torch (LSE)",
              "cpu_torch_best": "original · CPU torch ({n} threads, LSE)",
              "cpu_scipy_w104": "original · CPU scipy (104 processes, LSE)",
              "cpu_scipy_1": "original · CPU scipy (1 core, LSE)"},
        vs_orig="  {x:.0f}× vs original GPU (same estimator)", vs_cpu="  {x:.0f}× vs fastest multi-core CPU",
        sep=", ",
        secs="time (s, log axis)", diff_note="both least squares (LSE)",
        legend_gpu="GPU: A100 80GB", legend_cpu="CPU: 2× Xeon Gold 5320 (52 cores)",
        foot=("Data: Harvard Dataverse doi:10.7910/DVN/MPMNZI (QDMlab test data, CC0), sample Spherule_IRM1T; 1.175 µm/px. "
              "GPU pipeline: read (inflated on the GPU by nvCOMP), preprocessing, model detection, initial guess, "
              "fit, B₁₁₁ and Bz all on the GPU; results match the original pixel by pixel.\n"
              "Faster Gpufit: only unfinished fits iterate, one thread per linear solve, ESR evaluation fused to one warp "
              "per fit, specialised per estimator; bitwise equal to the original Gpufit. "
              "This work: MLE = median of 3 fresh processes, LSE = 1, CUDA init included; originals: fresh processes, no profiler.\n"
              "v3 over v2: reading overlapped with copies and decoding (page-locked ring), exact pixel medians by sampled "
              "selection instead of a full sort (shared by model detection and guesses), row sort for top-3, image parsing "
              "moved under the Gpufit call; output bitwise equal to v2.\n"
              "Maps flipped up-down to register with the optical image. The left high-gradient patch is fits locked onto "
              "a ¹⁴N hyperfine side dip: behaviour of the original algorithm, largely absent from QDMlab's result (e)."),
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


def title(ax, s):
    ax.set_title(s, loc="left", fontsize=11, color=TEXT, fontweight="bold")


def map_panel(fig, ax, img, extent, ttl, cmap, norm=None, vlim=None, cb_label=None, note=None):
    kw = dict(cmap=cmap, interpolation="nearest", origin="lower", extent=extent)
    if norm is not None:
        kw["norm"] = norm
    elif vlim is not None:
        kw["vmin"], kw["vmax"] = vlim
    im = ax.imshow(img, **kw)
    title(ax, ttl)
    ax.tick_params(colors=TEXT2, labelsize=8, length=2)
    ax.set_xlabel("mm", fontsize=8, color=TEXT2, labelpad=1)
    for s in ax.spines.values():
        s.set_color(GRID)
    if cb_label:
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        cb.set_label(cb_label, color=TEXT2, fontsize=9)
        cb.ax.tick_params(colors=TEXT2, labelsize=8)
        cb.outline.set_edgecolor(GRID)
    if note:
        ax.text(0.0, -0.17, note, transform=ax.transAxes, fontsize=8, color=TEXT2, va="top")
    return im


def style_axes(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(True, axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def artefact_box(cls):
    """Bounding box (rows, cols) of the largest region where >20 % of pixels disagree with QDMlab."""
    dens = ndimage.uniform_filter((cls > 0).astype(np.float32), 51)
    lab, n = ndimage.label(dens > 0.2)
    if n == 0:
        return None
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    sl = ndimage.find_objects(lab)[int(np.argmax(sizes))]
    return sl[0], sl[1]


def particle_mask(led_sub):
    """Dark particle nearest the zoom centre (connected component of the darkest LED pixels)."""
    sm = ndimage.gaussian_filter(led_sub, 2)
    lab, n = ndimage.label(sm < np.percentile(sm, 1.5))
    if n == 0:
        return None
    cy, cx = np.array(sm.shape) / 2
    cents = ndimage.center_of_mass(np.ones_like(sm), lab, index=np.arange(1, n + 1))
    k = int(np.argmin([(y - cy) ** 2 + (x - cx) ** 2 for y, x in cents])) + 1
    return (lab == k).astype(float)


def fmt_time(t):
    if t < 20:
        return f"{t:.1f} s"
    return f"{t:.0f} s" if t < 1800 else f"{t / 3600:.1f} h"


def run_label(T, tim, k):
    label = T["runs"][k]
    return label.format(n=tim[k].get("torch_threads")) if "{n}" in label else label


def magnetic_rows(fig, gs, d, T, ext, px):
    led = d["led"]
    gpu_rem, gpu_bz = d[f"{MAIN}__rem"], d[f"{MAIN}__bz"]
    cls = d["gpu_vs_qdmlab_class"]
    lo, hi = np.percentile(led, [0.5, 99.5])
    map_panel(fig, fig.add_subplot(gs[0, 0]), led, ext, T["a"], GREY, vlim=(lo, hi), cb_label=T["led"])
    lim = float(np.ceil(np.nanpercentile(np.abs(gpu_rem), 99.5)))
    norm = TwoSlopeNorm(0.0, -lim, lim)
    ax_b = fig.add_subplot(gs[0, 1])
    map_panel(fig, ax_b, gpu_rem, ext, T["b"], DIV, norm=norm, cb_label=T["ut"], note=T["clip"].format(v=lim))
    zlim = float(np.ceil(np.nanpercentile(np.abs(gpu_bz), 99.5)))
    ax_c = fig.add_subplot(gs[0, 2])
    map_panel(fig, ax_c, gpu_bz, ext, T["c"], DIV, norm=TwoSlopeNorm(0.0, -zlim, zlim), cb_label=T["ut"],
              note=T["clip"].format(v=zlim))
    (r0, r1), (c0, c1) = ZOOM_ROWS, ZOOM_COLS
    for ax in (ax_b, ax_c):
        ax.add_patch(Rectangle((c0 * px, r0 * px), (c1 - c0) * px, (r1 - r0) * px, fill=False, ec=TEXT, lw=1.0))
    box = artefact_box(cls)
    if box is not None:
        (br0, br1), (bc0, bc1) = (box[0].start, box[0].stop), (box[1].start, box[1].stop)
        ax_b.add_patch(Rectangle((bc0 * px, br0 * px), (bc1 - bc0) * px, (br1 - br0) * px, fill=False,
                                 ec=TEXT2, lw=1.0, ls="--"))
        ax_b.text(bc0 * px + 0.02, br1 * px + 0.04, T["artefact"], fontsize=8.5, color=TEXT, va="bottom")
    ax_d = fig.add_subplot(gs[0, 3])
    sub = gpu_bz[r0:r1, c0:c1]
    zl = float(np.nanpercentile(np.abs(sub), 99.8))
    map_panel(fig, ax_d, sub, [c0 * px, c1 * px, r0 * px, r1 * px], T["d"], DIV,
              norm=TwoSlopeNorm(0.0, -zl, zl), cb_label=T["ut"])
    pm = particle_mask(led[r0:r1, c0:c1])
    if pm is not None:
        ax_d.contour(np.arange(c0, c1) * px, np.arange(r0, r1) * px, pm, levels=[0.5], colors=[TEXT],
                     linewidths=1.3)

    map_panel(fig, fig.add_subplot(gs[1, 0]), d["qdmlab_rem"], ext, T["e"], DIV, norm=norm, cb_label=T["ut"],
              note=T["clip"].format(v=lim))
    cpu_rem = d[f"{CPU_RUN}__rem"]
    map_panel(fig, fig.add_subplot(gs[1, 1]), cpu_rem, ext, T["f"], DIV, norm=norm, cb_label=T["ut"],
              note=T["clip"].format(v=lim))
    dif = d[f"{MAIN_LSE}__rem"] - cpu_rem
    dl = float(max(np.nanpercentile(np.abs(dif), 99), 1e-3))
    map_panel(fig, fig.add_subplot(gs[1, 2]), dif, ext, T["g"], DIV, norm=TwoSlopeNorm(0.0, -dl, dl),
              cb_label=T["ut"], note=T["diff_note"])
    ax_h = fig.add_subplot(gs[1, 3])
    map_panel(fig, ax_h, led, ext, T["h"], FAINT, vlim=(lo, hi))
    ax_h.imshow(np.ma.masked_where(cls == 0, cls), cmap=ListedColormap([MISFIT_COL, HF_COL]), vmin=1, vmax=2,
                interpolation="nearest", origin="lower", extent=ext)
    n = cls.size
    ax_h.legend(handles=[Patch(color=HF_COL, label=f"{T['h_hf']}  {np.sum(cls == 2) / n:.1%}"),
                         Patch(color=MISFIT_COL, label=f"{T['h_other']}  {np.sum(cls == 1) / n:.1%}")],
                loc="upper left", bbox_to_anchor=(0.0, -0.12), fontsize=8.5, frameon=False, labelcolor=TEXT)


def timing_rows(fig, gs, tim, T):
    order = [k for k in RUN_ORDER if k in tim]
    y = np.arange(len(order))[::-1]
    best_cpu = min(tim[k]["total"] for k in CPU_MULTI if k in tim)
    labels = [run_label(T, tim, k) for k in order]

    def row3_axes(spec, label_w=0.165):
        pos = spec.get_position(fig)
        return fig.add_axes([pos.x0 + label_w, pos.y0, pos.width - label_w - 0.01, pos.height])

    ax_i = row3_axes(gs[2, :2])
    style_axes(ax_i)
    for yi, k in zip(y, order):
        tot = tim[k]["total"]
        ax_i.barh(yi, tot, color=GPU_COL if k in GPU_RUNS else CPU_COL, height=0.62)
        label = fmt_time(tot)
        if k in NEW_RUNS:
            label += T["vs_orig"].format(x=tim[MATCHING_ORIG[k]]["total"] / tot) + T["sep"] + T["vs_cpu"].format(x=best_cpu / tot).strip()
        elif k in GPU_RUNS:
            label += T["vs_cpu"].format(x=best_cpu / tot)
        ax_i.text(tot * 1.12, yi, label, va="center", fontsize=9, color=TEXT,
                  fontweight="bold" if k in NEW_RUNS else "normal")
    ax_i.set_xscale("log")
    ax_i.set_xlim(1, max(v["total"] for v in tim.values()) * 30)
    ax_i.set_yticks(y)
    ax_i.set_yticklabels(labels, fontsize=9, color=TEXT)
    for lbl, k in zip(ax_i.get_yticklabels(), order):
        lbl.set_fontweight("bold" if k in NEW_RUNS else "normal")
    ax_i.set_xlabel(T["secs"], fontsize=9)
    title(ax_i, T["i"])
    ax_i.legend(handles=[Patch(color=GPU_COL, label=T["legend_gpu"]), Patch(color=CPU_COL, label=T["legend_cpu"])],
                loc="upper right", ncol=2, fontsize=9, frameon=False, labelcolor=TEXT, borderaxespad=0.2)
    ax_i.set_ylim(-0.6, len(order) + 0.1)

    ax_j = row3_axes(gs[2, 2:])
    style_axes(ax_j)
    for yi, k in zip(y, order):
        t = tim[k]
        parts = [t["read_mat"] + t["preprocess"], t["fit_other"] + t["b111_bz"], t["backend_fit"]]
        left = 0.0
        for p, col, tc in zip(parts, STAGE_RAMP, STAGE_TEXT):
            w = p / t["total"]
            ax_j.barh(yi, w, left=left, color=col, height=0.62, edgecolor=SURF, lw=2)
            text = f"{w:.0%}  {fmt_time(p)}" if w > 0.13 else f"{w:.0%}" if w > 0.05 else ""
            ax_j.text(left + w / 2, yi, text, ha="center", va="center", fontsize=8, color=tc)
            left += w
    ax_j.set_xlim(0, 1)
    ax_j.set_ylim(-0.6, len(order) + 0.1)
    ax_j.set_yticks(y)
    ax_j.set_yticklabels(labels, fontsize=9, color=TEXT)
    for lbl, k in zip(ax_j.get_yticklabels(), order):
        lbl.set_fontweight("bold" if k in NEW_RUNS else "normal")
    ax_j.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    title(ax_j, T["j"])
    ax_j.legend(handles=[Patch(color=c, label=s) for c, s in zip(STAGE_RAMP, T["stages"])], loc="upper right",
                bbox_to_anchor=(1.0, -0.1), ncol=3, fontsize=9, frameon=False, labelcolor=TEXT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--font")
    ap.add_argument("--lang", choices=["zh", "en", "auto"], default="auto")
    a = ap.parse_args()
    T = setup_font(a.font, a.lang)

    d = np.load(a.data)
    tim = {k: v for k, v in json.loads(str(d["timings_json"])).items() if not k.startswith("_")}
    px = float(d["pixel_spacing"]) * 1e3          # mm per pixel
    H, W = d["led"].shape
    ext = [0, W * px, 0, H * px]

    fig = plt.figure(figsize=(20, 15), facecolor=SURF)
    gs = fig.add_gridspec(3, 4, height_ratios=[0.78, 0.78, 1.3], hspace=0.36, wspace=0.28,
                          left=0.035, right=0.985, top=0.94, bottom=0.13)
    fig.suptitle(T["sup"], x=0.035, ha="left", fontsize=15, color=TEXT, fontweight="bold")
    magnetic_rows(fig, gs, d, T, ext, px)
    timing_rows(fig, gs, tim, T)
    fig.text(0.035, 0.008, T["foot"], fontsize=8.6, color=TEXT2, linespacing=1.5, va="bottom")
    fig.savefig(a.out, dpi=150, facecolor=SURF)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
