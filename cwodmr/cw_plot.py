"""Figures: live-style CW ODMR spectrum (same layout as the reference PNGs), comparisons, pixel maps."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from cw_fit import lorentz_dip  # noqa: E402

DATA_C = "#2E86AB"
FIT_C = "#A23B72"


def live_style_spectrum(path, freqs, y, fit: dict, loop: int, n_loops_planned: int = 100,
                        title="CW ODMR Spectrum - Reproduced (from raw TIFF frames)"):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(freqs, y, "o-", color=DATA_C, alpha=0.85, lw=2, ms=6,
            label=f"CW ODMR, loops={loop}/{n_loops_planned}")
    fx = np.linspace(freqs[0], freqs[-1], 2000)
    ax.plot(fx, lorentz_dip(fx, fit["offset"], fit["amplitude"], fit["peak_MHz"], fit["fwhm_MHz"]),
            "--", color=FIT_C, lw=2.5,
            label=f"Lorentz fit: center={fit['peak_MHz']:.2f} MHz, FWHM={fit['fwhm_MHz']:.2f} MHz")
    ax.axhline(1.0, color="grey", ls="--", alpha=0.6, label="Baseline")
    ax.axvline(fit["peak_MHz"], color=FIT_C, ls=":", alpha=0.8)
    ax.annotate(f"{fit['peak_MHz']:.2f} MHz", (fit["peak_MHz"], y.min()), xytext=(5, 0),
                textcoords="offset points", color=FIT_C, fontsize=11)
    txt = (f"Loop: {loop}/{n_loops_planned}\n"
           f"Scan: {freqs[0]/1e3:.6f}-{freqs[-1]/1e3:.6f} GHz\nPoints: {len(freqs)}\n"
           f"Peak position: {fit['peak_MHz']:.3f} MHz\nContrast depth: {fit['depth_pct']:.3f}%\n"
           f"FWHM: {fit['fwhm_MHz']:.3f} MHz\nFit window: argmin ±50 MHz ({fit['n_fit_points']} pts)")
    ax.text(0.02, 0.97, txt, transform=ax.transAxes, va="top", fontsize=11,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, edgecolor="grey"))
    ax.set_xlabel("Frequency (MHz)", fontweight="bold")
    ax.set_ylabel("Contrast: Sum(Signal) / Sum(Reference)", fontweight="bold")
    ax.set_title(title, fontweight="bold", pad=15)
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def side_by_side(path, original_png, reproduced_png, loop):
    from PIL import Image
    a = Image.open(original_png).convert("RGB")
    b = Image.open(reproduced_png).convert("RGB")
    b = b.resize((int(b.width * a.height / b.height), a.height))
    fig, axs = plt.subplots(1, 2, figsize=(20, 6.2))
    for ax, im, t in zip(axs, (a, b), (f"original live PNG (loop {loop})", "reproduced from TIFFs")):
        ax.imshow(im)
        ax.set_title(t, fontsize=14)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def overlay_digitized(path, freqs, curves, digitized: dict, loops):
    """Reproduced curves vs points digitized from the reference PNGs, plus residuals."""
    n = len(loops)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows * 2, cols, figsize=(5 * cols, 4.2 * rows),
                            gridspec_kw=dict(height_ratios=[3, 1] * rows), sharex=True)
    for k, L in enumerate(loops):
        r, c = divmod(k, cols)
        a0, a1 = axs[2 * r, c], axs[2 * r + 1, c]
        y = curves[k]
        d = np.array([p["contrast"] for p in digitized[str(L)]["points"]])
        a0.plot(freqs, y, "-", color=DATA_C, lw=1.5, label="reproduced")
        a0.plot(freqs, d, "x", color="k", ms=5, label="digitized PNG")
        a0.set_title(f"loop {L}", fontsize=11)
        a0.grid(ls=":", alpha=0.5)
        res = d - y
        a1.axhline(0, color="grey", lw=0.8)
        a1.plot(freqs, res * 1e3, "o", ms=3, color=FIT_C)
        if np.nanmax(np.abs(res[1:])) < 0.003:
            a1.set_ylim(-3, 3)
            if np.isfinite(res[0]) and abs(res[0]) >= 0.003:   # flag off-scale first point
                a1.annotate(f"2800 MHz: {res[0]*1e3:+.1f}e-3 (off scale)", (freqs[0], 2.6 * np.sign(res[0])),
                            fontsize=7, color="red", va="center")
                a1.plot(freqs[0], 2.8 * np.sign(res[0]), marker="^" if res[0] > 0 else "v", color="red", ms=5)
        a1.set_ylabel("PNG−repro\n(×1e-3)", fontsize=8)
        a1.grid(ls=":", alpha=0.5)
        if k == 0:
            a0.legend(fontsize=8, loc="lower left")
    for k in range(n, rows * cols):
        r, c = divmod(k, cols)
        axs[2 * r, c].axis("off")
        axs[2 * r + 1, c].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def pixel_maps(path, maps: dict, loop: int, whole: dict):
    keys = [("peak_MHz", "Peak position (MHz)"), ("fwhm_MHz", "FWHM (MHz)"),
            ("depth_pct", "Contrast depth (%)"), ("offset", "Offset c")]
    fig, axs = plt.subplots(1, 4, figsize=(20, 4.6))
    ok = maps["ok"]
    for ax, (k, t) in zip(axs, keys):
        m = np.where(ok, maps[k], np.nan)
        lo, hi = np.nanpercentile(m, [1, 99])
        im = ax.imshow(m, cmap="viridis", vmin=lo, vmax=hi)
        ax.set_title(f"{t}\nmedian={np.nanmedian(m):.3f}  whole-image={whole.get(k, np.nan):.3f}", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"Per-pixel Lorentz fit (96×96), cumulative loops 1..{loop}, "
                 f"fit ok: {ok.sum()}/{ok.size}", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def pixel_examples(path, freqs, cube, maps, pixels, loop):
    fig, axs = plt.subplots(1, len(pixels), figsize=(4.5 * len(pixels), 3.8), sharey=True)
    fx = np.linspace(freqs[0], freqs[-1], 1000)
    for ax, (i, j) in zip(np.atleast_1d(axs), pixels):
        ax.plot(freqs, cube[:, i, j], "o-", color=DATA_C, ms=3, lw=1)
        if maps["ok"][i, j]:
            ax.plot(fx, lorentz_dip(fx, maps["offset"][i, j], maps["amplitude"][i, j],
                                    maps["peak_MHz"][i, j], maps["fwhm_MHz"][i, j]), "--", color=FIT_C)
        ax.set_title(f"pixel ({i},{j})  f0={maps['peak_MHz'][i, j]:.2f}  "
                     f"FWHM={maps['fwhm_MHz'][i, j]:.2f}", fontsize=9)
        ax.grid(ls=":", alpha=0.5)
        ax.set_xlabel("MHz")
    np.atleast_1d(axs)[0].set_ylabel(f"contrast (loops 1..{loop})")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
