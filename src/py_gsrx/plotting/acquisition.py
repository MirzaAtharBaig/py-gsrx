"""Acquisition diagnostic plots.

Generates:
    - 3D surface plot of acquisition grid (Doppler × Code Phase × Power)
    - 2D heatmap of acquisition surface
    - Summary bar chart of S/N ratios across all PRNs
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from numpy.typing import NDArray

try:
    import matplotlib.pyplot as plt
    from matplotlib import cm
    from mpl_toolkits.mplot3d import Axes3D
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


def plot_acquisition_surface(
    surface: NDArray[np.float64],
    doppler_freqs_hz: NDArray[np.float64],
    code_phase_chips: NDArray[np.float64],
    prn: int,
    peak_idx: Optional[tuple[int, int]] = None,
    title_suffix: str = "",
    save_path: Optional[str] = None,
    show: bool = True,
) -> None:
    """3D surface plot of PCPS acquisition grid.

    MATLAB equivalent: The surf() plots in FGI-GSRx diagnostic mode.

    Args:
        surface: 2D array (num_doppler × num_code_phases).
        doppler_freqs_hz: Doppler frequency axis.
        code_phase_chips: Code phase axis (in chips).
        prn: Satellite PRN for title.
        peak_idx: (doppler_idx, code_idx) to mark peak.
        save_path: If given, save figure to this path.
        show: Whether to call plt.show().
    """
    if not HAS_MPL:
        raise ImportError("matplotlib required for plotting. pip install matplotlib")

    fig = plt.figure(figsize=(14, 10))

    # --- 3D Surface ---
    ax1 = fig.add_subplot(2, 2, (1, 2), projection="3d")
    D, C = np.meshgrid(doppler_freqs_hz, code_phase_chips, indexing="ij")
    surf = ax1.plot_surface(
        D / 1000.0, C, 10 * np.log10(surface + 1e-10),
        cmap=cm.viridis, alpha=0.85, linewidth=0, antialiased=True,
    )
    ax1.set_xlabel("Doppler [kHz]")
    ax1.set_ylabel("Code Phase [chips]")
    ax1.set_zlabel("Power [dB]")
    ax1.set_title(f"PRN {prn} Acquisition Surface {title_suffix}")

    if peak_idx is not None:
        d_pk, c_pk = peak_idx
        ax1.scatter(
            [doppler_freqs_hz[d_pk] / 1000.0],
            [code_phase_chips[c_pk]],
            [10 * np.log10(surface[d_pk, c_pk] + 1e-10)],
            color="red", s=100, marker="*", zorder=5,
        )

    fig.colorbar(surf, ax=ax1, shrink=0.6, label="Power [dB]")

    # --- 2D Heatmap ---
    ax2 = fig.add_subplot(2, 2, 3)
    im = ax2.imshow(
        10 * np.log10(surface.T + 1e-10),
        aspect="auto",
        origin="lower",
        extent=[
            doppler_freqs_hz[0] / 1000.0,
            doppler_freqs_hz[-1] / 1000.0,
            0, len(code_phase_chips),
        ],
        cmap=cm.hot,
    )
    ax2.set_xlabel("Doppler [kHz]")
    ax2.set_ylabel("Code Phase [samples]")
    ax2.set_title(f"PRN {prn} Heatmap")
    fig.colorbar(im, ax=ax2, label="Power [dB]")

    if peak_idx is not None:
        d_pk, c_pk = peak_idx
        ax2.plot(
            doppler_freqs_hz[d_pk] / 1000.0, c_pk,
            "c+", markersize=15, markeredgewidth=2,
        )

    # --- Doppler cut at peak code phase ---
    ax3 = fig.add_subplot(2, 2, 4)
    if peak_idx is not None:
        _, c_pk = peak_idx
        doppler_cut = 10 * np.log10(surface[:, c_pk] + 1e-10)
        ax3.plot(doppler_freqs_hz / 1000.0, doppler_cut, "b-", linewidth=1.5)
        ax3.axvline(
            doppler_freqs_hz[peak_idx[0]] / 1000.0,
            color="r", linestyle="--", label=f"Peak: {doppler_freqs_hz[peak_idx[0]]:.0f} Hz",
        )
        ax3.legend()
    ax3.set_xlabel("Doppler [kHz]")
    ax3.set_ylabel("Power [dB]")
    ax3.set_title("Doppler Cut at Peak Code Phase")
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_acquisition_summary(
    results: Dict[int, "PCPSResult"],
    threshold: float = 2.5,
    save_path: Optional[str] = None,
    show: bool = True,
) -> None:
    """Bar chart of S/N ratios across all searched PRNs.

    Args:
        results: Dict mapping PRN -> PCPSResult.
        threshold: Detection threshold line.
    """
    if not HAS_MPL:
        raise ImportError("matplotlib required")

    prns = sorted(results.keys())
    sn_ratios = [results[p].sn_ratio for p in prns]
    colors = ["green" if results[p].acquired else "red" for p in prns]

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(prns, sn_ratios, color=colors, alpha=0.7, edgecolor="black")
    ax.axhline(threshold, color="orange", linestyle="--", linewidth=2,
               label=f"Threshold = {threshold:.1f}")
    ax.set_xlabel("PRN")
    ax.set_ylabel("S/N Ratio")
    ax.set_title("Acquisition Results Summary")
    ax.set_xticks(prns)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    # Annotate acquired satellites
    for bar, prn in zip(bars, prns):
        if results[prn].acquired:
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                f"{results[prn].doppler_hz:.0f}Hz",
                ha="center", va="bottom", fontsize=7, rotation=45,
            )

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)