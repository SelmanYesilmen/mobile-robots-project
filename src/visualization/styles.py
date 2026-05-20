"""Tüm grafiklere ortak stil. Spec §12.1."""
import matplotlib.pyplot as plt

from src.config import FIGURE_DPI


def setup_plot(ax, title: str, xlabel: str, ylabel: str, legend_loc: str = 'best'):
    """Tüm grafiklere ortak stil uygula (başlık, eksen, birim, legend)."""
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, alpha=0.3)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc=legend_loc, fontsize=9)
    ax.tick_params(labelsize=9)


def configure_axis_equal(ax, world_size):
    """Dunya gorselleri icin kare aspect ratio."""
    ax.set_xlim(0, world_size[0])
    ax.set_ylim(0, world_size[1])
    ax.set_aspect('equal')
