# -*- coding: utf-8 -*-

"""

Plotting functionality for the Ehrenfest simulation study.

"""


#### IMPORTS ####

import numpy as np
import matplotlib.pyplot as plt

from plotting_modules.plotting_config import (
    TEXTWIDTH_IN, FONT_SIZE, TICK_FONT_SIZE
)

from plotting_modules.plotting_helper_functions import apply_font_sizes


#### PLOTTING FUNCTIONS ####


def plot_central_90_bandplots_stacked_fs_bv(*,
        filt_quantiles, smooth_quantiles, true_volumes, time_series,
        wspace=0.15
    ):
    """
    Plots the central 90% band plots of the filtering and smoothing 5%,
    50% (median), and 95% quantiles. Used for the box volumes.
    """
    
    fig, axes = plt.subplots(2, 2, figsize=(TEXTWIDTH_IN, 4))
    
    true_volumes = np.vstack(true_volumes)
    
    for i in range(2):
        
        if i == 0:
            vol = "V_A"
            vol_title = r"$V^{(A)}(t)$"
        else:
            vol = "V_B"
            vol_title = r"$V^{(B)}(t)$"
        
        # Filtering quantiles
        filter_lq =     filt_quantiles.sel(volume=vol, quantile=0.05)
        filter_median = filt_quantiles.sel(volume=vol, quantile=0.5)
        filter_uq =     filt_quantiles.sel(volume=vol, quantile=0.95)
        
        # Smoothing quantiles
        smooth_lq =     smooth_quantiles.sel(volume=vol, quantile=0.05)
        smooth_median = smooth_quantiles.sel(volume=vol, quantile=0.5)
        smooth_uq =     smooth_quantiles.sel(volume=vol, quantile=0.95)
        
        # --------------------
        # Filtering
        # --------------------
        axes[i, 0].plot(
            time_series,
            true_volumes[:, i],
            label=f"True {vol}",
            color="red",
            alpha=0.7
        )
        
        axes[i, 0].plot(
            time_series,
            filter_median,
            color="green",
            label="PF median",
            alpha=0.7
        )
        
        axes[i, 0].fill_between(
            time_series,
            y1=filter_lq,
            y2=filter_uq,
            color="green",
            alpha=0.3
        )
        
        axes[i, 0].set_title(f"Filtering: {vol_title}")
        # axes[i, 0].legend()
        
        # --------------------
        # Smoothing
        # --------------------
        axes[i, 1].plot(
            time_series,
            true_volumes[:, i],
            label=f"True {vol}",
            color="red",
            alpha=0.7
        )
        
        axes[i, 1].plot(
            time_series,
            smooth_median,
            color="blue",
            label="PS median",
            alpha=0.7
        )
        
        axes[i, 1].fill_between(
            time_series,
            y1=smooth_lq,
            y2=smooth_uq,
            color="blue",
            alpha=0.3
        )
        
        axes[i, 1].set_title(f"Smoothing: {vol_title}")
        # axes[i, 1].legend()
    
    for ax in axes[-1]:
        ax.set_xlabel("time")
    
    for ax in axes[:, 0]:
        ax.set_ylabel("Rate")
    
    for ax in axes.flatten():
        ax.set_ylim(-0.1, 1.7)
    
    apply_font_sizes(fig, FONT_SIZE, TICK_FONT_SIZE)
    # plt.tight_layout()
    plt.subplots_adjust(
        # left=0.1,    # Left margin
        # right=0.9,   # Right margin
        # top=0.9,     # Top margin
        # bottom=0.1,  # Bottom margin
        wspace=wspace, # Horizontal spacing between subplots (width fraction)
        hspace=0.4     # Vertical spacing between subplots (height fraction)
    )
    plt.show()

