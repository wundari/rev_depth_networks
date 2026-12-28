# %%
import torch
import numpy as np
from scipy.stats import sem
from scipy.special import expit

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D

import os
from pathlib import Path

from jaxtyping import Float
from PGM.pgm import PGM
from config.config_bnn import ConfigBNN
from config.config_gcnet_lr import ConfigGCNet


# %%
class PGMPlot(PGM):

    def __init__(self, config: ConfigBNN | ConfigGCNet):

        super().__init__(config)

    def plotLine_variances_afo_dotDens(self, save_flag: bool = True):

        # load ref_stats
        ref_stats = torch.load(f"{self.pgm_dir}/ref_stats.pt", weights_only=False)
        ref_stats_static = torch.load(
            f"{self.pgm_dir}/ref_stats_static.pt", weights_only=False
        )

        # 1. spatial variance (across pixels) within each disparity map, then averaged over all disp-maps (include near and far)
        var_spatial = ref_stats["var_spatial"]  # [eye_ref, dotMatch, dotDens]

        # 2. variance within disparity category: spatially-averaged-disp_maps for each near/far disp
        var_within = ref_stats["var_within"]  # [eye_ref, dotMatch, dotDens]

        # 3. variance between disparity category: spatially-averaged-disp_map-near vs spatially-averaged-disp_map-far
        var_between = ref_stats["var_between"]  # [eye_ref, dotMatch, dotDens]

        # total var = var_spatial + var_within + var_between
        var_total = ref_stats["var_total"]  # [eye_ref, dotMatch, dotDens]

        plt.plot(var_spatial[0, 0])
        # plt.plot(var_spatial[1, 0])
        plt.plot(var_spatial[0, 1])
        # plt.plot(var_spatial[1, 1])
        plt.plot(var_spatial[0, 2])
        # plt.plot(var_spatial[1, 2])

        plt.plot(var_within[0, 0])
        plt.plot(var_within[1, 0])
        plt.plot(var_within[0, 1])
        plt.plot(var_within[1, 1])
        plt.plot(var_within[0, 2])
        plt.plot(var_within[1, 2])

        plt.plot(var_between[0, 0])
        plt.plot(var_between[1, 0])
        plt.plot(var_between[0, 1])
        plt.plot(var_between[1, 1])
        plt.plot(var_between[0, 2])
        plt.plot(var_between[1, 2])

        plt.plot(var_total[0, 0])
        # plt.plot(var_total[1, 0])
        plt.plot(var_total[0, 1])
        # plt.plot(var_total[1, 1])
        plt.plot(var_total[0, 2])

        plt.plot(var_total[1, 0])
        plt.plot(var_total[1, 1])
        plt.plot(var_total[1, 2])

    def plotLine_deltaLog_odd(self):

        # load ref_stats and w_ref
        ref_stats = torch.load(f"{pgm.pgm_dir}/ref_stats.pt", weights_only=False)
        w_ref = torch.load(f"{pgm.pgm_dir}/reference_weight.pt", weights_only=False)
        ref_stats = torch.load(f"{pgm.pgm_dir}/ref_stats_static.pt", weights_only=False)
        w_ref = torch.load(
            f"{pgm.pgm_dir}/reference_weight_static.pt", weights_only=False
        )

        # compute deltaLog, [dotMatch, dotDens, 2*n_rds_each_disp]
        deltaLog_odd = pgm.compute_deltaLog(ref_stats, w_ref)
        disp_labels = ref_stats["labels"]  # [dotMatch, dotDens, 2*n_rds_each_disp]

        n_dotMatch, n_dotDens, _ = deltaLog_odd.shape

        deltaLog_near = deltaLog_odd[disp_labels > 0].reshape(
            n_dotMatch, n_dotDens, -1
        )  # [n_rds]
        deltaLog_far = deltaLog_odd[disp_labels < 0].reshape(
            n_dotMatch, n_dotDens, -1
        )  # [n_rds]

        delta = (deltaLog_near - deltaLog_far).mean(axis=-1)
        delta_err = (deltaLog_near - deltaLog_far).var(axis=-1)

        markersize = 8
        colors = ["#6a5acd", "#00CED1", "#333333"]
        x = np.array(pgm.dotDens_list)
        for i in range(len(pgm.config.dotMatch_list)):
            y = delta[i]
            y_err = delta_err[i]

            plt.plot(
                x,
                y,
                lw=2,
                c=colors[i],
                ls="-",
            )

            # plot the marker
            plt.plot(x, y, "o", markersize=markersize, c=colors[i])
            plt.fill_between(
                x, y - y_err, y + y_err, color=colors[i], alpha=0.2, lw=0, zorder=2
            )

        stim_labels = ["aRDS", "hmRDS", "cRDS"]
        # Legend for RDS types
        stim_handles = [
            Line2D(
                [0],
                [0],
                color=c,
                lw=3,
                linestyle="-",
                label=label,
            )
            for c, label in zip(colors, stim_labels)
        ]
        # RDS type legend
        leg1 = plt.legend(
            handles=stim_handles,
            title="RDS type",
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            frameon=False,
            alignment="left",
            borderaxespad=0,
        )
        # axis.add_artist(leg1)

        # plot chance level
        plt.hlines(
            y=0.5, xmin=0.0, xmax=1.0, colors="red", linestyles="--", linewidth=2
        )

        delta = np.empty((n_dotMatch, n_dotDens), dtype=np.float32)
        for dm in range(n_dotMatch):
            for dd in range(n_dotDens):

                idx_near = np.flatnonzero(disp_labels[dm, dd] > 0)
                idx_far = np.flatnonzero(disp_labels[dm, dd] < 0)

                deltaLog_near = deltaLog_odd[dm, dd, idx_near]  # [n_rds]
                deltaLog_far = deltaLog_odd[dm, dd, idx_far]  # [n_rds]

                delta[dm, dd] = (deltaLog_near - deltaLog_far).mean()

    def plot_expected_disp(
        self,
        E_near: Float[np.ndarray, "dotMatch dotDens"],
        E_far: Float[np.ndarray, "dotMatch dotDens"],
        save_flag: bool = True,
    ):

        sns.set_theme(context="paper", style="white", font_scale=2, palette="deep")

        figsize = (16, 5)
        n_row = 1
        n_col = 2
        fig, axes = plt.subplots(nrows=n_row, ncols=n_col, figsize=figsize, sharey=True)

        dotDens = np.asarray(self.dotDens_list)
        rds_names = ["aRDS", "hmRDS", "cRDS"]

        for ax, (condition, values) in zip(
            axes,
            [("Near", E_near), ("Far", E_far)],
        ):
            for c, name in enumerate(rds_names):

                ax.plot(
                    dotDens,
                    values[c],
                    marker="o",
                    label=f"{name}",
                )

            ax.set_xlabel("Dot density")
            ax.set_title(condition)
            ax.set_xticks(dotDens)
            # ax.grid(alpha=0.2)

        axes[0].set_ylabel("Expected disparity of ROI (px)")
        axes[1].legend(fontsize=8, ncol=2)

        # Hide the right and top spines
        axes[0].spines["right"].set_visible(False)
        axes[0].spines["top"].set_visible(False)
        axes[1].spines["right"].set_visible(False)
        axes[1].spines["top"].set_visible(False)

        # Only show ticks on the left and bottom spines
        axes[0].yaxis.set_ticks_position("left")
        axes[0].xaxis.set_ticks_position("bottom")
        axes[1].yaxis.set_ticks_position("left")
        axes[1].xaxis.set_ticks_position("bottom")
        # axes.tick_params(direction='in', length=4, width=1)

        if save_flag:
            plt.savefig(
                f"{self.pgm_plot_dir}/plot_expected_disp.pdf",
                dpi=600,
                bbox_inches="tight",
            )

        # Clear the current axes.
        # plt.cla()
        # # Clear the current figure.
        # plt.clf()
        # # Closes all the figure windows.
        # plt.close("all")
        # plt.close(fig)
        # gc.collect()

    def plot_expected_disp_seeds(self, save_flag: bool = True):
        """
        Plot expected_disp averaged across all seed numbers for a given
        binocular interaction

        """

        E_near_seeds = np.empty(
            (
                len(self.config.seed_to_analyse),
                len(self.config.dotMatch_list),
                len(self.config.dotDens_list),
            ),
            dtype=np.float32,
        )
        E_far_seeds = np.empty(
            (
                len(self.config.seed_to_analyse),
                len(self.config.dotMatch_list),
                len(self.config.dotDens_list),
            ),
            dtype=np.float32,
        )

        # load expected_disp_near and far all seeds
        for s, seed in enumerate(self.config.seed_to_analyse):

            # interaction = "sum_diff"
            if self.binocular_interaction == "default":
                epoch2load, iter2load = self.config.epoch_iter_to_load_default[s]
            elif self.binocular_interaction == "bem":
                epoch2load, iter2load = self.config.epoch_iter_to_load_bem[s]
            elif self.binocular_interaction == "cmm":
                epoch2load, iter2load = self.config.epoch_iter_to_load_cmm[s]
            else:  # sum_diff
                epoch2load, iter2load = self.config.epoch_iter_to_load_sum_diff[s]
            # s = 0

            path = Path(self.save_dir, f"experiment_{seed}", f"pgm_iter_{iter2load}")
            E_near = np.load(f"{path}/expected_disp_near.npy")  # [dotMatch, dotDens]
            E_far = np.load(f"{path}/expected_disp_far.npy")

            # store to buffer
            E_near_seeds[s] = E_near
            E_far_seeds[s] = E_far

        # average across seeds, [dotMatch, dotDens]
        E_near_mean = E_near_seeds.mean(axis=0)
        E_far_mean = E_far_seeds.mean(axis=0)
        E_near_sem = sem(E_near_seeds, axis=0)
        E_far_sem = sem(E_far_seeds, axis=0)

        # start plotting
        stim_labels = ["aRDS", "hmRDS", "cRDS"]
        markersize = 8

        sns.set_theme(context="paper", style="ticks", font_scale=2, palette="deep")

        figsize = (9, 6)
        n_row = 1
        n_col = 1

        fig, axes = plt.subplots(
            nrows=n_row, ncols=n_col, figsize=figsize, sharex=True, sharey=True
        )

        fig.text(
            0.5,
            1.0,
            f"Expected disparity (interaction: {self.binocular_interaction})",
            ha="center",
            fontweight="semibold",
        )
        fig.text(-0.05, 0.5, "Expected disp [px]", va="center", rotation=90)
        fig.text(0.5, -0.04, "Dot density", ha="center")

        fig.tight_layout()
        plt.subplots_adjust(wspace=0.2, hspace=0.3)

        ## plot E_near
        colors = ["#6a5acd", "#00CED1", "#333333"]
        x = np.array(self.dotDens_list)
        for i in range(len(self.config.dotMatch_list)):
            y = E_near_mean[i]
            y_err = E_near_sem[i]

            axes.plot(
                x,
                y,
                lw=2,
                c=colors[i],
                ls="-",
            )

            # plot the marker
            axes.plot(x, y, "o", markersize=markersize, c=colors[i])

            axes.fill_between(
                x, y - y_err, y + y_err, color=colors[i], alpha=0.2, lw=0, zorder=2
            )

        ## plot E_far
        for i in range(len(self.config.dotMatch_list)):
            y = E_far_mean[i]
            y_err = E_far_sem[i]

            axes.plot(
                x,
                y,
                lw=2,
                c=colors[i],
                ls="--",
            )

            # plot the marker
            axes.plot(x, y, "o", markersize=markersize, c=colors[i])

            axes.fill_between(
                x, y - y_err, y + y_err, color=colors[i], alpha=0.2, lw=0, zorder=2
            )

        # plot zero disparity
        axes.hlines(
            y=0.0, xmin=0.0, xmax=1.0, colors="red", linestyles="--", linewidth=2
        )

        x_low = 0.0
        x_up = 1.05
        x_step = 0.1
        y_low = -15.0
        y_up = 15.5
        y_step = 5

        axes.set_xticks(np.round(np.arange(x_low, x_up, x_step), 2))
        axes.set_xticklabels(np.round(np.arange(x_low, x_up, x_step), 2))
        axes.set_yticks(np.round(np.arange(y_low, y_up, y_step), 2))
        axes.set_yticklabels(np.round(np.arange(y_low, y_up, y_step), 2))

        axes.set_xlim(x_low, x_up)
        axes.set_ylim(y_low, y_up)

        ## legend
        # one legend explaining colour (stimulus) and one explaining line style
        stim_handles = [
            Line2D(
                [0],
                [0],
                color=c,
                lw=3,
                marker="o",
                markersize=markersize,
                markeredgecolor="white",
                markeredgewidth=1.5,
            )
            for c in colors
        ]
        style_handles = [
            Line2D([0], [0], color="gray", lw=2.5, ls="-"),
            Line2D([0], [0], color="gray", lw=2.5, ls="--"),
        ]

        leg1 = axes.legend(
            stim_handles,
            stim_labels,
            title="Stimulus",
            frameon=False,
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            alignment="left",
        )
        axes.add_artist(leg1)
        axes.legend(
            style_handles,
            ["Near", "Far"],
            title="Disparity",
            frameon=False,
            loc="upper left",
            bbox_to_anchor=(1.02, 0.55),
            alignment="left",
        )

        # Hide the right and top spines
        axes.spines["right"].set_visible(False)
        axes.spines["top"].set_visible(False)

        # Only show ticks on the left and bottom spines
        axes.yaxis.set_ticks_position("left")
        axes.xaxis.set_ticks_position("bottom")

        if save_flag == 1:
            if not os.path.exists(f"{self.save_dir}/plots"):
                os.mkdir(f"{self.save_dir}/plots")
            fig.savefig(
                f"{self.save_dir}/plots/PlotLine_expected_disp_avg_seeds_{self.binocular_interaction}.pdf",
                dpi=600,
                bbox_inches="tight",
            )

    def plot_mean_disp_unweighted(self, ref_stats, save_flag: bool = True):

        n = self.config.n_rds_each_disp
        # ensure that disparity labels are non-shuffled
        assert np.all(ref_stats["labels"][..., :n] > 0)
        assert np.all(ref_stats["labels"][..., n:] < 0)
        roi_mean = ref_stats["roi_mean"]  # [reference, RDS type, density, trial]

        # average across trials (across n_rds_each_disp)
        # [reference, dotMatch, dotDens]
        mean_far = roi_mean[..., :n].mean(axis=-1)
        mean_near = roi_mean[..., n:].mean(axis=-1)

        sns.set_theme(context="paper", style="white", font_scale=2, palette="deep")

        figsize = (16, 5)
        n_row = 1
        n_col = 2
        fig, axes = plt.subplots(nrows=n_row, ncols=n_col, figsize=figsize, sharey=True)

        dotDens = np.asarray(self.dotDens_list)
        rds_names = ["aRDS", "hmRDS", "cRDS"]

        for ax, (condition, values) in zip(
            axes,
            [("Near", mean_near), ("Far", mean_far)],
        ):
            for c, name in enumerate(rds_names):

                ax.plot(
                    dotDens,
                    values[0, c],
                    marker="o",
                    label=f"{name} - left ref",
                )

                ax.plot(
                    dotDens,
                    values[1, c],
                    marker="s",
                    linestyle="--",
                    label=f"{name} - right ref",
                )

            ax.set_xlabel("Dot density")
            ax.set_title(condition)
            ax.set_xticks(dotDens)
            # ax.grid(alpha=0.2)

        axes[0].set_ylabel("Across-trial average of ROI mean (px²)")
        axes[1].legend(fontsize=8, ncol=2)

        # Hide the right and top spines
        axes[0].spines["right"].set_visible(False)
        axes[0].spines["top"].set_visible(False)
        axes[1].spines["right"].set_visible(False)
        axes[1].spines["top"].set_visible(False)

        # Only show ticks on the left and bottom spines
        axes[0].yaxis.set_ticks_position("left")
        axes[0].xaxis.set_ticks_position("bottom")
        axes[1].yaxis.set_ticks_position("left")
        axes[1].xaxis.set_ticks_position("bottom")
        # axes.tick_params(direction='in', length=4, width=1)

        if save_flag:
            plt.savefig(
                f"{self.pgm_plot_dir}/plot_mean_disp_unweighted.pdf",
                dpi=600,
                bbox_inches="tight",
            )

        # # Clear the current axes.
        # plt.cla()
        # # Clear the current figure.
        # plt.clf()
        # # Closes all the figure windows.
        # plt.close("all")
        # plt.close(fig)
        # gc.collect()

    def plot_pred_disp_variance(self, ref_stats, save_flag: bool = True):

        n = self.config.n_rds_each_disp
        # ensure that disparity labels are non-shuffled
        assert np.all(ref_stats["labels"][..., :n] > 0)
        assert np.all(ref_stats["labels"][..., n:] < 0)

        roi_mean = ref_stats["roi_mean"]  # [reference, RDS type, density, trial]

        # variance across trials (across n_rds_each_disp)
        # [reference, dotMatch, dotDens]
        var_far = roi_mean[..., :n].var(axis=-1, ddof=1)
        var_near = roi_mean[..., n:].var(axis=-1, ddof=1)

        sns.set_theme(context="paper", style="white", font_scale=2, palette="deep")

        figsize = (16, 5)
        n_row = 1
        n_col = 2
        fig, axes = plt.subplots(nrows=n_row, ncols=n_col, figsize=figsize, sharey=True)

        dotDens = np.asarray(self.dotDens_list)
        rds_names = ["aRDS", "hmRDS", "cRDS"]

        for ax, (condition, values) in zip(
            axes,
            [("Near", var_near), ("Far", var_far)],
        ):
            for c, name in enumerate(rds_names):

                ax.plot(
                    dotDens,
                    values[0, c],
                    marker="o",
                    label=f"{name} - left ref",
                )

                ax.plot(
                    dotDens,
                    values[1, c],
                    marker="s",
                    linestyle="--",
                    label=f"{name} - right ref",
                )

            ax.set_xlabel("Dot density")
            ax.set_title(condition)
            ax.set_xticks(dotDens)
            # ax.grid(alpha=0.2)

        axes[0].set_ylabel("Across-trial variance of ROI mean (px²)")
        axes[1].legend(fontsize=8, ncol=2)

        # Hide the right and top spines
        axes[0].spines["right"].set_visible(False)
        axes[0].spines["top"].set_visible(False)
        axes[1].spines["right"].set_visible(False)
        axes[1].spines["top"].set_visible(False)

        # Only show ticks on the left and bottom spines
        axes[0].yaxis.set_ticks_position("left")
        axes[0].xaxis.set_ticks_position("bottom")
        axes[1].yaxis.set_ticks_position("left")
        axes[1].xaxis.set_ticks_position("bottom")
        # axes.tick_params(direction='in', length=4, width=1)

        if save_flag:
            plt.savefig(
                f"{self.pgm_plot_dir}/plot_variance.pdf",
                dpi=600,
                bbox_inches="tight",
            )

        # # Clear the current axes.
        # plt.cla()
        # # Clear the current figure.
        # plt.clf()
        # # Closes all the figure windows.
        # plt.close("all")
        # plt.close(fig)
        # gc.collect()

    def plot_reference_weight(
        self,
        w_ref: Float[np.ndarray, "ref dotMatch dotDens"],
        static: bool = False,
        save_flag: bool = True,
    ):

        dotDens = np.asarray(self.dotDens_list)
        rds_names = ["aRDS", "hmRDS", "cRDS"]

        w_left = w_ref[0]
        w_right = w_ref[1]

        sns.set_theme(context="paper", style="white", font_scale=2, palette="deep")

        figsize = (16, 5)
        n_row = 1
        n_col = 2
        fig, axes = plt.subplots(nrows=n_row, ncols=n_col, figsize=figsize, sharey=True)

        for ax, (condition, weights) in zip(
            axes,
            [
                ("Left-reference", w_left),
                ("Right-reference", w_right),
            ],
        ):
            for c, name in enumerate(rds_names):
                ax.plot(
                    dotDens,
                    weights[c],
                    marker="o",
                    label=name,
                )

            ax.axhline(0.5, color="red", linestyle="--")

            ax.set_title(condition)
            ax.set_xlabel("Dot density")
            ax.set_ylim(0, 1)
            # ax.grid(alpha=0.2)

        axes[0].set_ylabel("Monocular weight (left-reference)")
        axes[1].legend()

        # Hide the right and top spines
        axes[0].spines["right"].set_visible(False)
        axes[0].spines["top"].set_visible(False)
        axes[1].spines["right"].set_visible(False)
        axes[1].spines["top"].set_visible(False)

        # Only show ticks on the left and bottom spines
        axes[0].yaxis.set_ticks_position("left")
        axes[0].xaxis.set_ticks_position("bottom")
        axes[1].yaxis.set_ticks_position("left")
        axes[1].xaxis.set_ticks_position("bottom")
        # axes.tick_params(direction='in', length=4, width=1)

        if save_flag:
            if static:
                plt.savefig(
                    f"{self.pgm_plot_dir}/plot_reference_weight_static.pdf",
                    dpi=600,
                    bbox_inches="tight",
                )
            else:
                plt.savefig(
                    f"{self.pgm_plot_dir}/plot_reference_weight.pdf",
                    dpi=600,
                    bbox_inches="tight",
                )

        # # Clear the current axes.
        # plt.cla()
        # # Clear the current figure.
        # plt.clf()
        # # Closes all the figure windows.
        # plt.close("all")
        # plt.close(fig)
        # gc.collect()

    def plot_reference_weights_seeds(
        self, static: bool = False, save_flag: bool = True
    ):
        """
        Plot monocular weights averaged across all seed numbers for a given
        binocular interaction

        """

        w_left_seeds = np.empty(
            (
                len(self.config.seed_to_analyse),
                len(self.config.dotMatch_list),
                len(self.config.dotDens_list),
            ),
            dtype=np.float32,
        )
        w_right_seeds = np.empty(
            (
                len(self.config.seed_to_analyse),
                len(self.config.dotMatch_list),
                len(self.config.dotDens_list),
            ),
            dtype=np.float32,
        )

        # load expected_disp_near and far all seeds
        for s, seed in enumerate(self.config.seed_to_analyse):

            # interaction = "sum_diff"
            if self.binocular_interaction == "default":
                epoch2load, iter2load = self.config.epoch_iter_to_load_default[s]
            elif self.binocular_interaction == "bem":
                epoch2load, iter2load = self.config.epoch_iter_to_load_bem[s]
            elif self.binocular_interaction == "cmm":
                epoch2load, iter2load = self.config.epoch_iter_to_load_cmm[s]
            else:  # sum_diff
                epoch2load, iter2load = self.config.epoch_iter_to_load_sum_diff[s]
            # s = 0

            # load reference weights
            path = Path(self.save_dir, f"experiment_{seed}", f"pgm_iter_{iter2load}")
            if static:
                w_ref = torch.load(
                    f"{path}/reference_weight_static.pt", weights_only=False
                )  # [2, dotMatch, dotDens]
            else:
                w_ref = torch.load(
                    f"{path}/reference_weight.pt", weights_only=False
                )  # [2, dotMatch, dotDens]

            # store to buffer
            w_left_seeds[s] = w_ref[0]
            w_right_seeds[s] = w_ref[1]

        # average across seeds, [dotMatch, dotDens]
        w_left_mean = w_left_seeds.mean(axis=0)
        w_right_mean = w_right_seeds.mean(axis=0)
        w_left_sem = sem(w_left_seeds, axis=0)
        w_right_sem = sem(w_right_seeds, axis=0)

        # start plotting
        stim_labels = ["aRDS", "hmRDS", "cRDS"]
        markersize = 8

        sns.set_theme(context="paper", style="ticks", font_scale=2, palette="deep")

        figsize = (15, 5)
        n_row = 1
        n_col = 2

        fig, axes = plt.subplots(
            nrows=n_row, ncols=n_col, figsize=figsize, sharex=True, sharey=True
        )

        fig.text(
            0.5,
            1.0,
            f"Reference weight ({self.model_name}, interaction: {self.binocular_interaction}), static: {static}",
            ha="center",
            fontweight="semibold",
        )
        fig.text(-0.03, 0.5, "w_ref", va="center", rotation=90)
        fig.text(0.5, -0.04, "Dot density", ha="center")

        fig.tight_layout()
        plt.subplots_adjust(wspace=0.2, hspace=0.3)

        ## plot w_left
        colors = ["#6a5acd", "#00CED1", "#333333"]
        x = np.array(self.dotDens_list)
        for i in range(len(self.config.dotMatch_list)):
            y = w_left_mean[i]
            y_err = w_left_sem[i]

            axes[0].plot(
                x,
                y,
                lw=2,
                c=colors[i],
                ls="-",
            )

            # plot the marker
            axes[0].plot(x, y, "o", markersize=markersize, c=colors[i])

            axes[0].fill_between(
                x, y - y_err, y + y_err, color=colors[i], alpha=0.2, lw=0, zorder=2
            )

        # plot middle weight
        axes[0].hlines(
            y=0.5, xmin=0.0, xmax=1.0, colors="red", linestyles="--", linewidth=2
        )

        x_low = 0.0
        x_up = 1.05
        x_step = 0.1
        y_low = 0.3
        y_up = 0.65
        y_step = 0.1

        axes[0].set_title("Left-reference")
        axes[0].set_xticks(np.round(np.arange(x_low, x_up, x_step), 2))
        axes[0].set_xticklabels(np.round(np.arange(x_low, x_up, x_step), 2))
        axes[0].set_yticks(np.round(np.arange(y_low, y_up, y_step), 2))
        axes[0].set_yticklabels(np.round(np.arange(y_low, y_up, y_step), 2))

        axes[0].set_xlim(x_low, x_up)
        axes[0].set_ylim(y_low, y_up)

        # Hide the right and top spines
        axes[0].spines["right"].set_visible(False)
        axes[0].spines["top"].set_visible(False)

        # Only show ticks on the left and bottom spines
        axes[0].yaxis.set_ticks_position("left")
        axes[0].xaxis.set_ticks_position("bottom")

        ## plot w_right
        for i in range(len(self.config.dotMatch_list)):
            y = w_right_mean[i]
            y_err = w_right_sem[i]

            axes[1].plot(
                x,
                y,
                lw=2,
                c=colors[i],
                ls="-",
            )

            # plot the marker
            axes[1].plot(x, y, "o", markersize=markersize, c=colors[i])

            axes[1].fill_between(
                x, y - y_err, y + y_err, color=colors[i], alpha=0.2, lw=0, zorder=2
            )

        # plot middle weight
        axes[1].hlines(
            y=0.5, xmin=0.0, xmax=1.0, colors="red", linestyles="--", linewidth=2
        )

        axes[1].set_title("Right-reference")
        axes[1].set_xticks(np.round(np.arange(x_low, x_up, x_step), 2))
        axes[1].set_xticklabels(np.round(np.arange(x_low, x_up, x_step), 2))
        axes[1].set_yticks(np.round(np.arange(y_low, y_up, y_step), 2))
        axes[1].set_yticklabels(np.round(np.arange(y_low, y_up, y_step), 2))

        axes[1].set_xlim(x_low, x_up)
        axes[1].set_ylim(y_low, y_up)

        # Hide the right and top spines
        axes[1].spines["right"].set_visible(False)
        axes[1].spines["top"].set_visible(False)

        # Only show ticks on the left and bottom spines
        axes[1].yaxis.set_ticks_position("left")
        axes[1].xaxis.set_ticks_position("bottom")

        ## legend
        # one legend explaining colour (stimulus) and one explaining line style
        stim_handles = [
            Line2D(
                [0],
                [0],
                color=c,
                lw=3,
                marker="o",
                markersize=markersize,
                markeredgecolor="white",
                markeredgewidth=1.5,
            )
            for c in colors
        ]
        leg1 = axes[1].legend(
            stim_handles,
            stim_labels,
            frameon=False,
            loc="lower right",
            alignment="left",
        )
        axes[1].add_artist(leg1)

        if save_flag == 1:
            if not os.path.exists(f"{self.save_dir}/plots"):
                os.mkdir(f"{self.save_dir}/plots")

            if static:
                fig.savefig(
                    f"{self.save_dir}/plots/PlotLine_ref_weights_static_avg_seeds_{self.binocular_interaction}.pdf",
                    dpi=600,
                    bbox_inches="tight",
                )
            else:
                fig.savefig(
                    f"{self.save_dir}/plots/PlotLine_ref_weights_avg_seeds_{self.binocular_interaction}.pdf",
                    dpi=600,
                    bbox_inches="tight",
                )


# %%
