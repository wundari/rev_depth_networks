# %%
import torch
import numpy as np
import pandas as pd
from scipy.special import expit

from itertools import combinations
from scipy.stats import sem
from scipy.stats import ttest_ind_from_stats
from statsmodels.stats.multitest import multipletests

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import seaborn as sns
from matplotlib.lines import Line2D

import os
from pathlib import Path
from jaxtyping import Float

from config.config_bnn import ConfigBNN
from config.config_gcnet_lr import ConfigGCNet
from config.config_psycho import ConfigPsycho
from Psycho_PGM_fit.psycho_pgm import PsychoPGM


class PsychoPGMPlot(PsychoPGM):

    def __init__(self, config: ConfigBNN | ConfigGCNet, config_psycho: ConfigPsycho):

        super().__init__(config, config_psycho)

    def plotLine_psycho_pgm_fit(self, save_flag: bool = True):

        # load p_2afc, [dotMatch, dotDens]
        p_2afc = torch.load(f"{self.psycho_pgm_dir}/p_2afc.pt", weights_only=False)
        p_2afc_std = torch.load(
            f"{self.psycho_pgm_dir}/p_2afc_std.pt", weights_only=False
        )

        # start plotting
        stim_labels = ["aRDS", "hmRDS", "cRDS"]
        sources_labels = ["model", "human"]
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
            f"2-AFC performance ({self.model_name}, interaction: {self.binocular_interaction} / seed: {self.seed})",
            ha="center",
            fontweight="semibold",
        )
        fig.text(-0.05, 0.5, "Prediction accuracy", va="center", rotation=90)
        fig.text(0.5, -0.04, "Dot density", ha="center")

        fig.tight_layout()
        plt.subplots_adjust(wspace=0.2, hspace=0.3)

        ## plot 2-AFC from the model
        colors = ["#6a5acd", "#00CED1", "#333333"]
        x = np.array(self.dotDens_list)
        for i in range(len(self.config.dotMatch_list)):
            y = p_2afc[i]
            y_err = p_2afc_std[i]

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

            ## plot 2-AFC from human
            y = self.psycho_mean[i]
            y_err = self.psycho_sem[i]
            axes.plot(
                x,
                y,
                lw=2,
                c=colors[i],
                ls="--",
            )

            # plot the marker
            axes.plot(x, y, "X", markersize=markersize, c=colors[i])
            axes.fill_between(
                x, y - y_err, y + y_err, color=colors[i], alpha=0.2, lw=0, zorder=2
            )

        # plot chance level
        axes.hlines(
            y=0.5, xmin=0.0, xmax=1.0, colors="red", linestyles="--", linewidth=2
        )

        x_low = 0.0
        x_up = 1.05
        x_step = 0.1
        y_low = 0.0
        y_up = 1.05
        y_step = 0.1

        axes.set_xticks(np.round(np.arange(x_low, x_up, x_step), 2))
        axes.set_xticklabels(np.round(np.arange(x_low, x_up, x_step), 2))
        axes.set_yticks(np.round(np.arange(y_low, y_up, y_step), 2))
        axes.set_yticklabels(np.round(np.arange(y_low, y_up, y_step), 2))

        axes.set_xlim(x_low, x_up)
        axes.set_ylim(y_low, y_up)

        ## legend
        # one legend explaining colour (stimulus) and one explaining line style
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

        # Legend for sources: model or human
        source_handles = [
            Line2D(
                [0],
                [0],
                color="#333333",
                lw=2,
                linestyle="-",
                marker="o",
                markersize=markersize,
                label="Model",
            ),
            Line2D(
                [0],
                [0],
                color="#333333",
                lw=2,
                linestyle="--",
                marker="X",
                markersize=markersize,
                label="Human",
            ),
        ]

        # RDS type legend
        leg1 = axes.legend(
            handles=stim_handles,
            title="RDS type",
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            frameon=False,
            alignment="left",
            borderaxespad=0,
        )
        axes.add_artist(leg1)

        # Model/human legend
        leg2 = axes.legend(
            handles=source_handles,
            title="Observer",
            loc="upper left",
            bbox_to_anchor=(1.02, 0.65),
            frameon=False,
            alignment="left",
            borderaxespad=0,
        )
        # Reserve space for legends
        fig.subplots_adjust(right=0.75)

        # Hide the right and top spines
        axes.spines["right"].set_visible(False)
        axes.spines["top"].set_visible(False)

        # Only show ticks on the left and bottom spines
        axes.yaxis.set_ticks_position("left")
        axes.xaxis.set_ticks_position("bottom")

        if save_flag == 1:
            fig.savefig(
                f"{self.psycho_pgm_dir}/PlotLine_2afc_{self.binocular_interaction}_{self.seed}.pdf",
                dpi=600,
                bbox_inches="tight",
            )

    def plotLine_psycho_pgm_fit_seeds(self, save_flag: bool = True):
        """
        Plot line pscyho-pgm fit for a single binocular interaction (average across seeds)
        """

        # load p_2afc data
        for s, seed in enumerate(self.config.seed_to_analyse):
            path = Path(self.save_dir, f"{seed}")

        def model_predict(
            delta: Float[np.ndarray, "n_samples"],
            beta: float,
            alpha: float,
            gamma: float,
        ) -> Float[np.ndarray, "n_samples"]:
            """
            see eq. 1 in Wichmann & Hill 2001:
            The psychometric function: I. Fitting, sampling, and goodness of fit
            https://link.springer.com/article/10.3758/BF03194544

            gamma:  lower bound of psychometric function psi.
                base rate of performance in the absence of a signal.

            """

            psi = gamma + (1 - gamma) * expit(beta * delta + alpha)

            return psi

        n_dotMatch = len(self.config.dotMatch_list)
        n_dotDens = len(self.config.dotDens_list)
        p_2afc_seeds = np.empty(
            (len(self.config.seed_to_analyse), n_dotMatch, n_dotDens), np.float32
        )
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

            # udpate network configuration and directory addresses
            self.update_network_config(
                self.binocular_interaction, seed, epoch2load, iter2load
            )

            # update data
            self._load_data()

            # compute model prediction
            evidence = self.compute_pairwise_evidence(
                self.deltaLog_odd, self.disp_labels
            )

            # load fitting results data
            results = torch.load(
                f"{self.psycho_pgm_dir}/psycho_pgm_fit.pt", weights_only=False
            )
            beta = results["beta"]
            alpha = results["position_bias"]
            gamma = results["gamma"]
            for (dotMatch, dotDens), delta in evidence.items():

                p_correct = model_predict(delta, beta, alpha, gamma)  # [n_rds]
                # p_correct = self.compute_prob_x1_x2(
                #     deltaLog_x1=delta,
                #     deltaLog_x2=0,
                #     var_beta: float,
                #     beta: float,
                #     alpha: float,
                #     gamma: float,
                #     lapse: float,
                # )  # [n_rds]
                p_2afc_seeds[s, dotMatch, dotDens] = p_correct.mean()

        # average across seeds
        p_2afc_mean = p_2afc_seeds.mean(axis=0)  # [dotMatch, dotDens]
        p_2afc_sem = sem(p_2afc_seeds, axis=0)  # [dotMatch, dotDens]

        # start plotting
        stim_labels = ["aRDS", "hmRDS", "cRDS"]
        sources_labels = ["model", "human"]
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
            f"2-AFC performance ({self.model_name}, interaction: {self.binocular_interaction} / all seeds)",
            ha="center",
            fontweight="semibold",
        )
        fig.text(-0.05, 0.5, "Prediction accuracy", va="center", rotation=90)
        fig.text(0.5, -0.04, "Dot density", ha="center")

        fig.tight_layout()
        plt.subplots_adjust(wspace=0.2, hspace=0.3)

        ## plot 2-AFC from the model
        colors = ["#6a5acd", "#00CED1", "#333333"]
        x = np.array(self.dotDens_list)
        for i in range(len(self.config.dotMatch_list)):
            y = p_2afc_mean[i]
            y_err = p_2afc_sem[i]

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

            ## plot 2-AFC from human
            y = self.psycho_mean[i]
            y_err = self.psycho_sem[i]
            axes.plot(
                x,
                y,
                lw=2,
                c=colors[i],
                ls="--",
            )

            # plot the marker
            axes.plot(x, y, "X", markersize=markersize, c=colors[i])
            axes.fill_between(
                x, y - y_err, y + y_err, color=colors[i], alpha=0.2, lw=0, zorder=2
            )

        # plot chance level
        axes.hlines(
            y=0.5, xmin=0.0, xmax=1.0, colors="red", linestyles="--", linewidth=2
        )

        x_low = 0.0
        x_up = 1.05
        x_step = 0.1
        y_low = 0.0
        y_up = 1.05
        y_step = 0.1

        axes.set_xticks(np.round(np.arange(x_low, x_up, x_step), 2))
        axes.set_xticklabels(np.round(np.arange(x_low, x_up, x_step), 2))
        axes.set_yticks(np.round(np.arange(y_low, y_up, y_step), 2))
        axes.set_yticklabels(np.round(np.arange(y_low, y_up, y_step), 2))

        axes.set_xlim(x_low, x_up)
        axes.set_ylim(y_low, y_up)

        ## legend
        # one legend explaining colour (stimulus) and one explaining line style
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

        # Legend for sources: model or human
        source_handles = [
            Line2D(
                [0],
                [0],
                color="#333333",
                lw=2,
                linestyle="-",
                marker="o",
                markersize=markersize,
                label="Model",
            ),
            Line2D(
                [0],
                [0],
                color="#333333",
                lw=2,
                linestyle="--",
                marker="X",
                markersize=markersize,
                label="Human",
            ),
        ]

        # RDS type legend
        leg1 = axes.legend(
            handles=stim_handles,
            title="RDS type",
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            frameon=False,
            alignment="left",
            borderaxespad=0,
        )
        axes.add_artist(leg1)

        # Model/human legend
        leg2 = axes.legend(
            handles=source_handles,
            title="Observer",
            loc="upper left",
            bbox_to_anchor=(1.02, 0.65),
            frameon=False,
            alignment="left",
            borderaxespad=0,
        )
        # Reserve space for legends
        fig.subplots_adjust(right=0.75)

        # Hide the right and top spines
        axes.spines["right"].set_visible(False)
        axes.spines["top"].set_visible(False)

        # Only show ticks on the left and bottom spines
        axes.yaxis.set_ticks_position("left")
        axes.xaxis.set_ticks_position("bottom")

        if save_flag:
            fig.savefig(
                f"{self.save_dir}/plots/PlotLine_2afc_{self.binocular_interaction}_seeds.pdf",
                dpi=600,
                bbox_inches="tight",
            )

    def plotLine_model_prediction_as_function_beta(self, save_flag: bool = True):

        import torch
        import numpy as np
        from scipy.special import expit
        import matplotlib.pyplot as plt

        # load ref_stats and w_ref
        ref_stats = torch.load(f"{psycho_pgm.pgm_dir}/ref_stats.pt", weights_only=False)
        w_ref = torch.load(
            f"{psycho_pgm.pgm_dir}/reference_weight.pt", weights_only=False
        )
        posterior_spatial_avg = ref_stats["posterior_spatial_avg"]

        disp_indices = psycho_pgm.model.disp_indices.flatten().cpu().numpy()
        post_weighted, post_near_weighted, post_far_weighted = (
            psycho_pgm.weighted_posterior(posterior_spatial_avg, w_ref, disp_indices)
        )

        # load fitting results
        filename = f"{psycho_pgm.psycho_pgm_dir}/psycho_pgm_fit.pt"
        results = torch.load(filename, weights_only=False)
        beta = results["beta"]
        gamma = results["gamma"]
        pos_bias = results["position_bias"]

        # compute deltaLog, [dotMatch, dotDens, 2*n_rds_each_disp]
        deltaLog_odd = psycho_pgm.compute_deltaLog(ref_stats, w_ref)
        disp_labels = ref_stats["labels"]
        idx_near = disp_labels > 0
        idx_far = disp_labels < 0
        deltaLog_near = deltaLog_odd[idx_near].reshape(3, 9, -1)
        deltaLog_far = deltaLog_odd[idx_far].reshape(3, 9, -1)
        delta = deltaLog_near - deltaLog_far
        plt.plot(delta[0])
        plt.plot(deltaLog_near[0])
        plt.plot(deltaLog_far[0])

        plt.plot(delta[1])
        plt.plot(delta[2])

        delta = np.arange(-1, 1, 0.05)
        psi = gamma + (1 - gamma) * expit(beta * delta + pos_bias)

        plt.plot(delta, psi)

    def plotBar_psycho_pgm_loss_interactions(self, save_flag: bool = True):
        """
        plot the fitting-loss averaged across seeds for all binocular interactions

        """

        # load fitting results data all binocular interactions and seeds
        # loss_mean_all: dict[str, float] = {}
        # loss_sem_all: dict[str, float] = {}
        filename = f"{self.save_dir}/../bino_interaction_group/psycho_pgm_loss_mean_all_interactions.pt"
        loss_mean_all = torch.load(filename, weights_only=False)
        filename = f"{self.save_dir}/../bino_interaction_group/psycho_pgm_loss_sem_all_interactions.pt"
        loss_sem_all = torch.load(filename, weights_only=False)

        # grouping loss based on correlation-constrined and correlation-unconstrained networks
        corr_based_mean = [loss_mean_all["bem"], loss_mean_all["cmm"]]
        corr_based_sem = [loss_sem_all["bem"], loss_sem_all["cmm"]]
        uncorr_based_mean = [loss_mean_all["default"], loss_mean_all["sum_diff"]]
        uncorr_based_sem = [loss_sem_all["default"], loss_sem_all["sum_diff"]]

        # start plotting
        # plot bar
        sns.set_theme()
        sns.set_theme(context="paper", style="white", font_scale=2, palette="deep")

        figsize = (8, 8)
        n_row = 1
        n_col = 1

        fig, axes = plt.subplots(
            nrows=n_row, ncols=n_col, figsize=figsize, sharex=True, sharey=True
        )

        fig.text(
            0.5,
            1.0,
            f"{self.model_name} - all interactions: " f"Psycho-PGM fitting loss",
            ha="center",
        )
        fig.text(-0.04, 0.5, f"{self.loss_type}", va="center", rotation=90)
        fig.text(0.5, -0.04, "Binocular interaction", ha="center")
        fig.tight_layout()

        plt.subplots_adjust(wspace=0.2, hspace=0.3)
        labels = ["BEM", "CMM", "Concat", "Sum Diff"]

        # Leave a gap between the two network groups
        x_corr = np.array([0, 1])
        x_uncorr = np.array([3, 4])
        x_ticks = np.concatenate([x_corr, x_uncorr])

        # Group colors
        color_corr = "#4169E1"  # Royal blue
        color_uncorr = "#C71585"  # Medium violet red

        # Correlation-constrained networks
        axes.bar(
            x_corr,
            height=corr_based_mean,
            yerr=corr_based_sem,
            width=0.75,
            facecolor="none",
            edgecolor=color_corr,
            linewidth=3,
            capsize=5,
            error_kw={
                "ecolor": color_corr,
                "elinewidth": 2,
                "capthick": 2,
            },
            label="Correlation-constrained",
        )

        # Correlation-unconstrained networks
        axes.bar(
            x_uncorr,
            height=uncorr_based_mean,
            yerr=uncorr_based_sem,
            width=0.75,
            facecolor="none",
            edgecolor=color_uncorr,
            linewidth=3,
            capsize=5,
            error_kw={
                "ecolor": color_uncorr,
                "elinewidth": 2,
                "capthick": 2,
            },
            label="Correlation-unconstrained",
        )

        # Set x-axis
        x_low = -0.65
        x_up = 4.65
        axes.set_xticks(x_ticks)
        axes.set_xticklabels(labels)
        axes.set_xlim(x_low, x_up)

        # Set y-axis
        y_low = 0.0
        y_up = 0.011
        y_step = 0.002
        axes.set_yticks(np.arange(y_low, y_up, y_step))
        axes.set_ylim(y_low, y_up)

        # Legend
        axes.legend(
            frameon=False,
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
        )
        sns.despine(ax=axes)

        # Hide the right and top spines
        axes.spines["right"].set_visible(False)
        axes.spines["top"].set_visible(False)

        # Only show ticks on the left and bottom spines
        axes.yaxis.set_ticks_position("left")
        axes.xaxis.set_ticks_position("bottom")

        # save figure
        if save_flag:
            plot_dir = f"{self.save_dir}/../bino_interaction_group/plots"
            if not os.path.exists(plot_dir):
                os.makedirs(plot_dir, exist_ok=True)

            fig.savefig(
                f"{plot_dir}/plotBar_psycho_pgm_loss_all_interactions.pdf",
                dpi=600,
                bbox_inches="tight",
            )

    def plotBar_psycho_pgm_loss_interactions_and_networks(self, save_flag: bool = True):
        """
        plot the fitting-loss averaged across seeds for all binocular interactions and
        networks (BNNs and GC-Nets)

        """

        ## load fitting results data all binocular interactions and seeds
        # loss_mean_all: dict[str, float] = {}
        # loss_sem_all: dict[str, float] = {}
        # GC-Net
        filename = f"{self.save_dir}/../bino_interaction_group/psycho_pgm_loss_mean_all_interactions.pt"
        loss_mean_gcnet_all = torch.load(filename, weights_only=False)
        filename = f"{self.save_dir}/../bino_interaction_group/psycho_pgm_loss_sem_all_interactions.pt"
        loss_sem_gcnet_all = torch.load(filename, weights_only=False)

        # BNN
        bnn_dir = os.path.join(
            self.parent_dir, f"BNN/run/sceneflow_monkaa/bino_interaction_group"
        )
        filename = f"{bnn_dir}/psycho_pgm_loss_mean_all_interactions.pt"
        loss_mean_bnn_all = torch.load(filename, weights_only=False)
        filename = f"{bnn_dir}/psycho_pgm_loss_sem_all_interactions.pt"
        loss_sem_bnn_all = torch.load(filename, weights_only=False)

        # ==============================================
        # Organize data into a dataframe
        # ==============================================
        interactions = [
            "bem",
            "cmm",
            "default",
            "sum_diff",
        ]
        labels = [
            "BEM",
            "CMM",
            "Concat",
            "Sum Diff",
        ]
        interaction_labels = dict(zip(interactions, labels))
        network_stats = {
            "BNN": (
                loss_mean_bnn_all,
                loss_sem_bnn_all,
            ),
            "GC-Net": (
                loss_mean_gcnet_all,
                loss_sem_gcnet_all,
            ),
        }

        rows = []
        n_seeds = len(self.config.seed_to_analyse)
        for network, (loss_mean, loss_sem) in network_stats.items():
            for interaction in interactions:

                mean = float(loss_mean[interaction])
                sem = float(loss_sem[interaction])

                if isinstance(n_seeds, dict):
                    n = n_seeds[(network, interaction)]

                else:
                    n = n_seeds

                if int(n) != n or n < 2:
                    raise ValueError("Each condition must have at least two seeds.")

                n = int(n)

                if not np.isfinite(mean) or not np.isfinite(sem):
                    raise ValueError("Nonfinite mean or SEM.")

                if mean < 0 or sem < 0:
                    raise ValueError("MSE and SEM must be nonnegative.")

                # Recover sample SD from SEM
                sd = sem * np.sqrt(n)
                rows.append(
                    {
                        "network": network,
                        "interaction": interaction,
                        "model": (f"{network}-{interaction_labels[interaction]}"),
                        "mean_mse": mean,
                        "sem_mse": sem,
                        "sd_mse": sd,
                        "n_seeds": n,
                    }
                )

        loss_df = pd.DataFrame(rows)

        # Rank models by mean MSE
        loss_df = loss_df.sort_values(
            "mean_mse",
            ascending=True,
        ).reset_index(drop=True)

        loss_df["rank"] = loss_df["mean_mse"].rank(method="min").astype(int)

        # Model with lowest observed MSE
        best_model = loss_df.iloc[0]["model"]
        best_mse = loss_df.iloc[0]["mean_mse"]

        print("\nModel ranking:")
        print(loss_df.round(6).to_string(index=False))

        print(f"\nLowest mean MSE: {best_model}")
        print(f"Mean MSE: {best_mse:.6f}")

        # ==============================================
        # Statistical testing
        # ==============================================
        # All pairwise comparisons:
        # 28 comparisons: 8 model configurations, consisting of 2 network architectures and 4 binocular interaction rules.
        # The number of unique pairwise comparisons is 8C2 = 8!/(2! * 6!) = 28
        stat_rows = []

        for i, j in combinations(range(len(loss_df)), 2):

            group1 = loss_df.iloc[i]
            group2 = loss_df.iloc[j]

            # Welch's independent-sample t-test
            if group1["sd_mse"] == 0 and group2["sd_mse"] == 0:

                # Variance is zero in both groups
                t_stat = np.nan
                p_value = np.nan

            else:
                t_stat, p_value = ttest_ind_from_stats(
                    mean1=group1["mean_mse"],
                    std1=group1["sd_mse"],
                    nobs1=int(group1["n_seeds"]),
                    mean2=group2["mean_mse"],
                    std2=group2["sd_mse"],
                    nobs2=int(group2["n_seeds"]),
                    equal_var=False,
                )

            mean_diff = group1["mean_mse"] - group2["mean_mse"]

            if mean_diff < 0:
                lower_mse_model = group1["model"]

            elif mean_diff > 0:
                lower_mse_model = group2["model"]

            else:
                lower_mse_model = "Tie"

            stat_rows.append(
                {
                    "model1": group1["model"],
                    "model2": group2["model"],
                    "mean_mse_model1": group1["mean_mse"],
                    "mean_mse_model2": group2["mean_mse"],
                    "mean_difference": mean_diff,
                    "t_stat": float(t_stat),
                    "p_uncorrected": float(p_value),
                    "lower_mse_model": lower_mse_model,
                }
            )

        stat_results = pd.DataFrame(stat_rows)

        # ==============================================
        # Holm multiple-comparison correction
        # ==============================================
        p_values = stat_results["p_uncorrected"].to_numpy()
        valid = np.isfinite(p_values)

        # Treat undefined tests conservatively during
        # correction so that the family remains 28 tests.
        p_for_correction = np.where(
            valid,
            p_values,
            1.0,
        )

        alpha = 0.05
        reject, p_corrected, _, _ = multipletests(
            p_for_correction,
            alpha=alpha,
            method="holm",
        )

        stat_results["p_holm"] = np.where(
            valid,
            p_corrected,
            np.nan,
        )

        stat_results["significant"] = reject & valid

        stat_results["significantly_lower_model"] = np.where(
            stat_results["significant"],
            stat_results["lower_mse_model"],
            "Not significant",
        )

        stat_results.loc[
            ~valid,
            "significantly_lower_model",
        ] = "Undefined test"

        # ==============================================
        # Extract comparisons involving the best model
        # ==============================================
        best_mask = (stat_results["model1"] == best_model) | (
            stat_results["model2"] == best_model
        )

        stat_results["involves_lowest_mean_model"] = best_mask
        best_comparisons = stat_results.loc[best_mask].copy()
        best_comparisons["best_model_significantly_lower"] = best_comparisons[
            "significant"
        ] & (best_comparisons["lower_mse_model"] == best_model)

        n_significant = int(best_comparisons["best_model_significantly_lower"].sum())

        best_is_significantly_lowest = (
            len(best_comparisons) == len(loss_df) - 1
            and best_comparisons["best_model_significantly_lower"].all()
        )

        print("\nComparisons involving the lowest-MSE model:")
        print(
            best_comparisons[
                [
                    "model1",
                    "model2",
                    "mean_difference",
                    "p_uncorrected",
                    "p_holm",
                    "significant",
                ]
            ]
            .round(6)
            .to_string(index=False)
        )

        print(
            f"\n{best_model} has significantly lower MSE "
            f"than {n_significant} out of "
            f"{len(best_comparisons)} other models."
        )

        if best_is_significantly_lowest:
            print(
                f"{best_model} has significantly lower MSE "
                "than all other tested models."
            )

        else:
            print(
                "The model has the lowest observed mean MSE, "
                "but is not significantly better than every model."
            )

        # ==============================================
        # Plot configuration
        # ==============================================
        sns.set_theme(
            context="paper",
            style="ticks",
            font_scale=2,
            palette="deep",
        )

        fig, axes = plt.subplots(
            figsize=(12, 8),
        )

        color_corr = "#4169E1"
        color_uncorr = "#C71585"

        colors = [
            color_corr,
            color_corr,
            color_uncorr,
            color_uncorr,
        ]

        # Gap between the two constraint groups
        x = np.array([0, 1, 2.5, 3.5])

        bar_width = 0.34
        offsets = {
            "BNN": -0.2,
            "GC-Net": 0.2,
        }
        linestyles = {
            "BNN": "--",
            "GC-Net": "-",
        }

        plot_df = loss_df.set_index(["network", "interaction"])

        # ==============================================
        # Plot transparent bars
        # ==============================================
        y_max = 0.011
        y_scale = max(y_max, 1e-8)

        for i, interaction in enumerate(interactions):

            color = colors[i]
            for network in ["BNN", "GC-Net"]:

                row = plot_df.loc[(network, interaction)]

                mean = row["mean_mse"]
                sem = row["sem_mse"]

                x_pos = x[i] + offsets[network]

                axes.bar(
                    x_pos,
                    height=mean,
                    yerr=sem,
                    width=bar_width,
                    facecolor="none",
                    edgecolor=color,
                    linewidth=2.5,
                    linestyle=linestyles[network],
                    capsize=5,
                    error_kw={
                        "ecolor": color,
                        "elinewidth": 2,
                        "capthick": 2,
                    },
                    zorder=2,
                )

                # Highlight model with lowest mean MSE
                if row["model"] == best_model:

                    annotation = (
                        "Significantly lowest"
                        if best_is_significantly_lowest
                        else "Lowest mean"
                    )
                    axes.text(
                        x_pos,
                        mean + sem + 0.04 * y_scale,
                        annotation,
                        ha="center",
                        va="bottom",
                        fontsize=11,
                        fontweight="semibold",
                        color=color,
                    )

        # ==============================================
        # Set axes
        # ==============================================
        axes.set_xticks(x)
        axes.set_xticklabels(labels)

        axes.set_xlim(
            x.min() - 0.65,
            x.max() + 0.65,
        )
        axes.set_ylim(
            0,
            y_max,
        )

        axes.set_xlabel("Binocular interaction")
        axes.set_ylabel("Mean squared error")
        axes.set_title(
            "Psycho-PGM fitting loss",
            fontweight="semibold",
            pad=15,
        )

        # Separation between constraint groups
        axes.axvline(
            x=1.75,
            linestyle=":",
            color="gray",
            linewidth=1,
            alpha=0.5,
        )

        # ==============================================
        # Custom legend
        # ==============================================
        constraint_handles = [
            Patch(
                facecolor="none",
                edgecolor=color_corr,
                linewidth=2.5,
                label="Correlation-constrained",
            ),
            Patch(
                facecolor="none",
                edgecolor=color_uncorr,
                linewidth=2.5,
                label="Correlation-unconstrained",
            ),
        ]

        network_handles = [
            Patch(
                facecolor="none",
                edgecolor="#333333",
                linewidth=2.5,
                linestyle="--",
                label="BNN",
            ),
            Patch(
                facecolor="none",
                edgecolor="#333333",
                linewidth=2.5,
                linestyle="-",
                label="GC-Net",
            ),
        ]

        # Place legend outside the plot
        axes.legend(
            handles=constraint_handles + network_handles,
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            frameon=False,
            fontsize=13,
        )

        sns.despine(ax=axes)

        axes.yaxis.set_ticks_position("left")
        axes.xaxis.set_ticks_position("bottom")

        fig.tight_layout()

        # ==============================================
        # Save figure and statistical results
        # ==============================================
        if save_flag:

            plot_dir = f"{self.save_dir}/../bino_interaction_group/plots"
            if not os.path.exists(plot_dir):
                os.makedirs(plot_dir, exist_ok=True)

            fig.savefig(
                f"{plot_dir}/plotBar_psycho_pgm_loss_all_interactions_and_networks.pdf",
                dpi=600,
                bbox_inches="tight",
            )

            # Descriptive statistics and ranking
            plot_dir = f"{self.save_dir}/../bino_interaction_group/stats"
            if not os.path.exists(plot_dir):
                os.makedirs(plot_dir, exist_ok=True)
            loss_df.to_csv(
                f"{plot_dir}/psycho_pgm_mse_model_ranking.csv",
                index=False,
            )

            # All 28 comparisons
            stat_results.to_csv(
                f"{plot_dir}/psycho_pgm_mse_pairwise_statistics.csv",
                index=False,
            )

            # Seven comparisons involving lowest-MSE model
            best_comparisons.to_csv(
                f"{plot_dir}/psycho_pgm_mse_best_model_comparisons.csv",
                index=False,
            )

            # Overall statistical conclusion
            pd.DataFrame(
                [
                    {
                        "best_model": best_model,
                        "lowest_mean_mse": best_mse,
                        "n_significantly_better": n_significant,
                        "n_comparisons": len(best_comparisons),
                        "significantly_lower_than_all": (best_is_significantly_lowest),
                        "alpha": alpha,
                        "correction": "Holm",
                        "statistical_test": "Welch's t-test",
                    }
                ]
            ).to_csv(
                f"{plot_dir}/psycho_pgm_mse_statistical_summary.csv",
                index=False,
            )
            print(f"\nResults saved to:\n{plot_dir}")

    def plotLine_2afc_performance_static_and_dynamic(
        self,
        save_flag: bool = True,
    ):
        # load p_2afc, [dotMatch, dotDens]
        p_2afc = torch.load(f"{self.psycho_pgm_dir}/p_2afc.pt", weights_only=False)
        p_2afc_std = torch.load(
            f"{self.psycho_pgm_dir}/p_2afc_std.pt", weights_only=False
        )
        p_2afc_static = torch.load(
            f"{self.psycho_pgm_dir}/p_2afc_static.pt", weights_only=False
        )
        p_2afc_static_std = torch.load(
            f"{self.psycho_pgm_dir}/p_2afc_static_std.pt", weights_only=False
        )

        # p_2afc = torch.load(
        #     f"{psycho_pgm.psycho_pgm_dir}/p_2afc.pt", weights_only=False
        # )
        # p_2afc_std = torch.load(
        #     f"{psycho_pgm.psycho_pgm_dir}/p_2afc_std.pt", weights_only=False
        # )
        # p_2afc_static = torch.load(
        #     f"{psycho_pgm.psycho_pgm_dir}/p_2afc_static.pt", weights_only=False
        # )
        # p_2afc_static_std = torch.load(
        #     f"{psycho_pgm.psycho_pgm_dir}/p_2afc_static_std.pt", weights_only=False
        # )

        # start plotting
        stim_labels = ["aRDS", "hmRDS", "cRDS"]
        sources_labels = [
            "static",
            "dynamic",
        ]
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
            f"2-AFC performance ({self.model_name}, interaction: {self.binocular_interaction} / seed: {self.seed})",
            ha="center",
            fontweight="semibold",
        )
        fig.text(-0.05, 0.5, "Prediction accuracy", va="center", rotation=90)
        fig.text(0.5, -0.04, "Dot density", ha="center")

        fig.tight_layout()
        plt.subplots_adjust(wspace=0.2, hspace=0.3)

        ## plot 2-AFC
        colors = ["#6a5acd", "#00CED1", "#333333"]
        x = np.array(self.dotDens_list)
        for i in range(len(self.config.dotMatch_list)):

            # static
            y = p_2afc_static[i]
            y_err = p_2afc_static_std[i]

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

            # dynamic
            y = p_2afc[i]
            y_err = p_2afc_std[i]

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

        # plot chance level
        axes.hlines(
            y=0.5, xmin=0.0, xmax=1.0, colors="red", linestyles="--", linewidth=2
        )

        x_low = 0.0
        x_up = 1.05
        x_step = 0.1
        y_low = 0.0
        y_up = 1.05
        y_step = 0.1

        axes.set_xticks(np.round(np.arange(x_low, x_up, x_step), 2))
        axes.set_xticklabels(np.round(np.arange(x_low, x_up, x_step), 2))
        axes.set_yticks(np.round(np.arange(y_low, y_up, y_step), 2))
        axes.set_yticklabels(np.round(np.arange(y_low, y_up, y_step), 2))

        axes.set_xlim(x_low, x_up)
        axes.set_ylim(y_low, y_up)

        ## legend
        # one legend explaining colour (stimulus) and one explaining line style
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

        source_handles = [
            Line2D(
                [0],
                [0],
                color="#333333",
                lw=3,
                linestyle="--",
                # marker="o",
                markersize=markersize,
                markeredgecolor="white",
                markeredgewidth=1.5,
                label="static",
            ),
            Line2D(
                [0],
                [0],
                color="#333333",
                lw=3,
                linestyle="-",
                # marker="x",
                markersize=markersize,
                markeredgecolor="white",
                markeredgewidth=1.5,
                label="dynamic",
            ),
        ]

        leg1 = axes.legend(
            handles=stim_handles,
            title="RDS type",
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            frameon=False,
            alignment="left",
            borderaxespad=0,
        )
        axes.add_artist(leg1)

        # static/dynamic legend
        leg2 = axes.legend(
            handles=source_handles,
            title="Observer",
            loc="upper left",
            bbox_to_anchor=(1.02, 0.65),
            frameon=False,
            alignment="left",
            borderaxespad=0,
        )
        # Reserve space for legends
        fig.subplots_adjust(right=0.75)

        # Hide the right and top spines
        axes.spines["right"].set_visible(False)
        axes.spines["top"].set_visible(False)

        # Only show ticks on the left and bottom spines
        axes.yaxis.set_ticks_position("left")
        axes.xaxis.set_ticks_position("bottom")

        if save_flag == 1:
            fig.savefig(
                f"{self.psycho_pgm_dir}/PlotLine_2afc_static_and_dynamic_{self.binocular_interaction}_{self.seed}.pdf",
                dpi=600,
                bbox_inches="tight",
            )

    def plotLine_2afc_performance_static_and_dynamic_seeds(
        self,
        save_flag: bool = True,
    ):

        p_2afc_seeds = np.empty(
            (
                len(self.config.seed_to_analyse),
                len(self.config.dotMatch_list),
                len(self.config.dotDens_list),
            ),
            dtype=np.float32,
        )
        p_2afc_static_seeds = np.empty(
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

            # load p_2afc, [dotMatch, dotDens]
            path = Path(self.save_dir, f"experiment_{seed}", f"psycho_pgm_{iter2load}")
            p_2afc = torch.load(f"{path}/p_2afc.pt", weights_only=False)
            p_2afc_static = torch.load(f"{path}/p_2afc_static.pt", weights_only=False)

            # store to buffer
            p_2afc_seeds[s] = p_2afc
            p_2afc_static_seeds[s] = p_2afc_static

        # p_2afc = torch.load(
        #     f"{psycho_pgm.psycho_pgm_dir}/p_2afc.pt", weights_only=False
        # )
        # p_2afc_std = torch.load(
        #     f"{psycho_pgm.psycho_pgm_dir}/p_2afc_std.pt", weights_only=False
        # )
        # p_2afc_static = torch.load(
        #     f"{psycho_pgm.psycho_pgm_dir}/p_2afc_static.pt", weights_only=False
        # )
        # p_2afc_static_std = torch.load(
        #     f"{psycho_pgm.psycho_pgm_dir}/p_2afc_static_std.pt", weights_only=False
        # )

        # average across seeds
        p_2afc_avg = p_2afc_seeds.mean(axis=0)
        p_2afc_sem = sem(p_2afc_seeds, axis=0)
        p_2afc_static_avg = p_2afc_static_seeds.mean(axis=0)
        p_2afc_static_sem = sem(p_2afc_static_seeds, axis=0)

        # start plotting
        stim_labels = ["aRDS", "hmRDS", "cRDS"]
        sources_labels = [
            "static",
            "dynamic",
        ]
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
            f"2-AFC performance ({self.model_name}, interaction: {self.binocular_interaction}, avg across seeds)",
            ha="center",
            fontweight="semibold",
        )
        fig.text(-0.05, 0.5, "Prediction accuracy", va="center", rotation=90)
        fig.text(0.5, -0.04, "Dot density", ha="center")

        fig.tight_layout()
        plt.subplots_adjust(wspace=0.2, hspace=0.3)

        ## plot 2-AFC
        colors = ["#6a5acd", "#00CED1", "#333333"]
        x = np.array(self.dotDens_list)
        for i in range(len(self.config.dotMatch_list)):

            # static
            y = p_2afc_static_avg[i]
            y_err = p_2afc_static_sem[i]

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

            # dynamic
            y = p_2afc_avg[i]
            y_err = p_2afc_sem[i]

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

        # plot chance level
        axes.hlines(
            y=0.5, xmin=0.0, xmax=1.0, colors="red", linestyles="--", linewidth=2
        )

        x_low = 0.0
        x_up = 1.05
        x_step = 0.1
        y_low = 0.0
        y_up = 1.05
        y_step = 0.1

        axes.set_xticks(np.round(np.arange(x_low, x_up, x_step), 2))
        axes.set_xticklabels(np.round(np.arange(x_low, x_up, x_step), 2))
        axes.set_yticks(np.round(np.arange(y_low, y_up, y_step), 2))
        axes.set_yticklabels(np.round(np.arange(y_low, y_up, y_step), 2))

        axes.set_xlim(x_low, x_up)
        axes.set_ylim(y_low, y_up)

        ## legend
        # one legend explaining colour (stimulus) and one explaining line style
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

        source_handles = [
            Line2D(
                [0],
                [0],
                color="#333333",
                lw=3,
                linestyle="--",
                # marker="o",
                markersize=markersize,
                markeredgecolor="white",
                markeredgewidth=1.5,
                label="static",
            ),
            Line2D(
                [0],
                [0],
                color="#333333",
                lw=3,
                linestyle="-",
                # marker="x",
                markersize=markersize,
                markeredgecolor="white",
                markeredgewidth=1.5,
                label="dynamic",
            ),
        ]

        leg1 = axes.legend(
            handles=stim_handles,
            title="RDS type",
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            frameon=False,
            alignment="left",
            borderaxespad=0,
        )
        axes.add_artist(leg1)

        # static/dynamic legend
        leg2 = axes.legend(
            handles=source_handles,
            title="Observer",
            loc="upper left",
            bbox_to_anchor=(1.02, 0.65),
            frameon=False,
            alignment="left",
            borderaxespad=0,
        )
        # Reserve space for legends
        fig.subplots_adjust(right=0.75)

        # Hide the right and top spines
        axes.spines["right"].set_visible(False)
        axes.spines["top"].set_visible(False)

        # Only show ticks on the left and bottom spines
        axes.yaxis.set_ticks_position("left")
        axes.xaxis.set_ticks_position("bottom")

        if save_flag == 1:
            path = os.path.join(self.save_dir, "plots")
            if not os.path.exists(path):
                os.mkdir(path)
            fig.savefig(
                f"{path}/PlotLine_2afc_static_and_dynamic_avg_{self.binocular_interaction}.pdf",
                dpi=600,
                bbox_inches="tight",
            )

    # def plotLine_2afc_performance_seeds(self, save_flag: bool = True):
    #     """
    #     Plot 2-AFC performance averaged across all seed numbers for a given
    #     binocular interaction

    #     """

    #     p_2afc_seeds = np.empty(
    #         (
    #             len(self.config.seed_to_analyse),
    #             len(self.config.dotMatch_list),
    #             len(self.config.dotDens_list),
    #         ),
    #         dtype=np.float32,
    #     )

    #     # load expected_disp_near and far all seeds
    #     for s, seed in enumerate(self.config.seed_to_analyse):

    #         # interaction = "sum_diff"
    #         if self.binocular_interaction == "default":
    #             epoch2load, iter2load = self.config.epoch_iter_to_load_default[s]
    #         elif self.binocular_interaction == "bem":
    #             epoch2load, iter2load = self.config.epoch_iter_to_load_bem[s]
    #         elif self.binocular_interaction == "cmm":
    #             epoch2load, iter2load = self.config.epoch_iter_to_load_cmm[s]
    #         else:  # sum_diff
    #             epoch2load, iter2load = self.config.epoch_iter_to_load_sum_diff[s]
    #         # s = 0

    #         path = Path(self.save_dir, f"experiment_{seed}", f"pgm_iter_{iter2load}")
    #         p_2afc = np.load(f"{path}/p_2afc.npy")  # [dotMatch, dotDens]

    #         # store to buffer
    #         p_2afc_seeds[s] = p_2afc

    #     # average across seeds, [dotMatch, dotDens]
    #     p_2afc_mean = p_2afc_seeds.mean(axis=0)
    #     p_2afc_sem = sem(p_2afc_seeds, axis=0)

    #     # start plotting
    #     stim_labels = ["aRDS", "hmRDS", "cRDS"]
    #     markersize = 8

    #     sns.set_theme(context="paper", style="ticks", font_scale=2, palette="deep")

    #     figsize = (9, 6)
    #     n_row = 1
    #     n_col = 1

    #     fig, axes = plt.subplots(
    #         nrows=n_row, ncols=n_col, figsize=figsize, sharex=True, sharey=True
    #     )

    #     fig.text(
    #         0.5,
    #         1.0,
    #         f"2-AFC performance ({self.model_name}, interaction: {self.binocular_interaction})",
    #         ha="center",
    #         fontweight="semibold",
    #     )
    #     fig.text(-0.05, 0.5, "Prediction accuracy", va="center", rotation=90)
    #     fig.text(0.5, -0.04, "Dot density", ha="center")

    #     fig.tight_layout()
    #     plt.subplots_adjust(wspace=0.2, hspace=0.3)

    #     ## plot E_near
    #     colors = ["#6a5acd", "#00CED1", "#333333"]
    #     x = np.array(self.dotDens_list)
    #     for i in range(len(self.config.dotMatch_list)):
    #         y = p_2afc_mean[i]
    #         y_err = p_2afc_sem[i]

    #         axes.plot(
    #             x,
    #             y,
    #             lw=2,
    #             c=colors[i],
    #             ls="-",
    #         )

    #         # plot the marker
    #         axes.plot(x, y, "o", markersize=markersize, c=colors[i])

    #         axes.fill_between(
    #             x, y - y_err, y + y_err, color=colors[i], alpha=0.2, lw=0, zorder=2
    #         )

    #     # plot chance level
    #     axes.hlines(
    #         y=0.5, xmin=0.0, xmax=1.0, colors="red", linestyles="--", linewidth=2
    #     )

    #     x_low = 0.0
    #     x_up = 1.05
    #     x_step = 0.1
    #     y_low = 0.0
    #     y_up = 1.05
    #     y_step = 0.1

    #     axes.set_xticks(np.round(np.arange(x_low, x_up, x_step), 2))
    #     axes.set_xticklabels(np.round(np.arange(x_low, x_up, x_step), 2))
    #     axes.set_yticks(np.round(np.arange(y_low, y_up, y_step), 2))
    #     axes.set_yticklabels(np.round(np.arange(y_low, y_up, y_step), 2))

    #     axes.set_xlim(x_low, x_up)
    #     axes.set_ylim(y_low, y_up)

    #     ## legend
    #     # one legend explaining colour (stimulus) and one explaining line style
    #     stim_handles = [
    #         Line2D(
    #             [0],
    #             [0],
    #             color=c,
    #             lw=3,
    #             marker="o",
    #             markersize=markersize,
    #             markeredgecolor="white",
    #             markeredgewidth=1.5,
    #         )
    #         for c in colors
    #     ]
    #     leg1 = axes.legend(
    #         stim_handles,
    #         stim_labels,
    #         title="Stimulus",
    #         frameon=False,
    #         loc="lower left",
    #         alignment="left",
    #     )
    #     axes.add_artist(leg1)

    #     # Hide the right and top spines
    #     axes.spines["right"].set_visible(False)
    #     axes.spines["top"].set_visible(False)

    #     # Only show ticks on the left and bottom spines
    #     axes.yaxis.set_ticks_position("left")
    #     axes.xaxis.set_ticks_position("bottom")

    #     if save_flag == 1:
    #         if not os.path.exists(f"{self.save_dir}/plots"):
    #             os.mkdir(f"{self.save_dir}/plots")
    #         fig.savefig(
    #             f"{self.save_dir}/plots/PlotLine_2afc_avg_seeds_{self.binocular_interaction}.pdf",
    #             dpi=600,
    #             bbox_inches="tight",
    #         )
