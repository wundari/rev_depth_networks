# %%
import torch

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.special import rel_entr
from scipy.optimize import minimize
from scipy.stats import sem
from itertools import combinations
from scipy.stats import ttest_ind_from_stats
from statsmodels.stats.multitest import multipletests

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import seaborn as sns
from matplotlib.lines import Line2D

import os
from pathlib import Path
from jaxtyping import Float, Int

from PGM.pgm import PGM
from config.config_bnn import ConfigBNN
from config.config_gcnet_lr import ConfigGCNet
from config.config_psycho import ConfigPsycho


# %%
class PsychoPGMFit(PGM):

    def __init__(self, config: ConfigBNN | ConfigGCNet, config_psycho: ConfigPsycho):

        super().__init__(config)

        self.config = config
        self.config_psycho = config_psycho
        self.seed = self.config.seed
        self.experiment_id = config_psycho.experiment_id

        # create necessary folders
        self._create_psycho_pgm_dir()

        # load data necessary for fitting PGM to psychophysics data
        self._load_data()

        self.loss_fns = {"mse": self.loss_mse, "bce": self.loss_bce, "kl": self.loss_kl}
        self.loss_type = config_psycho.loss_type
        if self.loss_type not in self.loss_fns:
            raise ValueError(f"loss_type must be one of {list(self.loss_fns)}")

    def _create_psycho_pgm_dir(self):

        # parent folder
        self.parent_dir = os.path.abspath(f"{os.curdir}/")

        # saving directory
        self.psycho_pgm_dir = os.path.join(
            self.experiment_dir, f"psycho_pgm_{self.config.iter_to_load}"
        )
        if not os.path.exists(self.psycho_pgm_dir):
            os.makedirs(self.psycho_pgm_dir)

    def _load_data(self):

        # find seed index
        seed_idx = self.config.seed_to_analyse.index(self.seed)

        if self.binocular_interaction == "default":
            epoch, iter2load = self.config.epoch_iter_to_load_default[seed_idx]
        elif self.binocular_interaction == "bem":
            epoch, iter2load = self.config.epoch_iter_to_load_bem[seed_idx]
        elif self.binocular_interaction == "cmm":
            epoch, iter2load = self.config.epoch_iter_to_load_cmm[seed_idx]
        else:  # sum_diff
            epoch, iter2load = self.config.epoch_iter_to_load_sum_diff[seed_idx]

        # compute activation stats for each eye reference
        path = Path(self.save_dir, f"experiment_{self.seed}", f"pgm_iter_{iter2load}")
        ref_stats = np.load(f"{path}/ref_stats.npy", allow_pickle=True).item()

        # load reference weights
        w_ref = np.load(f"{path}/reference_weight.npy")

        # compute deltaLog, [dotMatch, dotDens, 2*n_rds_each_disp]
        self.deltaLog_odd = self.compute_deltaLog(ref_stats, w_ref)
        self.disp_labels = ref_stats["labels"]  # [dotMatch, dotDens, 2*n_rds_each_disp]

        # load psycho data
        filename = f"Psychophysics/data/{self.config_psycho.experiment_id}/psycho_stat_all_df.pt"
        psycho_df = torch.load(
            filename, weights_only=False
        )  # [dotDens, dotMatch1, sbjID, mean_correct, sem_correct]

        # Rounding to avoid floating-point indexing issues
        psycho_df["dotDens"] = psycho_df["dotDens"].round(3)
        self.psycho_mean, self.psycho_sem = self.compute_pscyho_data(psycho_df)

    def update_network_config(
        self, interaction: str, seed: int, epoch: int, iter: int
    ) -> None:
        """
        Update the network configuration and directories for storing
        the results
        """

        # old config, for printing purposes
        interaction_old = self.binocular_interaction
        seed_old = self.seed
        epoch_old = self.epoch
        iter_old = self.iter
        # batch_size_rds_old = self.batch_size_rds

        # update binocular_interaction, seed, epoch, iter, and model_pretrained in
        # the class and config
        self.binocular_interaction = interaction
        self.config.binocular_interaction = interaction
        self.seed = seed
        self.config.seed = seed
        self.config.experiment_id = seed
        self.epoch = epoch
        self.config.epoch_to_load = epoch
        self.iter = iter
        self.config.iter_to_load = iter
        self.model_pretrained = f"epoch_{self.epoch}_iter_{self.iter}_model_best.pth.tar"  # pretrained file name, e.g: epoch_1_model.pth.tar
        self.config.model_pretrained = self.model_pretrained

        # update the experiment directories based on the new interaction
        self.save_dir = (
            f"{self.model_name}/run/{self.dataset}/"
            + f"bino_interaction_{self.binocular_interaction}/"
        )
        self.experiment_dir = f"{self.save_dir}/" + f"experiment_{self.seed}"

        # update folders for pgm
        self._create_psycho_pgm_dir()

        print(
            "==============================================================\n"
            + f"Updating {self.model_name} config:\n"
            + "==============================================================\n"
            + f"Binocular interaction: {interaction_old} => {self.config.binocular_interaction}\n"
            + f"Seed: {seed_old} => {self.config.seed}\n"
            + f"Epoch: {epoch_old} => {self.config.epoch_to_load}\n"
            + f"Iter: {iter_old} => {self.config.iter_to_load}\n"
            + f"Experiment directory: {self.experiment_dir}\n"
            + f"Psycho_PGM directory: {self.psycho_pgm_dir}\n"
            + "==============================================================\n"
        )

    def compute_pscyho_data(self, psycho_df):

        dotMatch_list = np.array([0.0, 0.5, 1.0])
        dotDens_list = np.arange(1, 10) / 10

        # Calculate group mean and SEM across participants
        psycho_stat = (
            psycho_df.groupby(["dotMatch1", "dotDens"])["mean_correct"]
            .agg(["mean", "sem", "count"])
            .reset_index()
        )

        # Group-average performance [dotMatch, dotDens]
        psycho_mean = (
            psycho_stat.pivot(
                index="dotMatch1",
                columns="dotDens",
                values="mean",
            )
            .reindex(
                index=dotMatch_list,
                columns=dotDens_list,
            )
            .to_numpy()
        )

        # SEM across participants [dotMatch, dotDens]
        psycho_sem = (
            psycho_stat.pivot(
                index="dotMatch1",
                columns="dotDens",
                values="sem",
            )
            .reindex(
                index=dotMatch_list,
                columns=dotDens_list,
            )
            .to_numpy()
        )

        assert np.isfinite(psycho_mean).all()

        # print(psycho_mean.shape)  # [dotMatch, dotDens]
        # print(psycho_sem.shape)  # [dotMatch, dotDens]

        # psycho_mean[0]  # aRDS
        # psycho_mean[1]  # hmRDS
        # psycho_mean[2]  # cRDS

        return psycho_mean, psycho_sem

    def loss_mse(
        self,
        model_pred: Float[np.ndarray, "dotMatch dotDens"],
        psycho_mean: Float[np.ndarray, "dotMatch dotDens"],
    ):
        """
        Mean squared error between predicted model's 2AFC performance
        and human performance.

        Args:
            model_pred: [dotMatch, dotDens]
            psycho_mean: [dotMatch, dotDens]
        """

        if model_pred.shape != psycho_mean.shape:
            raise ValueError("Shape mismatch.")

        return np.mean((model_pred - psycho_mean) ** 2)

    def loss_bce(
        self,
        model_pred: Float[np.ndarray, "dotMatch dotDens"],
        psycho_mean: Float[np.ndarray, "dotMatch dotDens"],
        eps: float = 1e-12,
    ):
        """
        Binary cross-entropy with human proportion-correct
        values as soft targets.

        Args:
            model_pred: GC-Net predicted performance.
            psycho_mean: Human psychophysical performance.
        """

        model_pred = np.asarray(model_pred, dtype=np.float64)
        psycho_mean = np.asarray(psycho_mean, dtype=np.float64)

        # Numerical stability
        p = np.clip(model_pred, eps, 1.0 - eps)
        y = psycho_mean

        loss = -(y * np.log(p) + (1.0 - y) * np.log1p(-p))

        return loss.mean()

    from scipy.special import rel_entr

    def loss_kl(
        self,
        model_pred: Float[np.ndarray, "dotMatch dotDens"],
        psycho_mean: Float[np.ndarray, "dotMatch dotDens"],
        eps: float = 1e-12,
    ):
        """
        KL divergence:
        D_KL(P_human || P_DNN)
        """

        p = np.clip(
            np.asarray(model_pred, dtype=np.float64),
            eps,
            1.0 - eps,
        )

        y = np.asarray(psycho_mean, dtype=np.float64)

        loss = rel_entr(y, p) + rel_entr(1.0 - y, 1.0 - p)

        return loss.mean()

    def compute_pairwise_evidence(
        self,
        deltaLog_odd: Float[np.ndarray, "dotMatch dotDens n_rds"],
        disp_labels: Int[np.ndarray, "dotMatch dotDens n_rds"],
    ):
        """
        Args
        ----
        delta_log_odd:
            [dotMatch, dotDens, 2*n_rds_each_disp]

        disp_labels:
            [dotMatch, dotDens, 2*n_rds_each_disp]

        Returns
        -------
        evidence:
            Dictionary indexed by (dotMatch, dotDens).
            Each value contains all admissible near-far
            log-odds differences.
        """

        scores = np.asarray(deltaLog_odd, dtype=np.float64)
        labels = np.asarray(disp_labels)

        if scores.shape != labels.shape:
            raise ValueError("Score/label shape mismatch")

        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite evidence")

        if np.any(labels == 0):
            raise ValueError("Expected nonzero near/far labels")

        n_match, n_dens, _ = scores.shape
        evidence = {}

        for c in range(n_match):
            for k in range(n_dens):

                near = scores[c, k, labels[c, k] > 0]
                far = scores[c, k, labels[c, k] < 0]
                diff = near - far
                evidence[c, k] = diff

        return evidence

    def predict_psychometric(
        self, evidence, condition_shape, beta: float, position_bias: float, gamma: float
    ):
        """
        Predict GC-Net 2AFC performance.

        see eq. 1 in Wichmann & Hill 2001:
        The psychometric function: I. Fitting, sampling, and goodness of fit
        https://link.springer.com/article/10.3758/BF03194544

        gamma:  lower bound of psychometric function psi.
            base rate of performance in the absence of a signal.
            In forced-choice paradigms (n-AFC), this will usually
                be fixed at the reciprocal of the number of alternatives per trial.

        Returns:
            p_state1:  [dotMatch, dotDens]
        """

        p_state = np.full(condition_shape, np.nan)

        for (c, k), diff in evidence.items():

            # Near presented first
            # p1 = expit(beta * diff + position_bias).mean()  # state 1 (near first)
            # p2 = expit(beta * diff - position_bias).mean()  # state 2 (near second)
            # p_state[c, k] = 0.5 * (p1 + p2)
            # p_state[c, k] = expit(beta * diff + position_bias).mean()
            p_state[c, k] = (
                gamma + (1 - gamma) * expit(beta * diff + position_bias)
            ).mean()

        return p_state

    def fit_psychometric(
        self,
        evidence,
        psycho_mean: Float[np.ndarray, "dotMatch dotDens"],
        loss_type: str,
        fit_mask: np.ndarray | None = None,
    ):
        """
        Fit logistic psychometric response model using
        human psychophysics proportion-correct data.

        Args:
            evidence:
                Dictionary containing pairwise GC-Net
                evidence differences.

            human_mean:
                [dotMatch, dotDens]

            fit_mask:
                [dotMatch, dotDens].
                Boolean mask indicating fitting conditions.

        Returns:
            Dictionary containing fitted parameters,
            predicted performance, and optimization results.
        """

        psycho_mean = np.asarray(psycho_mean, dtype=np.float64)
        shape = psycho_mean.shape

        # set fit_mask
        if fit_mask is None:
            fit_mask = np.ones(shape, dtype=bool)
        fit_mask = np.asarray(fit_mask, dtype=bool)
        if fit_mask.shape != shape or not fit_mask.any():
            raise ValueError("Invalid fitting mask.")

        # set loss functions
        loss_fn = self.loss_fns[loss_type]

        # Objective function
        def objective(theta):

            beta = theta[0]
            position_bias = theta[1]
            gamma = theta[2]

            # Predict performance for all conditions
            model_pred = self.predict_psychometric(
                evidence, shape, beta, position_bias, gamma
            )

            loss = loss_fn(
                model_pred[fit_mask],
                psycho_mean[fit_mask],
            )

            return loss

        # Parameter initialization and constraints
        starts = [
            [beta0, bias0, gamma0]
            for beta0 in (-1.0, -0.1, 0.1, 1.0)
            for bias0 in (-3.0, -1.0, -0.1, 0.1, 1.0, 3.0)
            for gamma0 in (-1.0, -0.5, -0.25, 0.25, 0.5, 1.0)
        ]
        bounds = [
            (-3.0, 3.0),  # bound for beta
            (-3.0, 3.0),  # bound for alpha (position_bias)
            (-1.0, 1.0),  # bound for gamma
        ]

        # Multiple initializations
        fits = [
            minimize(
                objective,
                x0=start,
                method="L-BFGS-B",
                bounds=bounds,
            )
            for start in starts
        ]

        # Select successful optimization results
        valid_fits = [fit for fit in fits if fit.success and np.isfinite(fit.fun)]

        if not valid_fits:
            raise RuntimeError("Parameter optimization failed.")

        # Select the best solution
        best = min(valid_fits, key=lambda x: x.fun)
        beta_hat = best.x[0]
        bias_hat = best.x[1]
        gamma_hat = best.x[2]

        # Predict all experimental conditions
        model_pred = self.predict_psychometric(
            evidence, shape, beta_hat, bias_hat, gamma_hat
        )

        # Always report true MSE/RMSE, regardless of optimized loss
        mse = np.mean((model_pred[fit_mask] - psycho_mean[fit_mask]) ** 2)

        return {
            "beta": beta_hat,
            "position_bias": bias_hat,
            "gamma": gamma_hat,
            "loss": best.fun,
            "loss_type": loss_type,
            "mse": mse,
            "rmse": np.sqrt(mse),
            "p_correct": model_pred,
            "fit_mask": fit_mask,
            "optimizer": best,
        }

    def fit_wrapper(self):

        # compute model evidence
        evidence = self.compute_pairwise_evidence(
            self.deltaLog_odd,
            self.disp_labels,
        )

        # Fit both beta and position_bias magnitude
        results = self.fit_psychometric(
            evidence=evidence, loss_type=self.loss_type, psycho_mean=self.psycho_mean
        )

        print(f"Beta: {results['beta']:.6f}")
        print(f"Position bias: {results['position_bias']:.6f}")
        print(f"Gamma: {results['gamma']:.6f}")
        print(f"loss: {results['loss']:.6f}")
        print(f"{self.loss_type}: {results['mse']:.6f}")
        print(f"RMSE: {results['rmse']:.6f}")

        # Predicted 2AFC performance [3, 9]
        # p_dnn = results["p_correct"]

        rds_names = ["aRDS", "hmRDS", "cRDS"]
        beta_rds = np.empty(3)
        pos_bias_rds = np.empty(3)
        gamma_rds = np.empty(3)
        # p_dnn_rds = np.empty_like(self.psycho_mean)

        for c, rds_name in enumerate(rds_names):

            fit_mask = np.zeros(self.psycho_mean.shape, dtype=bool)
            fit_mask[c, :] = True

            result = self.fit_psychometric(
                evidence=evidence,
                loss_type=self.loss_type,
                psycho_mean=self.psycho_mean,
                fit_mask=fit_mask,
            )

            beta_rds[c] = result["beta"]
            pos_bias_rds[c] = result["position_bias"]
            gamma_rds[c] = result["gamma"]
            # p_dnn_rds[c] = result["p_correct"][c]

            print(
                f"{rds_name}: beta = {beta_rds[c]:.4f}, pos_bias = {pos_bias_rds[c]:.4f}, gamma = {gamma_rds[c]:.4f}, RMSE = {result['rmse']:.4f}"
            )

        # save fitting results
        torch.save(results, f"{self.psycho_pgm_dir}/psycho_pgm_fit.pt")

        return results, beta_rds, pos_bias_rds

    def compute_loss_interactions(self):
        # load fitting results data all binocular interactions and seeds
        loss_mean_all: dict[str, float] = {}
        loss_sem_all: dict[str, float] = {}
        mse_mean_all: dict[str, float] = {}
        mse_sem_all: dict[str, float] = {}
        for interaction in self.config.interactions:

            loss_seeds = np.empty(len(self.config.seed_to_analyse), np.float32)
            mse_seeds = np.empty_like(loss_seeds)
            for s, seed in enumerate(self.config.seed_to_analyse):

                # interaction = "sum_diff"
                if interaction == "default":
                    epoch2load, iter2load = self.config.epoch_iter_to_load_default[s]
                elif interaction == "bem":
                    epoch2load, iter2load = self.config.epoch_iter_to_load_bem[s]
                elif interaction == "cmm":
                    epoch2load, iter2load = self.config.epoch_iter_to_load_cmm[s]
                else:  # sum_diff
                    epoch2load, iter2load = self.config.epoch_iter_to_load_sum_diff[s]
                # s = 0

                # udpate network configuration and directory addresses
                self.update_network_config(interaction, seed, epoch2load, iter2load)

                # load data
                results = torch.load(
                    f"{self.psycho_pgm_dir}/psycho_pgm_fit.pt",
                    weights_only=False,
                )

                # store to buffer
                loss_seeds[s] = results["loss"]
                mse_seeds[s] = results["mse"]

            # average across seeds and store it to buffer
            loss_mean_all[interaction] = loss_seeds.mean()
            loss_sem_all[interaction] = sem(loss_seeds)
            mse_mean_all[interaction] = mse_seeds.mean()
            mse_sem_all[interaction] = sem(loss_seeds)

        # save data
        filename = f"{self.save_dir}/../bino_interaction_group/psycho_pgm_loss_mean_all_interactions.pt"
        torch.save(loss_mean_all, filename)
        filename = f"{self.save_dir}/../bino_interaction_group/psycho_pgm_loss_sem_all_interactions.pt"
        torch.save(loss_sem_all, filename)
        filename = f"{self.save_dir}/../bino_interaction_group/psycho_pgm_mse_mean_all_interactions.pt"
        torch.save(mse_mean_all, filename)
        filename = f"{self.save_dir}/../bino_interaction_group/psycho_pgm_mse_sem_all_interactions.pt"
        torch.save(mse_sem_all, filename)

        print(f"Average loss {self.loss_type}:")
        print(loss_mean_all)
        print(f"SEM loss {self.loss_type}:")
        print(loss_mean_all)
        print(f"Average MSE:")
        print(mse_mean_all)
        print(f"SEM MSE:")
        print(mse_sem_all)

    def plotLine_psycho_pgm_fit(self, save_flag: bool = True):

        # load fitting results data
        results = torch.load(
            f"{self.psycho_pgm_dir}/psycho_pgm_fit.pt", weights_only=False
        )

        # compute model prediction
        evidence = self.compute_pairwise_evidence(self.deltaLog_odd, self.disp_labels)
        beta = results["beta"]
        alpha = results["position_bias"]
        gamma = results["gamma"]

        def model_predict(
            delta: Float[np.ndarray, "n_samples"],
            beta: float,
            alpha: float,
            gamma: float,
        ) -> Float[np.ndarray, "n_samples n_samples"]:
            """
            see eq. 1 in Wichmann & Hill 2001:
            The psychometric function: I. Fitting, sampling, and goodness of fit
            https://link.springer.com/article/10.3758/BF03194544

            gamma:  lower bound of psychometric function psi.
                base rate of performance in the absence of a signal.
                In forced-choice paradigms (n-AFC), this will usually
                    be fixed at the reciprocal of the number of alternatives per trial.
            """

            # psi = expit(beta * delta + alpha)
            psi = gamma + (1 - gamma) * expit(beta * delta + alpha)

            return psi

        n_dotMatch, n_dotDens, _ = self.deltaLog_odd.shape
        p_2afc = np.empty((n_dotMatch, n_dotDens), dtype=np.float32)
        p_2afc_std = np.empty_like(p_2afc)

        for (dotMatch, dotDens), delta in evidence.items():

            p_correct = model_predict(delta, beta, alpha, gamma)  # [n_rds]
            p_2afc[dotMatch, dotDens] = p_correct.mean()
            p_2afc_std[dotMatch, dotDens] = p_correct.std()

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

        def model_predict(
            delta: Float[np.ndarray, "n_samples"],
            beta: float,
            alpha: float,
            gamma: float,
        ) -> Float[np.ndarray, "n_samples n_samples"]:
            """
            see eq. 1 in Wichmann & Hill 2001:
            The psychometric function: I. Fitting, sampling, and goodness of fit
            https://link.springer.com/article/10.3758/BF03194544

            gamma:  lower bound of psychometric function psi.
                base rate of performance in the absence of a signal.
                In forced-choice paradigms (n-AFC), this will usually
                    be fixed at the reciprocal of the number of alternatives per trial.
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

        if save_flag == 1:
            fig.savefig(
                f"{self.psycho_pgm_dir}/../../plots/PlotLine_2afc_{self.binocular_interaction}_seeds.pdf",
                dpi=600,
                bbox_inches="tight",
            )

    def plotLine_model_prediction_as_function_beta(self, save_flag: bool = True):

        # load fitting results
        filename = f"{psycho_pgm.psycho_pgm_dir}/psycho_pgm_fit.pt"
        results = torch.load(filename, weights_only=False)
        beta = results["beta"]
        gamma = results["gamma"]
        pos_bias = results["position_bias"]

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
        if save_flag == 1:
            save_dir = f"{self.save_dir}/../bino_interaction_group/plots"
            if not os.path.exists(save_dir):
                os.makedirs(save_dir, exist_ok=True)

            fig.savefig(
                f"{save_dir}/plotBar_psycho_pgm_loss_all_interactions.pdf",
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

            save_dir = f"{self.save_dir}/../bino_interaction_group/plots"
            if not os.path.exists(save_dir):
                os.makedirs(save_dir, exist_ok=True)

            fig.savefig(
                f"{save_dir}/plotBar_psycho_pgm_loss_all_interactions_and_networks.pdf",
                dpi=600,
                bbox_inches="tight",
            )

            # Descriptive statistics and ranking
            save_dir = f"{self.save_dir}/../bino_interaction_group/stats"
            if not os.path.exists(save_dir):
                os.makedirs(save_dir, exist_ok=True)
            loss_df.to_csv(
                f"{save_dir}/psycho_pgm_mse_model_ranking.csv",
                index=False,
            )

            # All 28 comparisons
            stat_results.to_csv(
                f"{save_dir}/psycho_pgm_mse_pairwise_statistics.csv",
                index=False,
            )

            # Seven comparisons involving lowest-MSE model
            best_comparisons.to_csv(
                f"{save_dir}/psycho_pgm_mse_best_model_comparisons.csv",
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
                f"{save_dir}/psycho_pgm_mse_statistical_summary.csv",
                index=False,
            )
            print(f"\nResults saved to:\n{save_dir}")
