# %%
import torch

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.special import rel_entr
from scipy.optimize import minimize
from scipy.stats import sem

import os
from pathlib import Path
from jaxtyping import Float, Int

from PGM.pgm import PGM
from config.config_bnn import ConfigBNN
from config.config_gcnet_lr import ConfigGCNet
from config.config_psycho import ConfigPsycho


# %%
class PsychoPGM(PGM):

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

    def _load_data(self):

        # find seed index
        # seed_idx = self.config.seed_to_analyse.index(self.seed)

        # if self.binocular_interaction == "default":
        #     epoch, iter2load = self.config.epoch_iter_to_load_default[seed_idx]
        # elif self.binocular_interaction == "bem":
        #     epoch, iter2load = self.config.epoch_iter_to_load_bem[seed_idx]
        # elif self.binocular_interaction == "cmm":
        #     epoch, iter2load = self.config.epoch_iter_to_load_cmm[seed_idx]
        # else:  # sum_diff
        #     epoch, iter2load = self.config.epoch_iter_to_load_sum_diff[seed_idx]

        # load activation stats for each eye reference
        # path = Path(self.save_dir, f"experiment_{self.seed}", f"pgm_iter_{iter2load}")
        self.ref_stats = torch.load(f"{self.pgm_dir}/ref_stats.pt", weights_only=False)
        self.ref_stats_static = torch.load(
            f"{self.pgm_dir}/ref_stats_static.pt", weights_only=False
        )

        # load reference weights
        self.w_ref = torch.load(
            f"{self.pgm_dir}/reference_weight.pt", weights_only=False
        )
        self.w_ref_static = torch.load(
            f"{self.pgm_dir}/reference_weight_static.pt", weights_only=False
        )

        # compute deltaLog, [dotMatch, dotDens, 2*n_rds_each_disp]
        self.deltaLog_odd = self.compute_deltaLog(self.ref_stats, self.w_ref)
        self.disp_labels = self.ref_stats[
            "labels"
        ]  # [dotMatch, dotDens, 2*n_rds_each_disp]

        # load psycho data
        filename = f"Psychophysics/data/{self.config_psycho.experiment_id}/psycho_stat_all_df.pt"
        psycho_df = torch.load(
            filename, weights_only=False
        )  # [dotDens, dotMatch1, sbjID, mean_correct, sem_correct]

        # Rounding to avoid floating-point indexing issues
        psycho_df["dotDens"] = psycho_df["dotDens"].round(3)
        self.psycho_mean, self.psycho_sem = self.compute_pscyho_data(psycho_df)

    def _create_psycho_pgm_dir(self):

        # parent folder
        self.parent_dir = os.path.abspath(f"{os.curdir}")

        # saving directory
        self.psycho_pgm_dir = os.path.join(
            self.experiment_dir, f"psycho_pgm_{self.config.iter_to_load}"
        )
        if not os.path.exists(self.psycho_pgm_dir):
            os.makedirs(self.psycho_pgm_dir)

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
        self.save_dir = os.path.join(
            self.model_name,
            "run",
            self.dataset,
            f"bino_interaction_{self.binocular_interaction}",
        )
        # self.experiment_dir = f"{self.save_dir}/" + f"experiment_{self.seed}"
        self.experiment_dir = os.path.join(self.save_dir, f"experiment_{self.seed}")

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
            + f"Save directory: {self.save_dir}\n"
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
        self,
        evidence,
        var: Float[np.ndarray, "dotMatch dotDens"],
        condition_shape,
        beta: float,
        position_bias: float,
        gamma: float,
        lapse: float,
        dotCorr: Float[np.ndarray, "dotMatch dotDens"],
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

        for (dm, dd), diff in evidence.items():

            # Near presented first
            # p1 = (
            #     gamma + (1 - gamma) * expit(beta * diff + position_bias)
            # ).mean()  # state 1 (near first)
            # p2 = (
            #     gamma + (1 - gamma) * expit(beta * diff - position_bias)
            # ).mean()  # state 2 (near second)
            # p_state[c, k] = 0.5 * (p1 + p2)
            # p_state[c, k] = (
            #     gamma
            #     + 0.5
            #     * (1 - 2 * gamma)
            #     * (
            #         expit(beta * diff + position_bias)
            #         + expit(beta * diff - position_bias)
            #     )
            # ).mean()
            # p_state[c, k] = (
            #     (gamma + lapse / np.sqrt(var[c, k]))
            #     + (1 - gamma - lapse / np.sqrt(var[c, k]))
            #     * expit(beta * (diff + 1.0 / np.sqrt(var[c, k])) + position_bias)
            # ).mean()
            p_correct = self.compute_prob_x1_x2(
                deltaLog_x1=diff,
                deltaLog_x2=0.0,
                var_beta=var[dm, dd],
                beta=beta,
                alpha=position_bias,
                gamma=gamma,
                lapse=lapse,
                dotCorr=dotCorr[dm, dd],
            )
            p_state[dm, dd] = p_correct.mean()

        return p_state

    def fit_psychometric(
        self,
        evidence,
        var: Float[np.ndarray, "dotMatch, dotDens"],
        dotCorr: Float[np.ndarray, "dotMatch, dotDens"],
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
            lapse = theta[3]
            # kappa = theta[4]

            # Predict performance for all conditions
            model_pred = self.predict_psychometric(
                evidence, var, shape, beta, position_bias, gamma, lapse, dotCorr
            )

            loss = loss_fn(
                model_pred[fit_mask],
                psycho_mean[fit_mask],
            )

            return loss

        # Parameter initialization and constraints
        starts = [
            [beta0, bias0, gamma0, lapse0]
            for beta0 in (-3.0, -1.0, -0.1, 0.1, 1.0, 3.0)
            for bias0 in (-2.0, -0.5, 0.5, 2.0)
            for gamma0 in (0.0, 0.25, 0.5)
            # for lapse0 in (0.0, 0.02, 0.1)
            for lapse0 in (-0.1, -0.02, 0.0, 0.02, 0.1)
        ]
        bounds = [
            (-5.0, 5.0),  # bound for beta
            (-6.0, 6.0),  # bound for alpha (position_bias)
            (0.0, 1.0),  # bound for gamma
            (-0.5, 0.5),  # bound for lapse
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
        lapse_hat = best.x[3]
        # kappa_hat = best.x[4]

        # Predict all experimental conditions
        model_pred = self.predict_psychometric(
            evidence, var, shape, beta_hat, bias_hat, gamma_hat, lapse_hat, dotCorr
        )

        # Always report true MSE/RMSE, regardless of optimized loss
        mse = np.mean((model_pred[fit_mask] - psycho_mean[fit_mask]) ** 2)

        return {
            "beta": beta_hat,
            "position_bias": bias_hat,
            "gamma": gamma_hat,
            "lapse": lapse_hat,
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
        # var_noise = self.ref_stats["var_spatial_deltaLog"]
        var_noise = self.ref_stats["var_between_deltaLog"]
        # weighted variance, [dotMatch, dotDens]
        var_beta = np.einsum("rmd, rmd -> md", self.w_ref, var_noise, optimize=True)

        # dot correlation
        n_dotDens = len(self.config.dotDens_list)
        dotCorr = np.vstack(
            [-np.ones(n_dotDens), np.zeros(n_dotDens), np.ones(n_dotDens)]
        )  # [dotMatch, dotDens]

        results = self.fit_psychometric(
            evidence=evidence,
            var=var_beta,
            dotCorr=dotCorr,
            loss_type=self.loss_type,
            psycho_mean=self.psycho_mean,
        )

        print(f"Beta: {results['beta']:.6f}")
        print(f"Position bias: {results['position_bias']:.6f}")
        print(f"Gamma: {results['gamma']:.6f}")
        print(f"Lapse: {results['lapse']:.6f}")
        # print(f"kappa: {results['kappa']:.6f}")
        print(f"loss: {results['loss']:.6f}")
        print(f"{self.loss_type}: {results['mse']:.6f}")
        print(f"RMSE: {results['rmse']:.6f}")

        # save fitting results
        torch.save(results, f"{self.psycho_pgm_dir}/psycho_pgm_fit.pt")

        return results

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

    def weighted_posterior(
        self,
        posterior_spatial_avg: Float[np.ndarray, "ref dotMatch dotDens n_rds disp"],
        w_ref: Float[np.ndarray, "ref dotMatch dotDens"],
        disp_indices: Int[np.ndarray, "disp"],
    ):
        """
        weighted-average posterior_near and posterior_far based on eye-reference weights.

        Args:
            posterior_spatial_avg [ref, dotMatch, dotDens, 2*n_rds_each_disp, disp]: posterior from gcnet
            w_ref [ref, dotMatch, dotDens]: weights based on eye-reference
            disp_indices [disp]: np.array([-96, -95, ..., 95])

        Returns:
            post_weighted [dotMatch, dotDens, 2*n_rds_each_disp, disp]
            post_near_weighted [dotMatch, dotDens, 2*n_rds_each_disp]
            post_far_weighted [dotMatch, dotDens, 2*n_rds_each_disp]
        """

        # weighted-sum posterior based on left and right reference
        post_weighted = np.einsum(
            "rmd, rmdnp -> mdnp", w_ref, posterior_spatial_avg, optimize=True
        )  # [dotMatch, dotDens, 2*n_rds_each_disp, disp]
        # post_weighted = np.einsum(
        #     "md, mdnp -> mdnp", w_ref[0], posterior_spatial_avg[0], optimize=True
        # )  # [dotMatch, dotDens, 2*n_rds_each_disp, disp]

        # get mask for near and far disparities
        mask_near = disp_indices > 0
        mask_far = disp_indices < 0

        # get near and far posterior then sum along disparity axis
        post_near_weighted = post_weighted[:, :, :, mask_near].sum(
            axis=-1
        )  # [dotMatch, dotDens, 2*n_rds_each_disp]
        post_far_weighted = post_weighted[:, :, :, mask_far].sum(
            axis=-1
        )  # [dotMatch, dotDens, 2*n_rds_each_disp]

        return post_weighted, post_near_weighted, post_far_weighted

    def compute_deltaLog(self, ref_stats, w_ref):

        # get roi-averaged posterior
        posterior_spatial_avg = ref_stats[
            "posterior_spatial_avg"
        ]  # [ref, dotMatch, dotDens, 2*n_trials, disp]

        # compute weighted-sum of posterior based on reference-weight
        disp_indices = self.model.disp_indices.flatten().cpu().numpy()
        post_weighted, post_near_weighted, post_far_weighted = self.weighted_posterior(
            posterior_spatial_avg, w_ref, disp_indices
        )  # [dotMatch, dotDens, 2*n_trials]

        # compute delta log of internal representation for each RDS
        eps = 1e-12
        deltaLog_odd = np.log(np.maximum(post_near_weighted, eps)) - np.log(
            np.maximum(post_far_weighted, eps)
        )  # [dotMatch, dotDens, 2*n_trials]

        return deltaLog_odd

    def compute_prob_x1_x2(
        self,
        deltaLog_x1: Float[np.ndarray, "n_samples"],
        deltaLog_x2: Float[np.ndarray, "n_samples"],
        var_beta: float,
        beta: float,
        alpha: float,
        gamma: float,
        lapse: float,
        dotCorr: float,
    ) -> Float[np.ndarray, "n_samples"]:
        """
        see eq. 1 in Wichmann & Hill 2001:
        The psychometric function: I. Fitting, sampling, and goodness of fit
        https://link.springer.com/article/10.3758/BF03194544

        gamma:  lower bound of psychometric function psi.
            base rate of performance in the absence of a signal.

        """

        # delta_deltaLog = deltaLog_x1 - deltaLog_x2 + 1.0 / np.sqrt(var_beta)
        delta_deltaLog = deltaLog_x1 - deltaLog_x2 - dotCorr / np.sqrt(var_beta)
        # delta_deltaLog = deltaLog_x1 - deltaLog_x2

        # psychometric function psi
        # psi = (gamma + lapse / np.sqrt(var_beta)) + (
        #     1 - gamma - lapse / np.sqrt(var_beta)
        # ) * expit(beta * delta_deltaLog + alpha)
        psi = (gamma - dotCorr * lapse / np.sqrt(var_beta)) + (
            1 - gamma + dotCorr * lapse / np.sqrt(var_beta)
        ) * expit(beta * delta_deltaLog + alpha)

        return psi

    def simulate_2afc(
        self,
        static: bool = False,
    ):

        # load ref_stats and w_ref
        if static:
            ref_stats = torch.load(
                f"{self.pgm_dir}/ref_stats_static.pt", weights_only=False
            )
            w_ref = torch.load(
                f"{self.pgm_dir}/reference_weight_static.pt", weights_only=False
            )  # [ref, dotMatch, dotDens]
        else:
            ref_stats = torch.load(f"{self.pgm_dir}/ref_stats.pt", weights_only=False)
            w_ref = torch.load(
                f"{self.pgm_dir}/reference_weight.pt", weights_only=False
            )  # [ref, dotMatch, dotDens]

        # load psycho_pgm fitting results
        results = torch.load(
            f"{self.psycho_pgm_dir}/psycho_pgm_fit.pt", weights_only=False
        )
        # get fitting params
        beta = results["beta"]
        pos_bias = results["position_bias"]
        gamma = results["gamma"]
        lapse = results["lapse"]

        # compute deltaLog, [dotMatch, dotDens, 2*n_rds_each_disp]
        deltaLog_odd = self.compute_deltaLog(ref_stats, w_ref)
        disp_labels = ref_stats["labels"]  # [dotMatch, dotDens, 2*n_rds_each_disp]
        var_noise = ref_stats["var_spatial_deltaLog"]
        # var_noise = self.ref_stats["var_between_deltaLog"]

        # weighted variance, [dotMatch, dotDens]
        var_beta = np.einsum("rmd, rmd -> md", w_ref, var_noise, optimize=True)
        # var_beta = ref_stats["var_spatial_deltaLog"].mean(
        #     axis=0
        # )  # averaged across eye-reference [dotMatch, dotDens]

        # dot correlation
        n_dotDens = len(self.config.dotDens_list)
        dotCorr = np.vstack(
            [-np.ones(n_dotDens), np.zeros(n_dotDens), np.ones(n_dotDens)]
        )  # [dotMatch, dotDens]

        n_dotMatch, n_dotDens, _ = deltaLog_odd.shape
        p_2afc = np.empty((n_dotMatch, n_dotDens), dtype=np.float32)
        p_2afc_std = np.empty_like(p_2afc)
        for dm in range(n_dotMatch):
            for dd in range(n_dotDens):

                idx_near = np.flatnonzero(disp_labels[dm, dd] > 0)
                idx_far = np.flatnonzero(disp_labels[dm, dd] < 0)

                deltaLog_near = deltaLog_odd[dm, dd, idx_near]  # [n_rds]
                deltaLog_far = deltaLog_odd[dm, dd, idx_far]  # [n_rds]

                # state 1: x1 = near, x2 = far (x1 is the correct response)
                # p_correct = self.compute_prob_x1_x2(
                #     deltaLog_near[:, None], deltaLog_far[None, :]
                # )  # [n_rds, n_rds]
                p_correct = self.compute_prob_x1_x2(
                    deltaLog_near,
                    deltaLog_far,
                    var_beta[dm, dd],
                    beta,
                    pos_bias,
                    gamma,
                    lapse,
                    dotCorr[dm, dd],
                )  # [n_rds]

                # use = ~np.eye(len(idx_near), dtype=bool)
                # p_2afc[dm, dd] = p_correct[use].mean()
                # p_2afc_std[dm, dd] = p_correct[use].std()
                p_2afc[dm, dd] = p_correct.mean()
                p_2afc_std[dm, dd] = p_correct.std()

        if static:
            torch.save(p_2afc, f"{self.psycho_pgm_dir}/p_2afc_static.pt")
            torch.save(p_2afc_std, f"{self.psycho_pgm_dir}/p_2afc_static_std.pt")
        else:
            torch.save(p_2afc, f"{self.psycho_pgm_dir}/p_2afc.pt")
            torch.save(p_2afc_std, f"{self.psycho_pgm_dir}/p_2afc_std.pt")

        return p_2afc, p_2afc_std
