# %%
import torch
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize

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

        # load data necessary for fitting PGM to psychophysics data
        self.load_data()

        self.loss_fns = {"mse": self.loss_mse, "bce": self.loss_bce}
        self.loss_type = config_psycho.loss_type
        if self.loss_type not in self.loss_fns:
            raise ValueError(f"loss_type must be one of {list(self.loss_fns)}")

    def load_data(self):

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
        condition_shape,
        beta: float,
        position_bias: float,
    ):
        """
        Predict GC-Net 2AFC performance.

        Returns:
            p_state1:  [dotMatch, dotDens]
        """

        p_state = np.full(condition_shape, np.nan)

        for (c, k), diff in evidence.items():

            # Near presented first
            # p1 = expit(beta * diff + position_bias).mean()  # state 1 (near first)
            # p2 = expit(beta * diff - position_bias).mean()  # state 2 (near second)
            # p_state[c, k] = 0.5 * (p1 + p2)
            p_state[c, k] = expit(beta * diff + position_bias).mean()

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

            # Predict performance for all conditions
            model_pred = self.predict_psychometric(
                evidence,
                shape,
                beta,
                position_bias,
            )

            loss = loss_fn(
                model_pred[fit_mask],
                psycho_mean[fit_mask],
            )

            return loss

        # Parameter initialization and constraints
        starts = [
            [beta0, bias0]
            for beta0 in (-1.0, -0.1, 0.1, 1.0)
            for bias0 in (-3.0, -1.0, -0.1, 0.1, 1.0, 3.0)
        ]
        bounds = [
            (-1.0, 1.0),  # bound for beta
            (-3.0, 3.0),  # bound for alpha (position_bias)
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

        # Predict all experimental conditions
        model_pred = self.predict_psychometric(
            evidence,
            shape,
            beta_hat,
            bias_hat,
        )

        # Always report true MSE/RMSE, regardless of optimized loss
        mse = np.mean((model_pred[fit_mask] - psycho_mean[fit_mask]) ** 2)

        return {
            "beta": beta_hat,
            "position_bias": bias_hat,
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
        print(f"loss: {results['loss']:.6f}")
        print(f"{self.loss_type}: {results['mse']:.6f}")
        print(f"RMSE: {results['rmse']:.6f}")

        # Predicted 2AFC performance [3, 9]
        # p_dnn = results["p_correct"]

        rds_names = ["aRDS", "hmRDS", "cRDS"]
        beta_rds = np.empty(3)
        pos_bias_rds = np.empty(3)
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
            # p_dnn_rds[c] = result["p_correct"][c]

            print(
                f"{rds_name}: beta = {beta_rds[c]:.4f}, pos_bias = {pos_bias_rds[c]:.4f}, RMSE = {result['rmse']:.4f}"
            )

        return results, beta_rds, pos_bias_rds

    def plot_fit(self, results):

        evidence = self.compute_pairwise_evidence(self.deltaLog_odd, self.disp_labels)
        beta = results["beta"]
        alpha = results["position_bias"]

        def compute_prob_x1_x2(
            delta: Float[np.ndarray, "n_samples"],
            beta: float,
            alpha: float,
        ) -> Float[np.ndarray, "n_samples n_samples"]:

            psi = expit(beta * delta + alpha)

            return psi

        n_dotMatch, n_dotDens, _ = self.deltaLog_odd.shape
        p_2afc = np.empty((n_dotMatch, n_dotDens), dtype=np.float32)
        p_2afc_std = np.empty_like(p_2afc)

        for (dotMatch, dotDens), delta in evidence.items():

            p_correct = compute_prob_x1_x2(delta, beta, alpha)  # [n_rds]

            # use = ~np.eye(len(idx_near), dtype=bool)
            # p_2afc[dm, dd] = p_correct[use].mean()
            # p_2afc_std[dm, dd] = p_correct[use].std()
            p_2afc[dotMatch, dotDens] = p_correct.mean()
            p_2afc_std[dotMatch, dotDens] = p_correct.std()

        self.plotLine_2afc_performance(
            p_2afc,
            p_2afc_std,
            save_flag=False,
        )
