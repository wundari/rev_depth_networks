# %% load necessary packages
import torch
from torch.utils.data import SequentialSampler

import os
import copy
import numpy as np

from pathlib import Path
from tqdm import tqdm
from scipy.stats import sem
from scipy.special import expit
from jaxtyping import Float, Int

from config.config_bnn import ConfigBNN
from config.config_gcnet_lr import ConfigGCNet
from RDS_analysis.rds_analysis_v2 import RDSAnalysis, RDSBankDataset

# from RDS_analysis.rds_layer_activation_analysis import RDS_LayerAct
from utilities.misc import NestedTensor


# %%
class PGM(RDSAnalysis):
    """
    Probabilistic graphical model (PGM) for analysing the behavioral responses of GCNet
    that includes variance and expected value of model's output as a function of dot
    density.

    The model based on PGM is relatively simple for this case.
    There are 3 random variables (RVs):
    1. X: input images: {cRDS, hmRDS, aRDS}
    2. Y: eye reference: {Left, Right}
    3. Z: disparity

    Essentially we want to compute P(Z|X):
    P(Z|X) = P((Z|X), Y=Left) + P((Z|X), Y=Right)
           = P(Z|X, Y=Left) * P(Y=Left|X) + P(Z|X, Y=Right) * P(Y=Right|X)
    """

    def __init__(self, config: ConfigBNN | ConfigGCNet) -> None:

        super().__init__(config)

        self.n_rds_each_disp = config.n_rds_each_disp

        # create folders for pgm analysis
        self._create_pgm_dir()

    def _create_pgm_dir(self):

        # create folders for pgm data
        self.pgm_dir = os.path.join(
            self.experiment_dir, f"pgm_iter_{self.config.iter_to_load}"
        )
        if not os.path.exists(self.pgm_dir):
            os.makedirs(self.pgm_dir)

        # create folders for pgm plots
        self.pgm_plot_dir = os.path.join(self.pgm_dir, "Plots")
        if not os.path.exists(self.pgm_plot_dir):
            os.makedirs(self.pgm_plot_dir)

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
        self.experiment_dir = os.path.join(self.save_dir, f"experiment_{self.seed}")

        # update folders for pgm
        self._create_pgm_dir()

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
            + f"PGM directory: {self.pgm_dir}\n"
            + "==============================================================\n"
        )

    def _compute_variance_based_on_expected_disp_and_deltaLog(
        self, ref_stats, static: bool = False, n_avg: int = 32
    ):
        """
        Compute variance decomposition based on expected
        disparity maps.

        Input:
            mu_disp:
                [ref, dotMatch, dotDens,
                 2*n_rds_each_disp, h_roi, w_roi]

        All returned arrays:
            [ref, dotMatch, dotDens]

        Note:
            For dynamic RDSs, this function modifies
            shared ref_stats arrays through temporal averaging (every n_avg).
        """

        ## compute total variance based on expected disparity and deltaLog
        mu_disp = ref_stats.pop(
            "mu_disp"
        )  # [ref, dotMatch, dotDens, 2*n_rds_each_disp, h_roi, w_roi]
        deltaLog = ref_stats.pop(
            "deltaLog"
        )  # [ref, dotMatch, dotDens, 2*n_rds_each_disp, h_roi, w_roi]
        n_trials = mu_disp.shape[3] // 2

        # --------------------------------------------------
        # Temporal integration for dynamic RDSs
        # --------------------------------------------------
        # for dynamic case, average mu_disp every 32 samples.
        # This corresponds to ~30 Hz dot refresh rate in the psychophysics experiment.

        if not static:
            assert n_trials % n_avg == 0, "n_rds_each_disp must be divisible by n_avg"
            n_trials //= n_avg

            def block_avg(x, axis):
                """
                Average consecutive blocks of n_avg samples along the sample axis.
                """
                shape = x.shape[:axis] + (2 * n_trials, n_avg) + x.shape[axis + 1 :]

                return x.reshape(shape).mean(axis=axis + 1)

            # check labels: every block must contain only one label
            labels_blk = ref_stats["labels"].reshape(
                *ref_stats["labels"].shape[:-1], 2 * n_trials, n_avg
            )
            assert np.all(labels_blk == labels_blk[..., :1])
            ref_stats["labels"] = labels_blk[..., 0]  # [dotMatch, dotDens, n_trials]

            # temporal averaging disparity map
            mu_disp = block_avg(
                mu_disp, axis=3
            )  # [ref, dotMatch, dotDens, 2*n_trials, h_roi, w_roi]

            # temporal average of deltaLog
            deltaLog = block_avg(deltaLog, axis=3)  # here deltaLog shape changes:
            # [ref, dotMatch, dotDens, 2*n_rds_each_disp, h_roi, w_roi] => [ref, dotMatch, dotDens, 2*n_trials, h_roi, w_roi]
            ref_stats["deltaLog"] = deltaLog

            ref_stats["roi_mean"] = block_avg(ref_stats["roi_mean"], axis=3)
            ref_stats["posterior_spatial_avg"] = block_avg(
                ref_stats["posterior_spatial_avg"], axis=3
            )

        # --------------------------------------------------
        # Spatial average for each presentation
        # --------------------------------------------------
        # spatial average across pixels for each disp_map (spatially-averaged disparity maps):
        mu_disp_spatial_avg = mu_disp.mean(
            axis=(-2, -1)
        )  # [ref, dotMatch, dotDens, 2*n_trials]
        disp_spatial_avg_near = mu_disp_spatial_avg[
            ..., n_trials:
        ]  # [ref, dotMatch, dotDens, n_trials]
        disp_spatial_avg_far = mu_disp_spatial_avg[
            ..., :n_trials
        ]  # [ref, dotMatch, dotDens, n_trials]

        deltaLog_spatial_avg = deltaLog.mean(
            axis=(-2, -1)
        )  # [ref, dotMatch, dotDens, 2*n_trials]
        deltaLog_spatial_avg_near = deltaLog_spatial_avg[
            ..., n_trials:
        ]  # [ref, dotMatch, dotDens, n_trials]
        deltaLog_spatial_avg_far = deltaLog_spatial_avg[
            ..., :n_trials
        ]  # [ref, dotMatch, dotDens, n_trials]

        # --------------------------------------------------
        # Computing variance components
        # --------------------------------------------------
        # 1. spatial variance (across pixels) within each disparity map,
        # then averaged over all disp-maps (include near and far)

        # spatial variance for expected disparity
        var_spatial_mu_disp = mu_disp.var(
            axis=(-2, -1),
        ).mean(
            axis=-1,
        )  # [ref, dotMatch, dotDens]

        # spatial variance for deltaLog
        var_spatial_deltaLog = deltaLog.var(axis=(-2, -1)).mean(
            axis=-1
        )  # [ref, dotMatch, dotDens]

        # 2. Within-disparity variance: variance across spatially-averaged-disp_maps WITHIN each near/far disp
        if static:
            var_within_mu_disp = np.zeros_like(
                var_spatial_mu_disp
            )  # [ref, dotMatch, dotDens]

            var_within_deltaLog = np.zeros_like(
                var_spatial_deltaLog
            )  # [ref, dotMatch, dotDens]

        else:  # dynamic
            # calculate variance across the spatially-averaged disparity maps
            # within variance for expected disparity
            var_near = disp_spatial_avg_near.var(axis=-1)  # [ref, dotMatch, dotDens]
            var_far = disp_spatial_avg_far.var(axis=-1)  # [ref, dotMatch, dotDens]
            var_within_mu_disp = 0.5 * (var_near + var_far)  # [ref, dotMatch, dotDens]

            # within variance for deltaLog
            var_near = deltaLog_spatial_avg_near.var(
                axis=-1
            )  # [ref, dotMatch, dotDens]
            var_far = deltaLog_spatial_avg_far.var(axis=-1)  # [ref, dotMatch, dotDens]
            var_within_deltaLog = 0.5 * (var_near + var_far)  # [ref, dotMatch, dotDens]

        # 3. variance between spatially-averaged-disp_map-near vs spatially-averaged-disp_map-far
        if static:
            var_between_mu_disp = (
                0.25 * (disp_spatial_avg_near - disp_spatial_avg_far) ** 2
            ).mean(
                axis=-1
            )  # [ref, dotMatch, dotDens]

            var_between_deltaLog = (
                0.25 * (deltaLog_spatial_avg_near - deltaLog_spatial_avg_far) ** 2
            ).mean(
                axis=-1
            )  # [ref, dotMatch, dotDens]

        else:  # dynamic
            var_between_mu_disp = (
                0.25
                * (
                    disp_spatial_avg_near.mean(axis=-1)
                    - disp_spatial_avg_far.mean(axis=-1)
                )
                ** 2
            )  # [ref, dotMatch, dotDens]

            var_between_deltaLog = (
                0.25
                * (
                    deltaLog_spatial_avg_near.mean(axis=-1)
                    - deltaLog_spatial_avg_far.mean(axis=-1)
                )
                ** 2
            )  # [ref, dotMatch, dotDens]

        # sum all variances
        var_total_mu_disp = (
            var_spatial_mu_disp + var_within_mu_disp + var_between_mu_disp
        )  # [ref, dotMatch, dotDens]

        var_total_deltaLog = (
            var_spatial_deltaLog + var_within_deltaLog + var_between_deltaLog
        )  # [ref, dotMatch, dotDens]

        # get total variance directly from mu_disp (cross-checking with var_total)
        if static:
            pairs = np.stack(
                [
                    mu_disp[:, :, :, :n_trials],
                    mu_disp[:, :, :, n_trials:],
                ],
                axis=3,
            )  # [ref, dotMatch, dotDens, 2, n, h, w]
            var_total_baseline_mu_disp = pairs.var(axis=(3, -2, -1)).mean(
                axis=-1
            )  # [ref, dotMatch, dotDens]

            pairs = np.stack(
                [
                    deltaLog[:, :, :, :n_trials],
                    deltaLog[:, :, :, n_trials:],
                ],
                axis=3,
            )  # [ref, dotMatch, dotDens, 2, n, h, w]
            var_total_baseline_deltaLog = pairs.var(axis=(3, -2, -1)).mean(
                axis=-1
            )  # [ref, dotMatch, dotDens]

        else:  # dynamic
            var_total_baseline_mu_disp = mu_disp.var(
                axis=(-3, -2, -1)
            )  # [ref, dotMatch, dotDens]

            var_total_baseline_deltaLog = deltaLog.var(
                axis=(-3, -2, -1)
            )  # [ref, dotMatch, dotDens]

        # cross-check
        # np.testing.assert_allclose(var_total_mu_disp, var_total_baseline_mu_disp, rtol=1e-4, atol=1e-6)
        # np.testing.assert_allclose(var_total_deltaLog, var_total_baseline_deltaLog, rtol=1e-4, atol=1e-6)

        return (
            var_spatial_mu_disp,
            var_spatial_deltaLog,
            var_within_mu_disp,
            var_within_deltaLog,
            var_between_mu_disp,
            var_between_deltaLog,
            var_total_mu_disp,
            var_total_deltaLog,
            var_total_baseline_mu_disp,
            var_total_baseline_deltaLog,
        )

    def _compute_variance_based_on_deltaLog(
        self, ref_stats, static: bool = False, n_avg: int = 32
    ):
        """
        Compute variance components of log-odds maps for
        static and dynamic RDS presentations.

        Inputs
        ------
        deltaLog:
            [ref, dotMatch, dotDens, 2*n_rds_each_disp,
             h_roi, w_roi]

        Returns
        -------
        var_spatial_deltaLog:
            Spatial variance within presentations.

        var_within_deltaLog:
            Variance across presentations of the
            same physical disparity.

        var_between_deltaLog:
            Variance explained by the separation
            between physical near and far responses.

        var_total_deltaLog:
            Sum of the three variance components.

        var_total_baseline_deltaLog:
            Direct calculation of total variance.

        All returned arrays have shape:
            [ref, dotMatch, dotDens]
        """

        # --------------------------------------------------
        # Load data
        # --------------------------------------------------
        deltaLog = ref_stats.pop(
            "deltaLog"
        )  # [ref, dotMatch, dotDens, 2*n_rds_each_disp, h_roi, w_roi]
        labels = ref_stats["labels"]
        n_trials = deltaLog.shape[3] // 2

        # --------------------------------------------------
        # Temporal integration
        # --------------------------------------------------
        # for dynamic case, average mu_disp every 32 samples.
        # This corresponds to ~30 Hz dot refresh rate in the psychophysics experiment.
        if not static:  # dynamic
            assert n_trials % n_avg == 0, "n_rds_each_disp must be divisible by n_avg"
            n_trials //= n_avg

            def block_avg(x, axis):
                """
                Average consecutive blocks of n_avg samples along the sample axis.
                """
                shape = x.shape[:axis] + (2 * n_trials, n_avg) + x.shape[axis + 1 :]

                return x.reshape(shape).mean(axis=axis + 1)

            # Check labels before averaging the responses
            # every block must contain only one label
            labels_blk = labels.reshape(*labels.shape[:-1], 2 * n_trials, n_avg)
            assert np.all(labels_blk == labels_blk[..., :1])
            ref_stats["labels"] = labels_blk[..., 0]  # [dotMatch, dotDens, n_trials]

            # temporal average of deltaLog
            deltaLog = block_avg(deltaLog, axis=3)  # here deltaLog shape changes:
            # [ref, dotMatch, dotDens, 2*n_rds_each_disp, h_roi, w_roi] => [ref, dotMatch, dotDens, 2*n_trials, h_roi, w_roi]
            ref_stats["deltaLog"] = deltaLog
            ref_stats["posterior_spatial_avg"] = block_avg(
                ref_stats["posterior_spatial_avg"], axis=3
            )
            ref_stats["roi_mean"] = block_avg(ref_stats["roi_mean"], axis=3)

        # --------------------------------------------------
        # Spatial average for each presentation
        # --------------------------------------------------
        # spatial average across pixels for each disp_map (spatially-averaged disparity maps):
        deltaLog_spatial_avg = deltaLog.mean(
            axis=(-2, -1)
        )  # [ref, dotMatch, dotDens, 2*n_trials]
        deltaLog_spatial_avg_near = deltaLog_spatial_avg[
            ..., n_trials:
        ]  # [ref, dotMatch, dotDens, n_trials]
        deltaLog_spatial_avg_far = deltaLog_spatial_avg[
            ..., :n_trials
        ]  # [ref, dotMatch, dotDens, n_trials]

        # --------------------------------------------------
        # Computing variance components
        # --------------------------------------------------
        # 1. spatial variance (across pixels) within each disparity map,
        # then averaged over all disp-maps (include near and far)
        var_spatial_deltaLog = deltaLog.var(axis=(-2, -1)).mean(
            axis=-1
        )  # [ref, dotMatch, dotDens]

        # 2. Within-disparity variance: variance across spatially-averaged-disp_maps WITHIN each near/far disp
        if static:
            var_within_deltaLog = np.zeros_like(
                var_spatial_deltaLog
            )  # [ref, dotMatch, dotDens]

        else:  # dynamic
            # calculate variance across the spatially-averaged disparity maps
            var_near = deltaLog_spatial_avg_near.var(
                axis=-1
            )  # [ref, dotMatch, dotDens]
            var_far = deltaLog_spatial_avg_far.var(axis=-1)  # [ref, dotMatch, dotDens]
            var_within_deltaLog = 0.5 * (var_near + var_far)  # [ref, dotMatch, dotDens]

        # 3. Between-variance: variance between spatially-averaged-disp_map-near vs spatially-averaged-disp_map-far
        if static:
            var_between_deltaLog = (
                0.25 * (deltaLog_spatial_avg_near - deltaLog_spatial_avg_far) ** 2
            ).mean(
                axis=-1
            )  # [ref, dotMatch, dotDens]

        else:  # dynamic
            var_between_deltaLog = (
                0.25
                * (
                    deltaLog_spatial_avg_near.mean(axis=-1)
                    - deltaLog_spatial_avg_far.mean(axis=-1)
                )
                ** 2
            )  # [ref, dotMatch, dotDens]

        # sum all variances
        var_total_deltaLog = (
            var_spatial_deltaLog + var_within_deltaLog + var_between_deltaLog
        )  # [ref, dotMatch, dotDens]

        # get total variance directly from mu_disp (cross-checking with var_total)
        if static:
            pairs = np.stack(
                [
                    deltaLog[:, :, :, :n_trials],
                    deltaLog[:, :, :, n_trials:],
                ],
                axis=3,
            )  # [ref, dotMatch, dotDens, 2, n, h, w]
            var_total_baseline_deltaLog = pairs.var(axis=(3, -2, -1)).mean(
                axis=-1
            )  # [ref, dotMatch, dotDens]

        else:  # dynamic
            var_total_baseline_deltaLog = deltaLog.var(
                axis=(-3, -2, -1)
            )  # [ref, dotMatch, dotDens]

        # cross-check
        # np.testing.assert_allclose(var_total, var_total_baseline, rtol=1e-4, atol=1e-6)

        return (
            var_spatial_deltaLog,
            var_within_deltaLog,
            var_between_deltaLog,
            var_total_deltaLog,
            var_total_baseline_deltaLog,
        )

    @torch.inference_mode()
    def compute_ref_stats(
        self,
        rds_bank: RDSBankDataset,
        roi: Int[np.ndarray, "4"] = (
            64,  # y_start
            192,  # y_end
            128,  # x_start
            384,  # x_end
        ),
    ):
        """
        Compute some statistics (mean and variance) under both eye references

        args:
            rds_bank: RDS_bank dataloader
                RDS bank structure: [dotMatch dotDens disp_magnitude n_rds_each_disp]
                For example:
                    [0.0 0.1 10 rds_1
                                rds_2
                                .
                                .
                                .rds_(n_rds_each_disp)
                            -10 rds_1
                                rds_2
                                .
                                .
                                .rds_(n_rds_each_disp)
                    0.0 0.2 10 rds_1
                               rds_2
                               .
                               .
                               .rds_(n_rds_each_disp)
                    ]

            roi: region of interest in the center of RDSs
                [y_start, y_end, x_start, x_end]

        Returns:
            outputs{"roi_mean": [2, dotMatch, dotDens, 2*n_rds_each_disp],
                    "spatial_var": [2, dotMatch, dotDens, 2*n_rds_each_disp],
                    "posterior_var": [2, dotMatch, dotDens, 2*n_rds_each_disp],
                    "posterior_near": [2, dotMatch, dotDens, 2*n_rds_each_disp, h_roi, w_roi],
                    "posterior_far": [2, dotMatch, dotDens, 2*n_rds_each_disp, h_roi, w_roi],
                    "labels": [dotMatch, dotDens, 2*n_rds_each_disp]}

                note: Axis 0 denotes the left/right reference:
                    0 = left reference (+1)
                    1 = right reference (-1)
        """

        self.model.eval()
        device = next(self.model.parameters()).device

        dataset = rds_bank.dataset
        if not isinstance(dataset, RDSBankDataset):
            raise TypeError("Use the DataLoader returned by create_rds_bank")
        if not isinstance(rds_bank.sampler, SequentialSampler) or rds_bank.drop_last:
            raise ValueError(
                "The RDS bank must use sequential sampling and drop_last=False"
            )
        condition_shape = (
            dataset.condition_shape
        )  # [dotMatch, dotDens, 2*n_rds_each_disp]
        n_samples = len(dataset)

        # allocate buffer
        y0, y1, x0, x1 = roi
        h_roi = y1 - y0
        w_roi = x1 - x0
        ref_stats = {
            name: np.empty(
                (2, n_samples),
                dtype=np.float32,
            )
            for name in (
                "roi_mean",
                # "spatial_var",
                # "posterior_var",
            )
        }
        ref_stats["mu_disp"] = np.empty((2, n_samples, h_roi, w_roi), dtype=np.float32)
        ref_stats["deltaLog"] = np.empty((2, n_samples, h_roi, w_roi), dtype=np.float32)
        ref_stats["posterior_spatial_avg"] = np.empty(
            (2, n_samples, self.model.disp_indices.shape[1]), dtype=np.float32
        )
        # ref_stats["posterior_near"] = np.empty(
        #     (2, n_samples, h_roi, w_roi),
        #     dtype=np.float32,
        # )
        # ref_stats["posterior_far"] = np.empty(
        #     (2, n_samples, h_roi, w_roi),
        #     dtype=np.float32,
        # )
        labels = np.empty(n_samples, dtype=np.int16)

        disp_indices = self.model.disp_indices.flatten().cpu().numpy()
        bins_near = disp_indices > 0  # [disp_indices]
        bins_far = disp_indices < 0
        offset = 0
        tepoch = tqdm(rds_bank, desc="Predicting RDS")
        for img_left, img_right, target_disp in tepoch:

            img_left = img_left.to(device, non_blocking=True)
            img_right = img_right.to(device, non_blocking=True)

            B = img_left.shape[0]
            labels[offset : offset + B] = target_disp.cpu().numpy()

            # iterate over left and right eye-references
            for ref_idx, ref_value in enumerate((1, -1)):

                # Preserve physical left/right identity.
                ref = torch.full((B,), ref_value, dtype=torch.long, device=device)
                if ref_value > 0:
                    x = NestedTensor(
                        left=img_left,
                        right=img_right,
                        ref=ref,
                    )
                else:  # swap inputs for negative reference because for right-reference: near -> far, far -> near
                    x = NestedTensor(
                        left=img_right,
                        right=img_left,
                        ref=ref,
                    )

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    feat_left, feat_right = self.model.encoder(x)

                    # logits or posterior P(Z|X) [B, D, H, W]
                    posterior = self.model.decoder(feat_left, feat_right, ref)

                # select pixels within ROI, [B, D, H_roi, W_roi]
                posterior = posterior[:, :, y0:y1, x0:x1].float()

                # spatial average posterior within roi (average across pixels) for each disp, [B, D]
                posterior_spatial_avg = posterior.mean(dim=(-2, -1))

                # Expected disparity map E[Z] = SUM(z * P(Z=z|X)), [B, H_roi, W_roi]
                mu_disp = (posterior * self.model.disp_indices).sum(dim=1)

                # ROI-mean (spatial-average) disparity for each trial, [B]
                # this is for computing expected disparity
                mu_disp_spatial_avg = mu_disp.mean(dim=(-2, -1))

                # Posterior variance map within ROI, [B, H_roi, W_roi]
                # posterior_var_roi = (
                #     posterior
                #     * (self.model.disp_indices - mu_disp_roi.unsqueeze(1)).square()
                # ).sum(dim=1)

                # Spatial variance within each trial, [B]
                # spatial_var = mu_disp_roi.var(dim=(-2, -1), unbiased=False)

                # Mean posterior variance within ROI, [B]
                # posterior_per_trial = posterior_var_roi.mean(dim=(-2, -1))

                # For each pixel at (x, y) in each RDS image, find
                # posterior_near Q(posterior(Z > 0|X, dotMatch, dotDens)) and
                # posterior_far Q(posterior(Z < 0|X, dotMatch, dotDens)) then
                # sum the posterior probability over disparity-axis
                # [B, H_roi, W_roi]
                posterior_near = posterior[:, bins_near].sum(dim=1)
                posterior_far = posterior[:, bins_far].sum(dim=1)

                # spatially-averaged within roi, [B]
                # posterior_near_spatial_avg = posterior_near.mean(dim=(-2, -1))
                # posterior_far_spatial_avg = posterior_far.mean(dim=(-2, -1))

                # pixelwise log-odds: log_post_near - log_post_far, [B, h_roi , w_roi]
                # this measures how strong the network believes that particular image
                # is near
                eps = 1e-7  # limits deltaLog to about ±16
                deltaLog = (
                    posterior_near.clamp_min(eps).log_()
                    - posterior_far.clamp_min(eps).log_()
                )

                # store to buffer
                sl = slice(offset, offset + B)
                ref_stats["mu_disp"][ref_idx, sl] = mu_disp.cpu().numpy()
                ref_stats["roi_mean"][ref_idx, sl] = mu_disp_spatial_avg.cpu().numpy()
                ref_stats["posterior_spatial_avg"][
                    ref_idx, sl
                ] = posterior_spatial_avg.cpu().numpy()
                ref_stats["deltaLog"][ref_idx, sl] = deltaLog.cpu().numpy()

                # ref_stats["posterior_near"][ref_idx, sl] = posterior_near.cpu().numpy()
                # ref_stats["posterior_far"][ref_idx, sl] = posterior_far.cpu().numpy()

                # ref_stats["posterior_near"][
                #     ref_idx, sl
                # ] = posterior_near_spatial_avg.cpu().numpy()
                # ref_stats["posterior_far"][
                #     ref_idx, sl
                # ] = posterior_far_spatial_avg.cpu().numpy()

                # ref_stats["posterior_var"][
                #     ref_idx, sl
                # ] = posterior_per_trial.cpu().numpy()

            offset += B

        assert offset == n_samples

        # reshaping tensors in ref_stats
        ref_stats = {
            key: values.reshape(2, *condition_shape, *values.shape[2:])
            for key, values in ref_stats.items()
        }  # [ref, dotMatch, dotDens, 2*n_rds_each_disp]
        ref_stats["labels"] = labels.reshape(
            *condition_shape
        )  # [dotMatch, dotDens, 2*n_rds_each_disp]

        # copy ref_stats for static
        ref_stats_static = copy.deepcopy(ref_stats)

        # compute total variance based on expected disparity and deltaLog
        # static case:
        (
            var_spatial_mu_disp,
            var_spatial_deltaLog,
            var_within_mu_disp,
            var_within_deltaLog,
            var_between_mu_disp,
            var_between_deltaLog,
            var_total_mu_disp,
            var_total_deltaLog,
            var_total_baseline_mu_disp,
            var_total_baseline_deltaLog,
        ) = self._compute_variance_based_on_expected_disp_and_deltaLog(
            ref_stats_static, static=True
        )

        # # compute total variance based on deltaLog
        # (
        #     var_spatial,
        #     var_within_disp,
        #     var_between_deltaLog,
        #     var_total,
        #     var_total_baseline,
        # ) = self._compute_variance_based_on_deltaLog(ref_stats, static)

        # store it to ref_stats buffer
        ref_stats_static["var_spatial_mu_disp"] = var_spatial_mu_disp
        ref_stats_static["var_within_mu_disp"] = var_within_mu_disp
        ref_stats_static["var_between_mu_disp"] = var_between_mu_disp
        ref_stats_static["var_total_mu_disp"] = var_total_mu_disp
        ref_stats_static["var_total_baseline_mu_disp"] = var_total_baseline_mu_disp

        ref_stats_static["var_spatial_deltaLog"] = var_spatial_deltaLog
        ref_stats_static["var_within_deltaLog"] = var_within_deltaLog
        ref_stats_static["var_between_deltaLog"] = var_between_deltaLog
        ref_stats_static["var_total_deltaLog"] = var_total_deltaLog
        ref_stats_static["var_total_baseline_deltaLog"] = var_total_baseline_deltaLog

        # save data
        torch.save(ref_stats_static, f"{self.pgm_dir}/ref_stats_static.pt")

        # dynamic case
        (
            var_spatial_mu_disp,
            var_spatial_deltaLog,
            var_within_mu_disp,
            var_within_deltaLog,
            var_between_mu_disp,
            var_between_deltaLog,
            var_total_mu_disp,
            var_total_deltaLog,
            var_total_baseline_mu_disp,
            var_total_baseline_deltaLog,
        ) = self._compute_variance_based_on_expected_disp_and_deltaLog(
            ref_stats, static=False
        )

        # store it to ref_stats buffer
        ref_stats["var_spatial_mu_disp"] = var_spatial_mu_disp
        ref_stats["var_within_mu_disp"] = var_within_mu_disp
        ref_stats["var_between_mu_disp"] = var_between_mu_disp
        ref_stats["var_total_mu_disp"] = var_total_mu_disp
        ref_stats["var_total_baseline_mu_disp"] = var_total_baseline_mu_disp

        ref_stats["var_spatial_deltaLog"] = var_spatial_deltaLog
        ref_stats["var_within_deltaLog"] = var_within_deltaLog
        ref_stats["var_between_deltaLog"] = var_between_deltaLog
        ref_stats["var_total_deltaLog"] = var_total_deltaLog
        ref_stats["var_total_baseline_deltaLog"] = var_total_baseline_deltaLog

        # save data
        torch.save(ref_stats, f"{self.pgm_dir}/ref_stats.pt")

        return ref_stats, ref_stats_static

    def compute_reference_weight(self, ref_stats, static: bool = False):

        # n = self.config.n_rds_each_disp // 32
        # n_dotDens = len(self.config.dotDens_list)

        # # ensure that disparity labels are non-shuffled
        # assert np.all(ref_stats["labels"][..., :n] > 0)
        # assert np.all(ref_stats["labels"][..., n:] < 0)

        # get total variance = var_spatial_deltaLog + var_within_deltaLog + var_between
        var = ref_stats["var_spatial_deltaLog"]
        # noise variance only, [ref, dotMatch, dotDens]
        # var = (
        #     ref_stats["var_between"] + ref_stats["var_spatial_deltaLog"]
        # )  # if static else ref_stats["var_within_deltaLog"]

        # variance from dot match level [ards, hmrds, crds], # [dotMatch, dotDens]
        # var_dotMatch = np.vstack(
        #     [np.ones(n_dotDens), 0.5 * np.ones(n_dotDens), np.zeros(n_dotDens)]
        # )

        # compute weight
        eps = 1e-8

        # Variance across frames (temporal). Each has shape [RDS type, density]
        var_left = var[
            0
        ]  # the variance across frames (time) when using left-eye as the reference (ground truth)
        var_right = var[
            1
        ]  # the variance across frames (time) when using right-eye as the reference (ground truth)

        # weight for left-reference
        # [dotMatch, dotDens]
        w_left = var_right / (var_left + var_right + eps)

        # weight for right-reference
        # [dotMatch, dotDens]
        w_right = 1.0 - w_left

        # stack both w
        w_ref = np.asarray([w_left, w_right])  # [2, dotMatch, dotDens]

        # save
        if static:
            torch.save(w_ref, f"{self.pgm_dir}/reference_weight_static.pt")
        else:
            torch.save(w_ref, f"{self.pgm_dir}/reference_weight.pt")

        return w_ref

    # def compute_reference_weight(self, ref_stats, static: bool = False):
    #     n = self.config.n_rds_each_disp
    #     assert np.all(ref_stats["labels"][..., :n] > 0)
    #     assert np.all(ref_stats["labels"][..., n:] < 0)

    #     signal = ref_stats["var_between"]
    #     noise = ref_stats["var_spatial_deltaLog"] if static else ref_stats["var_within_deltaLog"]

    #     reliability = signal / (noise + 1e-8)
    #     denom = reliability.sum(axis=0)
    #     w_left = np.divide(
    #         reliability[0], denom, out=np.full_like(denom, 0.5), where=denom > 0
    #     )
    #     w_ref = np.stack([w_left, 1.0 - w_left])

    #     name = "reference_weight_static.pt" if static else "reference_weight.pt"
    #     torch.save(w_ref, f"{self.pgm_dir}/{name}")
    #     return w_ref

    def compute_expected_disp(
        self, ref_stats, w_ref: Float[np.ndarray, "ref dotMatch dotDens"]
    ):

        n = self.config.n_rds_each_disp
        # ensure that disparity labels are non-shuffled
        assert np.all(ref_stats["labels"][..., :n] > 0)
        assert np.all(ref_stats["labels"][..., n:] < 0)
        roi_mean = ref_stats["roi_mean"]  # [reference, RDS type, density, trial]

        # average across trials (across n_rds_each_disp)
        # [reference, dotMatch, dotDens]
        mean_far = roi_mean[..., :n].mean(axis=-1)
        mean_near = roi_mean[..., n:].mean(axis=-1)

        # compute expected disparity, [dotMatch, dotDens]
        # rho = np.repeat([[0.0], [0.5], [1.0]], 9, axis=1)
        # E_near = w_ref[0] * mean_near[0] + w_ref[1] * mean_far[1]
        # E_far = w_ref[0] * mean_far[0] + w_ref[1] * mean_near[1]
        E_near = w_ref[0] * mean_near[0] + w_ref[1] * mean_near[1]
        E_far = w_ref[0] * mean_far[0] + w_ref[1] * mean_far[1]
        # E_near = w_ref[0] * mean_near[0] + w_ref[1] * rho * mean_near[1]
        # E_far = w_ref[0] * rho * mean_far[0] + w_ref[1] * mean_far[1]

        # save
        suffix = ".npy"
        path = Path(self.pgm_dir) / ("expected_disp_near" + suffix)
        np.save(path, E_near)
        path = Path(self.pgm_dir) / ("expected_disp_far" + suffix)
        np.save(path, E_far)

        return E_near, E_far
