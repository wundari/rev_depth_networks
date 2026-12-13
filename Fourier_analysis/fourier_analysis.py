# %%
import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import torch
from torch import Tensor, nn

import re
import numpy as np
from scipy.stats import sem
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

from tqdm import tqdm
from typing import Tuple
from jaxtyping import Float

from Binocular_integration.bino_integration import BinocularIntegration
from config.config_bnn import ConfigBNN
from config.config_gcnet_lr import ConfigGCNet
from config.config_bi import ConfigBI
from engine.engine_bnn import EngineBNN
from engine.engine_gcnet_lr import EngineGCNet

from utilities.misc import NestedTensor

# %%


class FourierAnalysis(BinocularIntegration):

    def __init__(self, engine: EngineBNN | EngineGCNet, config_bi: ConfigBI):

        super().__init__(engine, config_bi)

        # set up output directories
        self.make_dirs()

        # params for lesion analysis
        self.threshold_max = config_bi.threshold_max
        self.thresholds = config_bi.thresholds

        # find ablated layers that are matched with layer_ablated_indices
        self.lesion_layer_indices = config_bi.lesion_layer_indices
        self.lesion_layer_index_of: dict[str, int] = {}  # conv name -> numbered layer
        self.lesion_layers = self.find_lesion_layers(self.lesion_layer_indices)

    def make_dirs(self):

        # fourier analysis directory
        self.fa_dir = os.path.join(
            self.engine.experiment_dir,
            f"fourier_analysis_iter_{self.config.iter_to_load}",
        )
        if not os.path.exists(self.fa_dir):
            os.makedirs(self.fa_dir, exist_ok=True)

        # directory for lesion test images
        self.lesion_dir = os.path.join(self.fa_dir, "lesion_analysis_images")
        if not os.path.exists(self.lesion_dir):
            os.makedirs(self.lesion_dir, exist_ok=True)

    def find_lesion_layers(self, lesion_layer_indices: list) -> dict[str, nn.Module]:

        if not lesion_layer_indices:
            raise ValueError(
                "lesion_layer_indices should not be empty.\n"
                + "Please select at least one numbered layer [GC-Net: 19-22]"
            )

        lesion_layers = {}
        found_layers = set()
        for layer_name, module in self.model.named_modules():

            # find layer indices
            ids = [
                int(m.group(1))
                for part in layer_name.split(".")
                if (m := re.fullmatch(r"layer(\d+)[a-z]*", part))
            ]

            matched_layers = [n for n in ids if n in lesion_layer_indices]
            if matched_layers and isinstance(module, self.conv_types):
                lesion_layers[layer_name] = module
                self.lesion_layer_index_of[layer_name] = matched_layers[0]
                found_layers.update(matched_layers)

        missing_layers = set(lesion_layer_indices) - found_layers
        if missing_layers:
            raise ValueError(
                f"No convolution layer for lesion_layer_indices {sorted(missing_layers)}.\n"
                "GC^Net: [19-22]"
            )

        return lesion_layers

    def interocular_xcorr_rf(
        self,
        rf_left: Float[Tensor, "C H W"],
        rf_right: Float[Tensor, "C H W"],
        max_shift: int,
    ) -> Tuple[Tensor, Tensor]:
        """
        Computes the normalized 1D circular cross-correlation between left and right images
            along horizontal scanlines: c(s) = mean_x L(x) R(x+s) / (std_L * std_R).
            Reveals the dominant spatial disparity embedded directly in the synthesized stimulus.

        Args:
            rf_left: [C, H, W]
            rf_right: [C, H, W]

        Output:
            shifts:  [2 * S + 1] - Integer disparity offsets from -S to +S
            corr:    [2 * S + 1] - Normalized cross-correlation values
        """

        L = rf_left - rf_left.mean((-2, -1), keepdims=True)
        R = rf_right - rf_right.mean((-2, -1), keepdims=True)
        w = L.shape[-1]
        S = min(int(max_shift), w // 2 - 1)
        cc = torch.fft.irfft(
            torch.fft.rfft(L, dim=-1).conj() * torch.fft.rfft(R, dim=-1), n=w, dim=-1
        ).mean((0, 1))
        cc = cc / (w * L.std() * R.std() + 1e-8)

        return torch.arange(-S, S + 1), torch.cat([cc[w - S :], cc[: S + 1]])

    def compute_fourier_rf(self, rf: Float[Tensor, "C H W"]):

        # average rf across rgb_channel
        rf = rf.mean(0).numpy()

        rf = rf - rf.mean()  # 1) remove the mean (the DC term would dominate)
        h, w = rf.shape
        rf = rf * np.outer(
            np.hanning(h), np.hanning(w)
        )  # 2) taper the edges (avoids spectral leakage)

        spectrum = np.fft.fftshift(
            np.fft.fft2(rf)
        )  # 3) complex 2D FFT, zero frequency moved to the centre
        power = np.abs(spectrum) ** 2  # 4) power = |amplitude|^2
        fy = np.fft.fftshift(np.fft.fftfreq(h))  # 5) frequency axes in cycles per pixel
        fx = np.fft.fftshift(np.fft.fftfreq(w))

        # get the peak spectrum
        iy, ix = np.unravel_index(
            power.argmax(), power.shape
        )  # peak (comes in +/- pairs for real images)
        print(
            f"peak: {np.hypot(fx[ix], fy[iy]):.3f} cycles/px, "
            f"orientation of the frequency vector {np.degrees(np.arctan2(fy[iy], fx[ix])):.0f} deg"
        )

        # plot the rf and its spectrum
        # fig, ax = plt.subplots(1, 2, figsize=(8, 3.5))
        # ax[0].imshow(rf, cmap="gray")
        # ax[0].set_title("windowed patch")
        # ax[1].imshow(np.log10(power + 1e-12), extent=[fx[0], fx[-1], fy[-1], fy[0]])
        # ax[1].set(xlabel="fx (cycles/px)", ylabel="fy (cycles/px)", title="log10 power")
        # fig.tight_layout()
        # plt.show()

        return rf, power

    # def fourier_transform_rf(self):

    #     # load data
    #     result = torch.load(f"{am.am_dir}/decoder_layer19_pre_relu.pt")
    #     units = result["units"]  # one unit = one channel of the layer
    #     unit = units[0]  # unit for layer 0
    #     rf_left = unit["img"][0]  # [C, H, W]
    #     rf_right = unit["img"][1]  # [C, H, W]

    #     rf_left, power_left = compute_fourier_rf(rf_left)
    #     rf_right, power_right = compute_fourier_rf(rf_right)

    #     # xcorr left and right
    #     a, disp_tuning_curve = interocular_xcorr_rf(rf_left, rf_right, max_shift=32)
    #     plt.plot(a, disp_tuning_curve)

    # Fourier transform disp_tuning_curve

    def _spectrum2d(self, x: Float[Tensor, "B C H W"]) -> Float[Tensor, "B C H W"]:
        """
        Compute the centered complex-valued 2D Fourier spectrum.
        """

        return torch.fft.fftshift(
            torch.fft.fft2(x.float(), dim=(-2, -1), norm="ortho"), dim=(-2, -1)
        )

    @staticmethod
    def _energy(x: Float[Tensor, "... H W"]) -> Float[Tensor, "..."]:
        """
        Sum of squares over (H, W).
        equivalent with _spectrum2d based on the Parseval's theorem.
        """

        return torch.linalg.vector_norm(x, dim=(-2, -1), dtype=torch.float32).square_()

    def _fourier_power_ratio(
        self, inputs: NestedTensor, gray: Float[Tensor, "B C H W"], thresh: float = 0.2
    ):
        """
        compute the fourier power of integration = (bino_resp - bino_sum) / (bino_resp + bino_sum)

        activation_left = activation(L, gray)
        activation_right = activation(gray, R)
        activation_bino = activation(L, R)

        mono_left = activation_left - baseline
        mono_right = activation_right - baseline
        bino_resp = activation_bino - baseline

        """

        # compute baseline and binocular summation resp (mono_left + mono_right)
        baseline, bino_sum_resp = self._baseline_and_bino_sum_resp(inputs, gray)

        # allocate buffer for integration_spectrum_ratio
        fourier_power_ratio: dict[str, Tensor] = {}

        # define a "sink" function used in the hooking process for computing fourier ratio
        def sink_integration_spectrum_ratio(layer_name: str, output: Tensor):

            # retrieve binocular summation response
            bino_sum_layer = bino_sum_resp.pop(layer_name)

            # compute binocular response
            bino_resp_layer = output.float() - baseline.pop(layer_name)

            # compute interaction power: (bino_resp - bino_sum)/(bino_resp + bino_sum)
            # I = self._energy(bino_resp_layer - bino_sum_layer)
            # den = self._energy(bino_resp_layer.add_(bino_sum_layer).add_(self.TOL))
            # ratio = I.div_(den)
            # fourier_power_ratio[layer_name] = I.div_(den)

            # optimization:
            # interaction power ratio = D/(D + 2 * bino_sum), where D = B - S
            # compute in-place D = B - S
            bino_resp_layer.sub_(
                bino_sum_layer
            )  # in-place operation: bino_resp_layer = bino_resp_layer - bino_sum_layer

            # compute fourier power (bino_resp_layer - bino_sum_layer)
            num = self._energy(bino_resp_layer)

            # in-place operation: bino_resp_layer = bino_resp_layer + 2*bino_sum_layer
            bino_resp_layer.add_(bino_sum_layer, alpha=2.0)
            den = self._energy(bino_resp_layer)

            fourier_power_ratio[layer_name] = num.div_(den)

        self._run(inputs, sink_integration_spectrum_ratio)

        return fourier_power_ratio

    @torch.inference_mode()
    def compute_fourier_power_ratio(self, dataloader):

        fourier_power_ratio: dict[str, list[Tensor]] = {}
        with self._hooks_registered():

            for inputs in tqdm(dataloader):

                # move inputs to gpu
                inputs = self.engine._to_device(inputs)

                # make gray images
                gray = self._get_gray(inputs.left)

                # compute integration power ratio
                ratio = self._fourier_power_ratio(inputs, gray)

                # move this batch to CPU and store it
                for layer_name, act in ratio.items():
                    fourier_power_ratio.setdefault(layer_name, []).append(act.cpu())

                del ratio  # free GPU memory before the next batch

        # concatenate batches along the sample dimension
        def concat(store: dict[str, list[Tensor]]) -> dict[str, Tensor]:
            return {
                layer_name: torch.cat(acts, dim=0) for layer_name, acts in store.items()
            }

        fourier_power_ratio = concat(fourier_power_ratio)

        # save data:
        torch.save(fourier_power_ratio, f"{self.fa_dir}/fourier_power_ratio.pt")

    def get_lesion_masks(self, threshold: float = 0.1) -> dict[str, Tensor]:
        """
        Create a mask to turn off channels in DNN layers that mainly
        carry monocular information.
        This is indicated by the fourier power ratio < threshold
        """

        # load fourier power ratio data
        filename = f"{self.fa_dir}/fourier_power_ratio.pt"
        data = torch.load(filename, map_location="cpu")  # {layer_name: [B, C, D]}

        # compute mean across batch for each feat_channels, and disp_channels
        lesion_masks: dict[str, Tensor] = {}
        for layer_name, act in data.items():

            integration_mean = act.mean(dim=0)  # [n_feat_channels, n_disp_channels]
            lesion_masks[layer_name] = integration_mean > threshold

        return lesion_masks

    def get_lesion_random_masks(
        self, lesion_masks: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        """
        create masks that randomly turn off channels in DNN layers, but with the same
        number of channels contained in ablation_masks obtained from fourier power ratio
        """

        lesion_random_masks: dict[str, Tensor] = {}
        for layer_name, mask in lesion_masks.items():

            # get the shape of the mask
            m, n = mask.shape

            # get the number of True elements
            n_true = mask.sum().item()

            random_indices = torch.randperm(m * n, device=mask.device)[:n_true]
            mask_random = torch.zeros(m * n, dtype=torch.bool, device=mask.device)
            mask_random[random_indices] = True
            lesion_random_masks[layer_name] = mask_random.view(m, n)

        return lesion_random_masks

    def _lesion_channels(
        self,
        lesion_masks: dict[str, Tensor],
    ) -> list[torch.utils.hooks.RemovableHandle]:

        handles = []

        for layer_name, module in self.lesion_layers.items():

            mask = lesion_masks[layer_name].to(self.config.device)
            print(
                f"{layer_name}: turning off {int((~mask).sum())} / {mask.numel()} channels"
            )

            # define a hook for turning off channels
            def hook(module, args, output, mask=mask):

                n_trailing = output.ndim - 1 - mask.ndim
                shape = (
                    1,
                    *mask.shape,
                    *(1,) * n_trailing,
                )  # for broadcasting the mask from [feat_channel, disp_channel] ->
                # [1, feat_channel, disp_channel, 1, 1]
                # return output.mul_(mask.to(output.dtype).view(shape))
                return output.masked_fill_(~mask.view(shape), 0.0)

            handles.append(module.register_forward_hook(hook))

        return handles

    def lesion_test(self, dataloader, threshold: float = 0.1):

        # get ablation masks
        lesion_masks = self.get_lesion_masks(threshold)
        lesion_random_masks = self.get_lesion_random_masks(lesion_masks)

        # ablate channels according to the fourier power ratio
        handles = self._lesion_channels(lesion_masks)
        filename = f"lesion_fourier_threshold_{threshold:.2f}"
        try:
            lesion_performance = self.engine.inference_test(
                dataloader, self.lesion_dir, filename
            )

        finally:
            for handle in handles:
                handle.remove()

        # ablate channels randomly
        print(f"=== Lesion analysis: threshold = {threshold} ===")
        handles_random = self._lesion_channels(lesion_random_masks)
        filename = f"lesion_random_threshold_{threshold:.2f}"
        try:
            lesion_random_performance = self.engine.inference_test(
                dataloader, self.lesion_dir, filename
            )
        finally:
            for handle in handles_random:
                handle.remove()

        print(
            f"Lesion 3-pix accuracy with threshold {threshold}: {lesion_performance:.4f}"
        )
        print(
            f"Lesion-random 3-pix accuracy with threshold {threshold}: {lesion_random_performance:.4f}"
        )
        print(f"=====================================")

        return lesion_performance, lesion_random_performance

    def lesion_test_as_function_of_thresholds(self, dataloader):

        # compute the network performance without ablation as the baseline
        filename = "baseline"
        baseline_performance = self.engine.inference_test(
            dataloader, self.lesion_dir, filename
        )

        thresholds = self.thresholds
        lesion_performances = torch.empty(len(thresholds), dtype=torch.float32)
        lesion_random_performances = torch.empty_like(lesion_performances)
        for i, threshold in enumerate(thresholds):
            lesion_performances[i], lesion_random_performances[i] = self.lesion_test(
                dataloader, threshold
            )

        print(f"Baseline 3-pix accuracy: {baseline_performance:.4f}")
        print(f"Mean lesion 3-pix accuracy: {lesion_performances.mean():.4f}")
        print(
            f"Mean lesion-random 3-pix accuracy: {lesion_random_performances.mean():.4f}"
        )

        # save data
        lesion_performance_data = {
            "model_name": self.model_name,
            "binocular_interaction": self.interaction,
            "seed": self.config.seed,
            "thresholds": thresholds,
            "baseline": baseline_performance,
            "lesion_fourier": lesion_performances,
            "lesion_random": lesion_random_performances,
        }
        torch.save(lesion_performance_data, f"{self.fa_dir}/lesion_performance_data.pt")

        # return baseline_performance, lesion_performances, lesion_random_performances

    def plotLine_lesion_analysis_interaction(self):
        """
        Plot line the network performance as a function of threshold obtained from
        the lesion analysis.
        The threshold here is the fourier power ratio that
        accounts for the turning off the feature or disparity channels that
        mainly carry monocular information.
        """

        # load data
        filename = f"{self.fa_dir}/lesion_performance_data.pt"
        data = torch.load(filename, map_location="cpu", weights_only=False)

        thresholds = data["thresholds"]  # [len(thresholds)]
        baseline = data["baseline"]  # float
        lesion_fourier = data["lesion_fourier"]  # [len(thresholds)]
        lesion_random = data["lesion_random"]  # [len(thresholds)]
        plt.hlines(
            baseline, xmin=0.0, xmax=thresholds[-1], colors="red", linestyles="--"
        )
        plt.plot(thresholds, lesion_fourier)
        plt.plot(thresholds, lesion_random)

        plt.title(
            f"Lesion analysis: {self.model_name}-{self.interaction} (seed: {self.config.seed})"
        )
        plt.legend(["Baseline", "Fourier", "Random"], loc="upper right")

        plt.savefig(f"{self.fa_dir}/plotLine_lesion_analysis.pdf")

    def plotLine_lesion_analysis_all_interactions(self, save_flag: bool = True):

        # load data
        baseline_mean_all: dict[str, np.ndarray] = {}
        baseline_sem_all: dict[str, np.ndarray] = {}
        lesion_fourier_mean_all: dict[str, np.ndarray] = {}
        lesion_fourier_sem_all: dict[str, np.ndarray] = {}
        lesion_random_mean_all: dict[str, np.ndarray] = {}
        lesion_random_sem_all: dict[str, np.ndarray] = {}

        for interaction in self.config.interactions:
            baseline_seeds = np.empty(
                len(self.config.seed_to_analyse), dtype=np.float32
            )
            fourier_seeds = np.empty(
                (len(self.config.seed_to_analyse), len(self.thresholds)),
                dtype=np.float32,
            )
            random_seeds = np.empty_like(fourier_seeds)
            for s, seed in enumerate(self.config.seed_to_analyse):

                # interaction = "bem"
                # s = 0
                # seed = bi.config.seed_to_analyse[s]
                if interaction == "default":
                    epoch2load, iter2load = self.config.epoch_iter_to_load_default[s]
                elif interaction == "bem":
                    epoch2load, iter2load = self.config.epoch_iter_to_load_bem[s]
                elif interaction == "cmm":
                    epoch2load, iter2load = self.config.epoch_iter_to_load_cmm[s]
                else:  # sum_diff
                    epoch2load, iter2load = self.config.epoch_iter_to_load_sum_diff[s]

                # update network configuration and directory addresses
                self.update_network_config(interaction, seed, epoch2load, iter2load)

                filename = f"{self.fa_dir}/lesion_performance_data.pt"
                data = torch.load(filename, map_location="cpu", weights_only=False)

                # move to buffer
                baseline_seeds[s] = data["baseline"]  # float
                fourier_seeds[s] = data["lesion_fourier"]  # [len(thresholds)]
                random_seeds[s] = data["lesion_random"]  # [len(thresholds)]

            # for each binocular interaction, average over seeds
            baseline_mean_all[interaction] = baseline_seeds.mean(axis=0)  # float
            baseline_sem_all[interaction] = sem(baseline_seeds, axis=0)  # float
            lesion_fourier_mean_all[interaction] = fourier_seeds.mean(
                axis=0
            )  # [len(thresholds)]
            lesion_fourier_sem_all[interaction] = sem(
                fourier_seeds, axis=0
            )  # [len(thresholds)]
            lesion_random_mean_all[interaction] = random_seeds.mean(
                axis=0
            )  # [len(thresholds)]
            lesion_random_sem_all[interaction] = sem(
                random_seeds, axis=0
            )  # [len(thresholds)]

        # plot line
        sns.set_theme()
        sns.set_theme(context="paper", style="white", font_scale=2, palette="deep")

        figsize = (12, 6)
        n_row = 1
        n_col = 1

        fig, axes = plt.subplots(
            nrows=n_row, ncols=n_col, figsize=figsize, sharex=True, sharey=True
        )

        fig.text(
            0.5,
            1.0,
            f"{self.model_name} - all interactions: "
            f"Lesion analysis as a function of thresholds",
            ha="center",
        )
        fig.text(-0.04, 0.5, f"Prediction acc.", va="center", rotation=90)
        fig.text(0.5, -0.04, "Thresholds", ha="center")
        fig.tight_layout()

        plt.subplots_adjust(wspace=0.2, hspace=0.3)

        colors = ["#333333", "#6a5acd", "#B22222", "#00CED1"]
        labels = ["Concat-fourier", "BEM-fourier", "CMM-fourier", "Sum Diff-fourier"]
        labels_random = ["Concat-random", "BEM-random", "CMM-random", "Sum Diff-random"]

        x = self.thresholds
        x_low = x[0]
        x_up = x[-1] + 0.005
        x_step = 0.01
        y_low = 0.0
        y_up = 0.91
        y_step = 0.1

        for i, interaction in enumerate(self.config.interactions):

            # # plot baseline
            # mean = baseline_mean_all[interaction]
            # plt.hlines(mean, xmin=0.0, xmax=x_up, colors=colors[i])

            # plot lesion_fourier
            mean = lesion_fourier_mean_all[interaction]
            err = lesion_fourier_sem_all[interaction]
            axes.plot(
                x,
                mean,
                "-o",
                linewidth=2,
                markersize=12,
                color=colors[i],
                label=labels[i],
                # linestyle=linestyle,
            )
            # axes.plot(x, integration_mean, "o", markersize=12, color=colors[0])
            axes.fill_between(
                x,
                mean - err,
                mean + err,
                color=colors[i],
                alpha=0.2,
            )

            # plot lesion_random
            mean = lesion_random_mean_all[interaction]
            err = lesion_random_sem_all[interaction]
            axes.plot(
                x,
                mean,
                "--o",
                linewidth=2,
                markersize=12,
                color=colors[i],
                label=labels_random[i],
                # linestyle=linestyle,
            )
            # axes.plot(x, integration_mean, "o", markersize=12, color=colors[0])
            axes.fill_between(
                x,
                mean - err,
                mean + err,
                color=colors[i],
                alpha=0.2,
            )

        # plot reference line
        axes.hlines(
            [0.5],
            xmin=x_low - 0.0025,
            xmax=x_up,
            colors="red",
            linestyles="--",
            linewidth=3,
        )

        axes.set_xticks(np.round(np.arange(x_low, x_up, x_step), 2))
        axes.set_xticklabels(np.round(np.arange(x_low, x_up, x_step), 2))
        axes.set_yticks(np.round(np.arange(y_low, y_up, y_step), 2))
        axes.set_yticklabels(np.round(np.arange(y_low, y_up, y_step), 2))

        axes.set_xlim(x_low - 0.0025, x_up + 0.0025)
        axes.set_ylim(y_low - 0.01, y_up)

        # legend
        plt.legend(loc="upper left", fontsize=12, frameon=True, ncol=4)

        # Hide the right and top spines
        axes.spines["right"].set_visible(False)
        axes.spines["top"].set_visible(False)

        # Only show ticks on the left and bottom spines
        axes.yaxis.set_ticks_position("left")
        axes.xaxis.set_ticks_position("bottom")

        # save figure
        if save_flag == 1:
            save_dir = f"{self.fa_dir}/../../../bino_interaction_group/plots"
            if not os.path.exists(save_dir):
                os.makedirs(save_dir, exist_ok=True)

            fig.savefig(
                f"{save_dir}/lesion_analysis_all_interactions.pdf",
                dpi=600,
                bbox_inches="tight",
            )

    def plotLine_fourier_power_ratio_interaction(self, save_flag: bool = True):
        """
        plot (line) the integration spectrum ratio for a single type of binocular
        interaction and a given seed number
        """

        # load fourier power ratio data
        filename = f"{self.fa_dir}/fourier_power_ratio.pt"
        data = torch.load(filename, map_location="cpu")  # {layer_name: [B, C, D]}

        # compute mean and std across batch, feat_channels, and disp_channels
        integration_mean = np.empty(len(self.target_layers), dtype=np.float32)
        integration_std = np.empty_like(integration_mean)
        for i, (layer_name, act) in enumerate(data.items()):
            integration_mean[i] = act.mean()
            integration_std[i] = act.mean(dim=0).std()

        # plot line
        sns.set_theme()
        sns.set_theme(context="paper", style="white", font_scale=2, palette="deep")

        figsize = (12, 6)
        n_row = 1
        n_col = 1

        fig, axes = plt.subplots(
            nrows=n_row, ncols=n_col, figsize=figsize, sharex=True, sharey=True
        )

        fig.text(
            0.5,
            1.0,
            f"{self.model_name} - {self.interaction}: "
            f"fourier power ratio across layers",
            ha="center",
        )
        fig.text(-0.04, 0.5, f"fourier power ratio", va="center", rotation=90)
        fig.text(0.5, -0.04, "Layer", ha="center")
        fig.tight_layout()

        plt.subplots_adjust(wspace=0.2, hspace=0.3)

        # colors = ["#0072B2", "#D62728", "#009E73", "#9467BD"]

        if self.model_name == "BNN":
            x = list(range(3, 5))
            x_low = 3
            x_up = 5
            x_step = 1
        else:  # GC-Net variants
            x = list(range(19, 38))
            x_low = 19
            x_up = 38
            x_step = 2
        y_low = 0.0
        y_up = 0.61
        y_step = 0.1

        axes.plot(
            x,
            integration_mean,
            "-o",
            linewidth=2,
            markersize=12,
            color="black",
        )

        axes.fill_between(
            x,
            integration_mean - integration_std,
            integration_mean + integration_std,
            color="gray",
            alpha=0.2,
        )

        # plot reference (threshold) line
        axes.hlines(
            [0.1],
            xmin=x_low - 1,
            xmax=x_up,
            colors="red",
            linestyles="--",
            linewidth=3,
        )

        axes.set_xticks(np.round(np.arange(x_low, x_up, x_step), 2))
        axes.set_xticklabels(np.round(np.arange(x_low, x_up, x_step), 2))
        axes.set_yticks(np.round(np.arange(y_low, y_up, y_step), 2))
        axes.set_yticklabels(np.round(np.arange(y_low, y_up, y_step), 2))

        axes.set_xlim(x_low - 1, x_up)
        axes.set_ylim(y_low - 0.05, y_up)

        # Hide the right and top spines
        axes.spines["right"].set_visible(False)
        axes.spines["top"].set_visible(False)

        # Only show ticks on the left and bottom spines
        axes.yaxis.set_ticks_position("left")
        axes.xaxis.set_ticks_position("bottom")

        # save figure
        if save_flag == 1:
            fig.savefig(
                f"{self.fa_dir}/fourier_power_ratio_{self.engine.binocular_interaction}.pdf",
                dpi=600,
                bbox_inches="tight",
            )

    def plotLine_fourier_power_ratio_all_interactions(
        self, metric: str = "ratio", save_flag: bool = True
    ):

        if metric not in ("ratio", "count"):
            raise ValueError("metric must be 'ratio' or 'count'")

        # load data
        fourier_ratio_mean_all: dict[str, np.ndarray] = {}
        fourier_ratio_sem_all: dict[str, np.ndarray] = {}
        for interaction in self.config.interactions:
            mean_seeds = np.empty(
                (len(self.config.seed_to_analyse), len(self.target_layers)),
                dtype=np.float32,
            )
            for s, seed in enumerate(self.config.seed_to_analyse):

                # interaction = "bem"
                # s = 0
                # seed = bi.config.seed_to_analyse[s]
                if interaction == "default":
                    epoch2load, iter2load = self.config.epoch_iter_to_load_default[s]
                elif interaction == "bem":
                    epoch2load, iter2load = self.config.epoch_iter_to_load_bem[s]
                elif interaction == "cmm":
                    epoch2load, iter2load = self.config.epoch_iter_to_load_cmm[s]
                else:  # sum_diff
                    epoch2load, iter2load = self.config.epoch_iter_to_load_sum_diff[s]

                # update network configuration and directory addresses
                self.update_network_config(interaction, seed, epoch2load, iter2load)

                filename = f"{self.fa_dir}/fourier_power_ratio.pt"
                data = torch.load(filename, map_location="cpu")

                # compute mean and std across batch, feat_channels, and disp_channels
                integration_mean = np.empty(len(self.target_layers), dtype=np.float32)
                for i, (layer_name, act) in enumerate(data.items()):
                    integration_mean[i] = act.mean()  # [n_layers]

                # move to buffer
                mean_seeds[s] = integration_mean

            # for each binocular interaction, average over seeds
            fourier_ratio_mean_all[interaction] = mean_seeds.mean(axis=0)
            fourier_ratio_sem_all[interaction] = sem(mean_seeds, axis=0)

        # plot line
        sns.set_theme()
        sns.set_theme(context="paper", style="white", font_scale=2, palette="deep")

        figsize = (12, 6)
        n_row = 1
        n_col = 1

        fig, axes = plt.subplots(
            nrows=n_row, ncols=n_col, figsize=figsize, sharex=True, sharey=True
        )

        fig.text(
            0.5,
            1.0,
            f"{self.model_name} - all interactions: "
            f"Fourier power ratio across layers",
            ha="center",
        )
        fig.text(-0.04, 0.5, f"Integration", va="center", rotation=90)
        fig.text(0.5, -0.04, "Layer", ha="center")
        fig.tight_layout()

        plt.subplots_adjust(wspace=0.2, hspace=0.3)

        colors = ["#333333", "#6a5acd", "#B22222", "#00CED1"]
        labels = ["Concat", "BEM", "CMM", "Sum Diff"]

        if self.model_name == "BNN":
            x = list(range(3, 5))
            x_low = 3
            x_up = 5
            x_step = 1
        else:  # GC-Net variants
            x = list(range(19, 38))
            x_low = 19
            x_up = 38
            x_step = 2
        y_low = 0.0
        y_up = 0.81
        y_step = 0.1

        for i, interaction in enumerate(self.config.interactions):
            mean = fourier_ratio_mean_all[interaction]
            err = fourier_ratio_sem_all[interaction]
            axes.plot(
                x,
                mean,
                "-o",
                linewidth=2,
                markersize=12,
                color=colors[i],
                label=labels[i],
                # linestyle=linestyle,
            )
            # axes.plot(x, integration_mean, "o", markersize=12, color=colors[0])
            axes.fill_between(
                x,
                mean - err,
                mean + err,
                color=colors[i],
                alpha=0.2,
            )

        # plot reference line
        axes.hlines(
            [0.1],
            xmin=x_low - 1,
            xmax=x_up,
            colors="red",
            linestyles="--",
            linewidth=3,
        )

        axes.set_xticks(np.round(np.arange(x_low, x_up, x_step), 2))
        axes.set_xticklabels(np.round(np.arange(x_low, x_up, x_step), 2))
        axes.set_yticks(np.round(np.arange(y_low, y_up, y_step), 2))
        axes.set_yticklabels(np.round(np.arange(y_low, y_up, y_step), 2))

        axes.set_xlim(x_low - 1, x_up)
        axes.set_ylim(y_low - 0.05, y_up)

        # legend
        plt.legend(
            loc="upper left",
            fontsize=16,
            frameon=True,
        )

        # Hide the right and top spines
        axes.spines["right"].set_visible(False)
        axes.spines["top"].set_visible(False)

        # Only show ticks on the left and bottom spines
        axes.yaxis.set_ticks_position("left")
        axes.xaxis.set_ticks_position("bottom")

        # save figure
        if save_flag == 1:
            save_dir = f"{self.fa_dir}/../../../bino_interaction_group/plots"
            if not os.path.exists(save_dir):
                os.makedirs(save_dir, exist_ok=True)

            fig.savefig(
                f"{save_dir}/fourier_power_ratio_all_interactions.pdf",
                dpi=600,
                bbox_inches="tight",
            )


# %%
