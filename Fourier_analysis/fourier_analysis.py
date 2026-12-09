# %%
import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import torch
from torch import Tensor

import numpy as np
import torch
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

    def make_dirs(self):

        # fourier analysis directory
        self.fa_dir = os.path.join(
            self.engine.experiment_dir,
            f"fourier_analysis_iter_{self.config.iter_to_load}",
        )
        if not os.path.exists(self.fa_dir):
            os.makedirs(self.fa_dir, exist_ok=True)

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

    def plotLine_fourier_power_ratio_interaction(self, save_flag: bool = True):
        """
        plot (line) the integration spectrum ratio for a single type of binocular
        interaction
        """

        # load data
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
            [0.2],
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


# %%
