# %%
import torch
import numpy as np
from pathlib import Path

from config.config_bnn import ConfigBNN
from PGM.pgm import PGM
from PGM.pgm_plot import PGMPlot


# %%
def main():
    # set up GCNet model and RDS analysis
    config = ConfigBNN()
    config.load_state = True
    config.n_rds_each_disp = 256
    pgm = PGM(config)
    pgm_plot = PGMPlot(config)

    # create rds_bank
    # RDS bank structure: [dotMatch dotDens disp_magnitude n_rds_each_disp]
    rds_bank = pgm.create_rds_bank(pgm.background_flag, pgm.pedestal_flag)

    interactions = pgm.config.interactions
    # interactions = ["default"]
    # seeds = [1618]
    for interaction in interactions:
        for s, seed in enumerate(pgm.config.seed_to_analyse):
            # for s, seed in enumerate(seeds):

            # interaction = "default"
            # s = 0
            # seed = pgm.config.seed_to_analyse[s]
            if interaction == "default":
                epoch2load, iter2load = pgm.config.epoch_iter_to_load_default[s]
            elif interaction == "bem":
                epoch2load, iter2load = pgm.config.epoch_iter_to_load_bem[s]
            elif interaction == "cmm":
                epoch2load, iter2load = pgm.config.epoch_iter_to_load_cmm[s]
            else:  # sum_diff
                epoch2load, iter2load = pgm.config.epoch_iter_to_load_sum_diff[s]

            # update network configuration and directory addresses
            pgm.update_network_config(interaction, seed, epoch2load, iter2load)
            pgm_plot.update_network_config(interaction, seed, epoch2load, iter2load)

            # update model
            pgm._load_pretrained_model()
            pgm.model.to(pgm.device)

            # compute activation stats for each eye reference (dynamic)
            ref_stats = pgm.compute_ref_stats(rds_bank)
            # ref_stats = torch.load(
            #     f"{pgm.pgm_dir}/ref_stats.pt", weight_only=False
            # )

            # compute activation stats for each eye reference (static)
            ref_stats_static = pgm.compute_ref_stats(rds_bank, static=True)
            # ref_stats_static = torch.load(f"{pgm.pgm_dir}/ref_stats_static.pt", weights_only=False)

            # # plot predicted disparity variance
            # pgm_plot.plot_pred_disp_variance(ref_stats)

            # compute reference weights (dynamic)
            w_ref = pgm.compute_reference_weight(ref_stats)
            # w_ref = torch.load(f"{pgm.pgm_dir}/reference_weight.pt", weights_only=False)
            pgm_plot.plot_reference_weight(w_ref)

            # compute reference weights (static)
            w_ref_static = pgm.compute_reference_weight(ref_stats_static, static=True)
            # w_ref_static = torch.load(f"{pgm.pgm_dir}/reference_weight_static.pt", weights_only=False)
            pgm_plot.plot_reference_weight(w_ref_static, static=True)

        #     # compute expected disparity
        #     E_near, E_far = pgm.compute_expected_disp(ref_stats, w_ref)
        #     pgm_plot.plot_expected_disp(E_near, E_far)

        #     # simulate 2-AFC
        #     p_2afc, p_2afc_std = pgm.simulate_2afc(ref_stats, w_ref)
        #     pgm_plot.plotLine_2afc_performance(p_2afc, p_2afc_std)

        # # plot average expected_disp across seeds
        # pgm_plot.plot_expected_disp_seeds()

        # plot average reference weight across seeds
        # pgm_plot.plot_reference_weights_seeds()


if __name__ == "__main__":
    main()
