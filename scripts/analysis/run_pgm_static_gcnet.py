# %% test static
from config.config_gcnet_lr import ConfigGCNet
from PGM.pgm import PGM
from PGM.pgm_plot import PGMPlot

from pathlib import Path
import torch
import numpy as np


def main():
    # set up GCNet model and RDS analysis
    config = ConfigGCNet()
    config.load_state = True
    config.n_rds_each_disp = 2
    pgm = PGM(config)
    pgm_plot = PGMPlot(config)

    # create rds_bank
    # RDS bank structure: [dotMatch dotDens disp_magnitude n_rds_each_disp]
    rds_bank_static = pgm.create_rds_bank(pgm.background_flag, pgm.pedestal_flag)
    # rds_bank_static = pgm.create_rds_bank(
    #     pgm.background_flag, pgm.pedestal_flag, n_jobs=1, loader_workers=0
    # )

    interactions = pgm.config.interactions
    # interactions = ["default"]
    # seeds = [1618]
    for interaction in interactions:
        for s, seed in enumerate(pgm.config.seed_to_analyse):
            # for s, seed in enumerate(seeds):
            # seed = 11364
            # iter2load = 17500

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

            # compute activation stats for each eye reference
            ref_stats_static = pgm.compute_ref_stats(rds_bank_static, static=True)
            # ref_stats_static = torch.load(f"{pgm.pgm_dir}/ref_stats_static.pt", weights_only=False)

            # plot predicted disparity variance
            # pgm_plot.plot_pred_disp_variance(ref_stats_static, save_flag=False)

            # compute reference weights
            w_ref_static = pgm.compute_reference_weight(ref_stats_static, static=True)
            # w_ref_static = torch.load(f"{pgm.pgm_dir}/reference_weight_static.pt", weights_only=False)
            pgm_plot.plot_reference_weight(w_ref_static, static=True)

        # plot average reference weight across seeds
        # pgm_plot.plot_reference_weights_seeds(static=True)


if __name__ == "__main__":
    main()
