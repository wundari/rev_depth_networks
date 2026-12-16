# %%
from config.config_bnn import ConfigBNN
from PGM.pgm import PGM

from pathlib import Path
import numpy as np


# %%
def main():
    # set up GCNet model and RDS analysis
    config = ConfigBNN()
    config.load_state = True
    config.n_rds_each_disp = 256
    pgm = PGM(config)

    # create rds_bank
    # RDS bank structure: [dotMatch dotDens disp_magnitude n_rds_each_disp]
    rds_bank = pgm.create_rds_bank(pgm.background_flag, pgm.pedestal_flag)

    # pred_disp, pred_disp_labels = analysis.compute_disp_map_rds(rds_bank)
    # pred_disp: [dotMatch, dotDens, 2*n_rds_each_disp, h, w]
    # pred_disp_labels = [dotMatch, dotDens, 2*n_rds_each_disp]

    # interactions = pgm.config.interactions
    interactions = ["sum_diff"]
    for interaction in interactions:

        for s, seed in enumerate(pgm.config.seed_to_analyse):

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

            # update model
            pgm._load_pretrained_model()
            pgm.model.to(pgm.device)

            # compute activation stats for each eye reference
            ref_stats = pgm.compute_ref_stats(rds_bank)
            # path = Path(pgm.save_dir, f"experiment_{seed}", f"pgm_iter_{iter2load}")
            # ref_stats = np.load(f"{path}/ref_stats.npy", allow_pickle=True).item()

            # plot predicted disparity variance
            pgm.plot_pred_disp_variance(ref_stats)

            # compute reference weights
            w_ref = pgm.compute_reference_weight(ref_stats)
            pgm.plot_reference_weight(w_ref)
            # w_ref = np.load(f"{path}/reference_weight.npy")

            # compute expected disparity
            E_near, E_far = pgm.compute_expected_disp(ref_stats, w_ref)
            pgm.plot_expected_disp(E_near, E_far)

            # simulate 2-AFC
            p_2afc, p_2afc_std = pgm.simulate_2afc(ref_stats, w_ref)
            pgm.plotLine_2afc_performance(p_2afc, p_2afc_std)

        # plot average expected_disp across seeds
        pgm.plot_expected_disp_seeds()

        # # plot average reference weight across seeds
        pgm.plot_reference_weights_seeds()

        # plot average p_2afc across seeds
        pgm.plotLine_2afc_performance_seeds()


if __name__ == "__main__":
    main()
# %%
from scipy.special import expit
from scipy.special import expit
from config.config_gcnet_lr import ConfigGCNet
from PGM.pgm import PGM

from pathlib import Path
import numpy as np

# set up GCNet model and RDS analysis
config = ConfigGCNet()
config.load_state = True
config.n_rds_each_disp = 256
pgm = PGM(config)


interaction = pgm.binocular_interaction
s = 0
seed = pgm.config.seed_to_analyse[s]
epoch2load, iter2load = pgm.config.epoch_iter_to_load_default[s]

# compute activation stats for each eye reference
path = Path(pgm.save_dir, f"experiment_{seed}", f"pgm_iter_{iter2load}")
ref_stats = np.load(f"{path}/ref_stats.npy", allow_pickle=True).item()

# load reference weights
w_ref = np.load(f"{path}/reference_weight.npy")


def compute_prob_x1_x2(
    deltaLog_x1: Float[np.ndarray, "n_samples none"],
    deltaLog_x2: Float[np.ndarray, "none n_samples"],
    gamma: float = 0.9,
    beta: float = -1.0,
    alpha: float = -0.0,
) -> Float[np.ndarray, "n_samples n_samples"]:

    lmbda = 0.2  #
    delta = deltaLog_x1 - deltaLog_x2
    # psi = gamma - (1 - gamma - lmbda) * expit(beta * delta + alpha)
    psi = expit(beta * delta + alpha)

    return psi


# compute deltaLog, [dotMatch, dotDens, 2*n_rds_each_disp]
deltaLog_odd = pgm.compute_deltaLog(ref_stats, w_ref)

disp_labels = ref_stats["labels"]  # [dotMatch, dotDens, 2*n_rds_each_disp]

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
        deltaLog_x1 = deltaLog_near
        deltaLog_x2 = deltaLog_far
        p_correct = compute_prob_x1_x2(deltaLog_x1, deltaLog_x2)  # [n_rds]

        # use = ~np.eye(len(idx_near), dtype=bool)
        # p_2afc[dm, dd] = p_correct[use].mean()
        # p_2afc_std[dm, dd] = p_correct[use].std()
        p_2afc[dm, dd] = p_correct.mean()
        p_2afc_std[dm, dd] = p_correct.std()

pgm.plotLine_2afc_performance(
    p_2afc,
    p_2afc_std,
    save_flag=False,
)
# %%
import matplotlib.pyplot as plt

beta = -3.5
alpha = 0.0
delta = np.arange(-10, 10, 0.1)
psi = expit(beta * delta + alpha)
plt.plot(delta, psi)
