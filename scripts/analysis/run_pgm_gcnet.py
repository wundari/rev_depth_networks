# %%
from config.config_gcnet_lr import ConfigGCNet
from PGM.pgm import PGM

from pathlib import Path
import numpy as np


# %%
def main():
    # set up GCNet model and RDS analysis
    config = ConfigGCNet()
    config.load_state = True
    config.n_rds_each_disp = 256
    pgm = PGM(config)

    # create rds_bank
    # RDS bank structure: [dotMatch dotDens disp_magnitude n_rds_each_disp]
    rds_bank = pgm.create_rds_bank(pgm.background_flag, pgm.pedestal_flag)

    # pred_disp, pred_disp_labels = analysis.compute_disp_map_rds(rds_bank)
    # pred_disp: [dotMatch, dotDens, 2*n_rds_each_disp, h, w]
    # pred_disp_labels = [dotMatch, dotDens, 2*n_rds_each_disp]

    interactions = pgm.config.interactions
    # interactions = ["default"]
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
            # ref_stats = pgm.compute_ref_stats(rds_bank)
            path = Path(pgm.save_dir, f"experiment_{seed}", f"pgm_iter_{iter2load}")
            ref_stats = np.load(f"{path}/ref_stats.npy", allow_pickle=True).item()

            # plot predicted disparity variance
            # pgm.plot_pred_disp_variance(ref_stats)

            # compute reference weights
            # w_ref = pgm.compute_reference_weight(ref_stats)
            # pgm.plot_reference_weight(w_ref)
            w_ref = np.load(f"{path}/reference_weight.npy")

            # compute expected disparity
            E_near, E_far = pgm.compute_expected_disp(ref_stats, w_ref)
            pgm.plot_expected_disp(E_near, E_far)

            # simulate 2-AFC
            p_2afc, p_2afc_std = pgm.simulate_2afc(ref_stats, w_ref)
            pgm.plotLine_2afc_performance(p_2afc, p_2afc_std)

        # # plot average expected_disp across seeds
        # pgm.plot_expected_disp_seeds()

        # # plot average reference weight across seeds
        # pgm.plot_reference_weights_seeds()

        # plot average p_2afc across seeds
        pgm.plotLine_2afc_performance_seeds()


if __name__ == "__main__":
    main()


# %% debugging simulate_2afc
from scipy.special import expit
from config.config_gcnet_lr import ConfigGCNet
from PGM.pgm import PGM

from pathlib import Path
import numpy as np
from jaxtyping import Float

# set up GCNet model and RDS analysis
config = ConfigGCNet()
config.load_state = True
config.n_rds_each_disp = 256
pgm = PGM(config)

interaction = pgm.binocular_interaction
s = 0
seed = pgm.config.seed_to_analyse[s]
if interaction == "default":
    epoch2load, iter2load = pgm.config.epoch_iter_to_load_default[s]
elif interaction == "bem":
    epoch2load, iter2load = pgm.config.epoch_iter_to_load_bem[s]
elif interaction == "cmm":
    epoch2load, iter2load = pgm.config.epoch_iter_to_load_cmm[s]
else:  # sum_diff
    epoch2load, iter2load = pgm.config.epoch_iter_to_load_sum_diff[s]

# compute activation stats for each eye reference
path = Path(pgm.save_dir, f"experiment_{seed}", f"pgm_iter_{iter2load}")
ref_stats = np.load(f"{path}/ref_stats.npy", allow_pickle=True).item()

# load reference weights
w_ref = np.load(f"{path}/reference_weight.npy")


# %%
def compute_prob_x1_x2(
    deltaLog_x1: Float[np.ndarray, "n_samples none"],
    deltaLog_x2: Float[np.ndarray, "none n_samples"],
    gamma: float = 0.9,
    beta: float = -0.6027,  # -1.0
    alpha: float = -1.052,  # -2.5,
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
# %% fit_with_psycho(self):
import torch
import numpy as np
from scipy.special import expit, xlogy, xlog1py
from scipy.optimize import minimize

# load psycho data
filename = f"Psychophysics/data/bw23_001/psycho_stat_all_df.pt"
psycho_df = torch.load(
    filename, weights_only=False
)  # [dotDens, dotMatch1, sbjID, mean_correct, sem_correct]

psycho_df = psycho_df.copy()

# Rounding to avoid floating-point indexing issues
psycho_df["dotDens"] = psycho_df["dotDens"].round(3)

# Must follow the condition order of your GC-Net arrays
dotMatch_list = np.array([0.0, 0.5, 1.0])
dotDens_list = np.arange(1, 10) / 10

# Calculate group mean and SEM across participants
psycho_stat = (
    psycho_df.groupby(["dotMatch1", "dotDens"])["mean_correct"]
    .agg(["mean", "sem", "count"])
    .reset_index()
)

# Group-average performance [dotMatch, dotDens]
human_mean = (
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
human_sem = (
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

assert np.isfinite(human_mean).all()

print(human_mean.shape)  # [dotMatch, dotDens]
print(human_sem.shape)  # [dotMatch, dotDens]

human_mean[0]  # aRDS
human_mean[1]  # hmRDS
human_mean[2]  # cRDS


# %%
def mse_loss(
    p_pred: np.ndarray,
    human_mean: np.ndarray,
):
    """
    Mean squared error between predicted GC-Net
    2AFC performance and human performance.

    Args:
        p_pred: [dotMatch, dotDens]
        human_mean: [dotMatch, dotDens]
    """

    if p_pred.shape != human_mean.shape:
        raise ValueError("Shape mismatch.")

    return np.mean((p_pred - human_mean) ** 2)


def bce_loss(
    p_pred: np.ndarray,
    human_mean: np.ndarray,
    eps: float = 1e-12,
):
    """
    Binary cross-entropy with human proportion-correct
    values as soft targets.

    Args:
        p_pred: GC-Net predicted performance.
        human_mean: Human psychophysical performance.
    """

    p_pred = np.asarray(p_pred, dtype=np.float64)
    human_mean = np.asarray(human_mean, dtype=np.float64)

    # Numerical stability
    p = np.clip(p_pred, eps, 1.0 - eps)
    y = human_mean

    loss = -(y * np.log(p) + (1.0 - y) * np.log1p(-p))

    return loss.mean()


def compute_pairwise_evidence(
    deltaLog_odd,
    disp_labels,
    exclude_same_seed=True,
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

            # if len(near) == 0 or len(far) == 0:
            #     raise ValueError("Missing near or far stimuli")

            # # Every physically near/far pair
            # diff = near[:, None] - far[None, :]

            # if exclude_same_seed:

            #     if len(near) != len(far):
            #         raise ValueError("Expected balanced seed groups")

            #     # Near and far at corresponding repeat
            #     # indices share a generation seed.
            #     keep = ~np.eye(len(near), dtype=bool)

            #     diff = diff[keep]

            # else:
            #     diff = diff.ravel()

            # if diff.size == 0:
            #     raise ValueError("No admissible pairs")

            diff = near - far
            evidence[c, k] = diff

    return evidence


def predict_psychometric(
    evidence,
    condition_shape,
    beta,
    position_bias=0.0,
):
    """
    Predict GC-Net 2AFC performance.

    Returns:
        p_correct: [dotMatch, dotDens]
        p_state1:  [dotMatch, dotDens]
        p_state2:  [dotMatch, dotDens]
    """

    # if beta < 0:
    #     raise ValueError("beta must be nonnegative")

    p_state1 = np.empty(condition_shape)
    # p_state2 = np.empty(condition_shape)

    for (c, k), diff in evidence.items():

        # Near presented first
        p_state1[c, k] = expit(beta * diff + position_bias).mean()

        # Near presented second
        # p_state2[c, k] = expit(beta * diff - position_bias).mean()

    # p_correct = 0.5 * (p_state1 + p_state2)

    # return p_correct, p_state1, p_state2
    return p_state1


def fit_psychometric(
    evidence,
    human_mean: np.ndarray,
    loss_fn,
    fit_mask: np.ndarray | None = None,
    fit_bias: bool = False,
):
    """
    Fit logistic psychometric response model using
    human proportion-correct data.

    Args:
        evidence:
            Dictionary containing pairwise GC-Net
            evidence differences.

        human_mean:
            [dotMatch, dotDens]

        fit_mask:
            [dotMatch, dotDens].
            Boolean mask indicating fitting conditions.

        fit_bias:
            False: optimize beta only, b = 0.
            True: optimize beta and |b|.

    Returns:
        Dictionary containing fitted parameters,
        predicted performance, and optimization results.
    """

    human_mean = np.asarray(human_mean, dtype=np.float64)
    shape = human_mean.shape

    if fit_mask is None:
        fit_mask = np.ones(shape, dtype=bool)

    fit_mask = np.asarray(fit_mask, dtype=bool)

    if fit_mask.shape != shape or not fit_mask.any():
        raise ValueError("Invalid fitting mask.")

    # Objective function
    def objective(theta):

        beta = theta[0]
        position_bias = theta[1] if fit_bias else 0.0

        # Predict performance for all conditions
        # p_pred, _, _ = predict_psychometric(
        #     evidence,
        #     shape,
        #     beta,
        #     position_bias,
        # )
        p_pred = predict_psychometric(
            evidence,
            shape,
            beta,
            position_bias,
        )

        # Compute error only for fitting conditions
        # loss = mse_loss(
        #     p_pred[fit_mask],
        #     human_mean[fit_mask],
        # )
        loss = loss_fn(
            p_pred[fit_mask],
            human_mean[fit_mask],
        )

        return loss

    # Parameter initialization and constraints
    if fit_bias:
        starts = [
            [beta0, bias0]
            for beta0 in (-1.0, -0.1, 0.1, 1.0)
            for bias0 in (-3.0, -1.0, -0.1, 0.1, 1.0, 3.0)
        ]
        # bounds = [
        #     (None, None),
        #     (0.0, None),
        # ]
        bounds = [
            (-1.0, 1.0),
            (-3.0, 3.0),
        ]

    else:
        starts = [
            [-1.0],
            [-0.1],
            [0.0],
            [0.1],
            [1.0],
        ]
        bounds = [
            (-1.0, 1.0),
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
    bias_hat = best.x[1] if fit_bias else 0.0

    # Predict all experimental conditions
    p_pred = predict_psychometric(
        evidence,
        shape,
        beta_hat,
        bias_hat,
    )

    return {
        "beta": beta_hat,
        "position_bias": bias_hat,
        "mse": best.fun,
        "rmse": np.sqrt(best.fun),
        "p_correct": p_pred,
        # "p_state1": p_state1,
        # "p_state2": p_state2,
        "fit_mask": fit_mask,
        "optimizer": best,
    }


# %% Compute GC-Net evidence using the function
# from Step 1 of the previous analysis
evidence = compute_pairwise_evidence(
    deltaLog_odd,
    disp_labels,
)

# Fit both beta and position_bias magnitude
results = fit_psychometric(
    evidence=evidence,
    loss_fn=mse_loss,
    human_mean=human_mean,
    fit_bias=True,
)

print(f"Beta: {results['beta']:.6f}")
print(f"|Position bias|: {results['position_bias']:.6f}")
print(f"MSE: {results['mse']:.6f}")
print(f"RMSE: {results['rmse']:.6f}")

# Predicted 2AFC performance [3, 9]
p_dnn = results["p_correct"]

rds_names = ["aRDS", "hmRDS", "cRDS"]

beta_rds = np.empty(3)
pos_bias_rds = np.empty(3)
p_dnn_rds = np.empty_like(human_mean)

for c, rds_name in enumerate(rds_names):

    fit_mask = np.zeros(human_mean.shape, dtype=bool)
    fit_mask[c, :] = True

    result = fit_psychometric(
        evidence=evidence,
        loss_fn=mse_loss,
        human_mean=human_mean,
        fit_mask=fit_mask,
        fit_bias=True,
    )

    beta_rds[c] = result["beta"]
    pos_bias_rds[c] = result["position_bias"]
    p_dnn_rds[c] = result["p_correct"][c]

    print(
        f"{rds_name}: beta = {beta_rds[c]:.4f}, pos_bias = {pos_bias_rds[c]:.4f}, RMSE = {result['rmse']:.4f}"
    )


# %% Claude
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


# ---------------------------------------------------------------- human data
def load_human(path_or_df, sem_floor=0.02):
    """Return human_mean, human_sem, n_subj, each [dotMatch, dotDens] (ascending order)."""
    df = path_or_df
    df = df.assign(dotDens=df.dotDens.round(3), dotMatch1=df.dotMatch1.round(3))
    g = df.groupby(["dotMatch1", "dotDens"]).mean_correct
    mean = g.mean().unstack()  # [3, 9]
    sem = (g.std(ddof=1) / np.sqrt(g.count())).unstack()  # across-subject SEM
    return (
        mean.values,
        np.maximum(sem.values, sem_floor),
        mean.index.values,
        mean.columns.values,
    )


# ---------------------------------------------------------------- evidence
def compute_pairwise_evidence(deltaLog_odd, disp_labels, pairing="all_cross_seed"):
    """
    pairing:
      'same_seed'      near[i]-far[i]                      (n pairs)
      'all'            every near/far pair                 (n^2 pairs)
      'all_cross_seed' every pair except i==j             (n^2-n pairs)  <- default
    """
    s = np.asarray(deltaLog_odd, float)
    lab = np.asarray(disp_labels)
    if s.shape != lab.shape:
        raise ValueError("shape mismatch")
    if not np.isfinite(s).all():
        raise ValueError("non-finite evidence")
    if np.any(lab == 0):
        raise ValueError("zero labels")
    ev = {}
    for c in range(s.shape[0]):
        for k in range(s.shape[1]):
            near, far = s[c, k, lab[c, k] > 0], s[c, k, lab[c, k] < 0]
            if len(near) == 0 or len(far) == 0:
                raise ValueError("missing near/far")
            if pairing == "same_seed":
                if len(near) != len(far):
                    raise ValueError("unbalanced")
                d = near - far
            else:
                d = near[:, None] - far[None, :]
                if pairing == "all_cross_seed":
                    d = d[~np.eye(len(near), dtype=bool)]
                else:
                    d = d.ravel()
            # d = near - far
            ev[c, k] = d
    return ev


# ---------------------------------------------------------------- model
def predict_psychometric(evidence, shape, beta, position_bias=0.0):
    """
    P(choose interval 1) = expit(beta*(x1 - x2) + b)
      near first : correct = expit( beta*d + b)
      near second: correct = 1 - expit(-beta*d + b) = expit(beta*d - b)
    Returns p_correct (counterbalanced), p_state1, p_state2.
    """
    p1, p2 = np.empty(shape), np.empty(shape)
    for (c, k), d in evidence.items():
        p1[c, k] = expit(-beta * d - position_bias).mean()
        # p2[c, k] = expit(beta * d - position_bias).mean()
    return p1


def weighted_mse(p, h, w=None):
    return np.mean((p - h) ** 2) if w is None else np.sum(w * (p - h) ** 2) / np.sum(w)


def fit_psychometric(
    evidence, human_mean, human_sem=None, fit_mask=None, fit_bias=False
):
    h = np.asarray(human_mean, float)
    shape = h.shape
    fit_mask = np.ones(shape, bool) if fit_mask is None else np.asarray(fit_mask, bool)
    if fit_mask.shape != shape or not fit_mask.any():
        raise ValueError("bad mask")
    w = None if human_sem is None else 1.0 / np.asarray(human_sem) ** 2

    def obj(theta):
        b = theta[1] if fit_bias else 0.0
        p = predict_psychometric(evidence, shape, theta[0], b)
        return weighted_mse(
            p[fit_mask], h[fit_mask], None if w is None else w[fit_mask]
        )

    # scale of evidence sets sensible beta starts
    allv = np.concatenate([np.ravel(v) for v in evidence.values()])
    s = np.std(allv) + 1e-12
    betas = np.arange(-2.0, 2.5, 0.5) / s
    if fit_bias:
        # starts = [[b0, c0] for b0 in betas for c0 in np.arange(-3.0, 3.1, 1.0)]
        # bounds = [(0, None), (0, None)]  # |b|; p_correct is even in b now
        starts = [
            [beta0, bias0]
            for beta0 in (-5.0, -1.0, -0.1, 0.1, 1.0, 5.0)
            for bias0 in (-5.0, -1.0, -0.1, 0.1, 1.0, 5.0)
        ]
        # bounds = [
        #     (None, None),
        #     (0.0, None),
        # ]
        bounds = [
            (None, None),
            (None, None),
        ]
    else:
        starts = [[b0] for b0 in betas]
        bounds = [(-5.0, None)]

    fits = [minimize(obj, x0, method="L-BFGS-B", bounds=bounds) for x0 in starts]
    ok = [f for f in fits if np.isfinite(f.fun)]
    if not ok:
        raise RuntimeError("optimization failed")
    best = min(ok, key=lambda f: f.fun)
    beta, bias = best.x[0], (best.x[1] if fit_bias else 0.0)
    p = predict_psychometric(evidence, shape, beta, bias)
    return dict(
        beta=beta,
        position_bias=bias,
        loss=best.fun,
        rmse=np.sqrt(
            np.mean((p - h)[fit_mask] ** 2)
        ),  # unweighted, comparable across fits
        r=np.corrcoef(p[fit_mask], h[fit_mask])[0, 1],
        p_correct=p,
        # p_state1=p1,
        # p_state2=p2,
        optimizer=best,
    )


human_mean, human_sem, _, _ = load_human(
    psycho_df
)  # or use torch.load(...) then load_human

ev = compute_pairwise_evidence(
    deltaLog_odd, disp_labels
)  # default: all cross-seed pairs
res = fit_psychometric(ev, human_mean, human_sem, fit_bias=True)
p_dnn = res["p_correct"]  # now a full [3, 9]

# %%
