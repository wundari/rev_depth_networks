# %%

from config.config_gcnet_lr import ConfigGCNet
from config.config_psycho import ConfigPsycho

from Psycho_PGM_fit.psycho_pgm import PsychoPGM
from Psycho_PGM_fit.psycho_pgm_plot import PsychoPGMPlot

# %%
config = ConfigGCNet()
config_psycho = ConfigPsycho()
psycho_pgm = PsychoPGM(config, config_psycho)
psycho_pgm_plot = PsychoPGMPlot(config, config_psycho)

results = psycho_pgm.fit_wrapper()

# simulate 2-afc
p_2afc, p_2afc_std = psycho_pgm.simulate_2afc()
p_2afc_static, p_2afc_std_static = psycho_pgm.simulate_2afc(static=True)

# plot fitting
psycho_pgm_plot.plotLine_psycho_pgm_fit()
psycho_pgm_plot.plotLine_2afc_performance_static_and_dynamic()

# plot p-2afc static and dynamic averaged across seeds for a single interaction
# psycho_pgm_plot.plotLine_2afc_performance_static_and_dynamic_seeds()

# plot fitting all seeds, single interaction
# psycho_pgm_plot.plotLine_psycho_pgm_fit_seeds()

# # compute loss for all interactions
# psycho_pgm.compute_loss_interactions()

# # plot bar loss all interactions
# psycho_pgm_plot.plotBar_psycho_pgm_loss_interactions()

# # plot bar loss all interactions and networks (BNN and GC-Net)
# psycho_pgm_plot.plotBar_psycho_pgm_loss_interactions_and_networks()

# %%
# psycho_pgm_plot.plotLine_model_prediction_as_function_beta()


# %%
# import numpy as np

# var_noise = psycho_pgm.ref_stats["var_spatial_deltaLog"]
# var_beta = np.einsum("rmd, rmd -> md", psycho_pgm.w_ref, var_noise)

# var_noise = psycho_pgm.ref_stats_static["var_spatial_deltaLog"]
# var_beta_static = np.einsum(
#     "rmd, rmd -> md",
#     psycho_pgm.w_ref,
#     var_noise,
# )

# var_noise = psycho_pgm.ref_stats["var_within_deltaLog"]
# var_beta = np.einsum("rmd, rmd -> md", psycho_pgm.w_ref, var_noise)

# var_noise = psycho_pgm.ref_stats_static["var_within_deltaLog"]
# var_beta_static = np.einsum(
#     "rmd, rmd -> md",
#     psycho_pgm.w_ref,
#     var_noise,
# )

# var_noise = psycho_pgm.ref_stats["var_between_deltaLog"]
# var_beta = np.einsum("rmd, rmd -> md", psycho_pgm.w_ref, var_noise)

# var_noise = psycho_pgm.ref_stats_static["var_between_deltaLog"]
# var_beta_static = np.einsum(
#     "rmd, rmd -> md",
#     psycho_pgm.w_ref,
#     var_noise,
# )
