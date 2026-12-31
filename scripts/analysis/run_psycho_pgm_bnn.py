# %%

from config.config_bnn import ConfigBNN
from config.config_psycho import ConfigPsycho

from Psycho_PGM_fit.psycho_pgm import PsychoPGM
from Psycho_PGM_fit.psycho_pgm_plot import PsychoPGMPlot

# %%
config = ConfigBNN()
config_psycho = ConfigPsycho()
psycho_pgm = PsychoPGM(config, config_psycho)
psycho_pgm_plot = PsychoPGMPlot(config, config_psycho)

# results = psycho_pgm.fit_wrapper()

# # simulate 2-afc
# p_2afc, p_2afc_std = psycho_pgm.simulate_2afc()
# p_2afc_static, p_2afc_std_static = psycho_pgm.simulate_2afc(static=True)

# # plot fitting
# psycho_pgm_plot.plotLine_psycho_pgm_fit()
# psycho_pgm_plot.plotLine_2afc_performance_static_and_dynamic()

# # plot p-2afc static and dynamic averaged across seeds for a single interaction
# psycho_pgm_plot.plotLine_2afc_performance_static_and_dynamic_seeds()

# # plot fitting all seeds, single interaction
# psycho_pgm_plot.plotLine_psycho_pgm_fit_seeds()

# # compute loss for all interactions
# psycho_pgm.compute_loss_interactions()

# # plot bar loss all interactions
# psycho_pgm_plot.plotBar_psycho_pgm_loss_interactions()

# plot line variance all seeds
var_types = ["spatial", "between", "within", "total"]
var_bases = ["deltaLog", "mu_disp"]
# var_type = "spatial"
# var_base = "deltaLog"
for var_type in var_types:
    for var_base in var_bases:
        psycho_pgm_plot.plotLine_variance_seeds(var_type, var_base)

# %%
