# %%

from config.config_bnn import ConfigBNN
from config.config_psycho import ConfigPsycho

from Psycho_PGM_fit.psycho_pgm_fit import PsychoPGMFit

# %%
config = ConfigBNN()
config_psycho = ConfigPsycho()
psycho_pgm = PsychoPGMFit(config, config_psycho)

# results, beta_rds, pos_bias_rds = psycho_pgm.fit_wrapper()

# # plot fitting
# psycho_pgm.plotLine_psycho_pgm_fit()

# plot fitting all seeds, single interaction
psycho_pgm.plotLine_psycho_pgm_fit_seeds()

# compute loss for all interactions
psycho_pgm.compute_loss_interactions()

# plot bar loss all interactions
psycho_pgm.plotBar_psycho_pgm_loss_interactions()

# %%
