# %%

from config.config_bnn import ConfigBNN
from config.config_gcnet_lr import ConfigGCNet
from config.config_psycho import ConfigPsycho

from Psycho_PGM_fit.psycho_pgm_fit import PsychoPGMFit

# %%
# config = ConfigGCNet()
config = ConfigBNN()
config_psycho = ConfigPsycho()
pscyho_pgm_fit = PsychoPGMFit(config, config_psycho)

results, beta_rds, pos_bias_rds = pscyho_pgm_fit.fit_wrapper()

pscyho_pgm_fit.plot_fit(results)

# %%
