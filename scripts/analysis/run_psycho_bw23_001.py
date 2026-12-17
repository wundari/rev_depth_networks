# %% load necessary modules

import torch
import pandas as pd
from pathlib import Path

from Psychophysics.psycho_bw23_001 import Psycho_Sbj as Psycho
from config.config_psycho import ConfigPsycho

# %matplotlib

# %%
# collect sbjID
dir_data = Path("Psychophysics/data/bw23_001")

paths_expInfo_all = sorted(
    path
    for path in dir_data.rglob("experimentInfo.mat")
    if path.is_file() and path.parent != dir_data
)

sbjID_list = [path.relative_to(dir_data).parts[0] for path in paths_expInfo_all]
# sbjID_list = [sbj_id.lstrip("0123456789") for sbj_id in sbjID_list]
# %% process each sbjID
config = ConfigPsycho()
save_flag = 1
psycho_stat_all = []
for i in range(len(sbjID_list)):

    sbjID = sbjID_list[i]
    psycho = Psycho(config, sbjID)

    # create dataframe
    psycho_df = psycho.create_dataframe()

    # compute statistic
    psycho_stat_df = psycho.stat_psycho(psycho_df)
    psycho_stat_all.append(psycho_stat_df)

    # plot
    psycho.plotLine_psycho(psycho_stat_df, save_flag)

psycho_stat_all_df = pd.concat(psycho_stat_all)
# save data
torch.save(psycho_stat_all_df, f"{psycho.data_dir}/psycho_stat_all_df.pt")
# %% average across participant
save_flag = 1
psycho.plotLine_psycho_avg(psycho_stat_all_df, save_flag)
