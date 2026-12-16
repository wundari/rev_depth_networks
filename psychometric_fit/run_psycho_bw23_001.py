#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec 28 18:54:42 2018

    Analyse psychophysics data of psycho experiment bw23_001.
    run Lib_psycho_analysis_bw23_001
    
    working dir: /media/cogni/Gamma/Experiments/experimentscinet/Psychophysics/Analysis/bw23_001/Codes/Python

@author: cogni
"""

# %% load necessary modules
from psycho_bw23_001 import Psycho_Sbj as Psycho
from psycho_bw23_001 import *
import pandas as pd
import os
#%matplotlib

# %% collect sbjID
dir_data = "../../Data/"

paths = []
for root, dirs, files in os.walk(dir_data):
    for file in files:
        paths.append(os.path.join(root, file))
        
paths_expInfo_all = []
for i in range(len(paths)):
        
    if paths[i].find("experimentInfo.mat")>-1:
        paths_expInfo_all.append(paths[i])
        
# sort paths
paths_expInfo_all.sort()

sbjID_list = []
for i in range(len(paths_expInfo_all)):
    temp = paths_expInfo_all[i]
    
    sbjID = ""
    for j in range(11, 16):
        
        if temp[j] =="/":
            break
        else:
            sbjID += temp[j]
        
    sbjID_list.append(sbjID)        
# %% process each sbjID
save_flag = 1
psycho_stat_all = []
for i in range(len(sbjID_list)):
    
    sbjID = sbjID_list[i]
    psycho = Psycho(sbjID)

    # create dataframe
    psycho_df = psycho.create_dataframe()

    # compute statistic
    psycho_stat_df = psycho.stat_psycho(psycho_df)
    psycho_stat_all.append(psycho_stat_df)

    # plot
    psycho.plotLine_psycho(psycho_stat_df, save_flag)

# %% average across participant
psycho_stat_all_df = pd.concat(psycho_stat_all)
save_flag = 1
plotLine_psycho_avg(psycho_stat_all_df, save_flag)

