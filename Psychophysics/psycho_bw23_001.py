# %% load necessary modules

import os
import scipy.io as sio
import numpy as np
import pandas as pd
from scipy.stats import sem

import matplotlib.pyplot as plt
import seaborn as sns

from config.config_psycho import ConfigPsycho


# %%
class Psycho_Sbj:
    def __init__(self, config: ConfigPsycho, sbjID: str):

        self.config = config
        self.sbjID = sbjID
        self.experiment_id = config.experiment_id

        # make dirs
        self.make_dirs()

        # load data
        self.load_data()

        ## get stimulus params
        self.stimParams = sio.loadmat(self.paths_expInfo[0])["experimentInfo"]
        self.dotMatch_list = self.stimParams[0, 0]["dotMatch_list"][0]
        self.dotDens_list = self.stimParams[0, 0]["dotDens_list"][0]
        self.disp_list = self.stimParams[0, 0]["disp_list"][0]
        self.n_reps = self.stimParams[0, 0]["n_reps"]

        ## read data
        mat = sio.loadmat(self.paths_outObs[1])["outObs"]
        self.dotMatch_trial = mat[0, 0]["matchTrial"]
        self.dotDens_trial = mat[0, 0]["dotDensTrial"]
        self.obsResp_trial = mat[0, 0]["obsResp"]
        self.trueResp_trial = mat[0, 0]["trueResp"]

        self.n_dotDens, self.n_conds, self.n_reps = self.obsResp_trial.shape
        # notes: n_conds consist of 6 condition comparisons:
        # [ards_near vs ards_far,
        #  ards_far vs ards_near,
        #  hmrds_near vs hmrds_far,
        #  hmrds_far vs hmrds_near,
        #  crds_near vs crds_far,
        #  crds_far vs crds_near]

    def make_dirs(self):
        """
        make folders for analysis
        """

        # parent_folder = "/media/wundari/S990Pro2_4TB"
        parent_folder = os.path.abspath(f"{os.curdir}/")
        self.datadir = (
            f"{parent_folder}/Psychophysics/data/{self.experiment_id}/{self.sbjID}"
        )

        # saving directory
        self.psycho_dir = os.path.join(f"{parent_folder}/Psychophysics/")
        if not os.path.exists(self.psycho_dir):
            os.makedirs(self.psycho_dir)

        # experiment directory
        run_id = self.config.experiment_id
        self.experiment_dir = os.path.join(
            self.psycho_dir,
            f"run/experiment_{run_id}",
        )
        if not os.path.exists(self.experiment_dir):
            os.makedirs(self.experiment_dir)

        # plots directory
        self.plot_dir = os.path.join(self.experiment_dir, "plots")
        if not os.path.exists(self.plot_dir):
            os.makedirs(self.plot_dir)

    def load_data(self):
        paths = []
        for root, dirs, files in os.walk(self.datadir):
            for file in files:
                paths.append(os.path.join(root, file))

        self.paths_outObs = []
        self.paths_display = []
        self.paths_stim = []
        self.paths_expInfo = []
        for i in range(len(paths)):
            if paths[i].find("outObs.mat") > -1:
                self.paths_outObs.append(paths[i])

            elif paths[i].find("display.mat") > -1:
                self.paths_display.append(paths[i])

            elif paths[i].find("stim.mat") > -1:
                self.paths_stim.append(paths[i])

            elif paths[i].find("experimentInfo.mat") > -1:
                self.paths_expInfo.append(paths[i])

        # sort paths
        self.paths_outObs.sort()
        self.paths_display.sort()
        self.paths_stim.sort()

    def create_dataframe(self):
        ## create a matrix collecting all data
        n_runs = len(self.paths_outObs) - 1  # excluding the practice, run=0
        # n_runs = 5
        n_trials = self.n_dotDens * self.n_conds * self.n_reps
        n_rows = n_runs * n_trials

        # psycho_data: [run, trial, dotDens, dotMatch1, dotMatch2, disp1, disp2, trueResp, obsResp]
        psycho_data = np.zeros((n_rows, 9))
        count = 0
        for run in range(1, n_runs + 1):
            # read data
            # prompt in the psycho exp: which presentation (1st or 2nd) looks closer to the participant?
            # 1 -> 1st presentationis closer; 2 -> 2nd presentation is closer
            mat = sio.loadmat(self.paths_outObs[run])["outObs"]
            dotMatch_trial = mat[0, 0][
                "matchTrial"
            ]  # [n_dotDens, n_conds, 1st-2nd_presentation, n_reps]
            dotDens_trial = mat[0, 0]["dotDensTrial"]  # [n_dotDens, n_cond, n_reps]
            obsResp_trial = mat[0, 0]["obsResp"]  # [n_dotDens, n_cond, n_reps]
            trueResp_trial = mat[0, 0]["trueResp"]  # 1: first presentation is near
            disp_trial = mat[0, 0]["dispTrial"]  # disp<0 -> near

            # store data
            trial = 0
            for i in range(self.n_dotDens):  # iterate over dot density
                for j in range(self.n_conds):  # iterate over rds condition
                    for k in range(self.n_reps):  # iterate over rep
                        psycho_data[count, 0] = run
                        psycho_data[count, 1] = trial
                        psycho_data[count, 2] = dotDens_trial[i, j, k]

                        # dotMatch presentation 1
                        psycho_data[count, 3] = dotMatch_trial[i, j, 0, k]
                        # dotMatch presentation 2
                        psycho_data[count, 4] = dotMatch_trial[i, j, 1, k]

                        # disp presentation 1
                        psycho_data[count, 5] = disp_trial[i, j, 0, k]
                        # disp presentation 2
                        psycho_data[count, 6] = disp_trial[i, j, 1, k]

                        psycho_data[count, 7] = trueResp_trial[i, j, k]
                        psycho_data[count, 8] = obsResp_trial[i, j, k]

                        trial += 1
                        count += 1

        # create pandas dataframe
        psycho_df = pd.DataFrame(
            psycho_data,
            columns=[
                "run",
                "trial",
                "dotDens",
                "dotMatch1",
                "dotMatch2",
                "disp1",
                "disp2",
                "trueResp",
                "obsResp",
            ],
        )
        psycho_df.loc[:, "sbjID"] = self.stimParams[0, 0]["sbjID"][0]

        # delete rows containing nan response
        psycho_df = psycho_df.dropna()

        # calculate the correctness of participant's response
        psycho_df.loc[:, "correct"] = psycho_df.obsResp == psycho_df.trueResp

        return psycho_df

    def stat_psycho(self, psycho_df):
        # compute stat

        # average across trials
        psycho_group_df = (
            psycho_df.groupby(["dotDens", "dotMatch1", "sbjID", "run"])
            .correct.agg(["mean"])
            .reset_index()
        )
        psycho_group_df = psycho_group_df.rename(columns={"mean": "mean_correct"})

        # average across runs
        psycho_stat_df = (
            psycho_group_df.groupby(["dotDens", "dotMatch1", "sbjID"])
            .mean_correct.agg(["mean", sem])
            .reset_index()
        )
        psycho_stat_df = psycho_stat_df.rename(
            columns={"mean": "mean_correct", "sem": "sem_correct"}
        )

        return psycho_stat_df

    def plotLine_psycho(self, psycho_stat_df, save_flag):
        # start plotting
        sns.set()
        sns.set(context="paper", style="white", font_scale=3, palette="deep")

        figsize = (9, 9)
        n_row = 1
        n_col = 1
        fig, axes = plt.subplots(
            figsize=figsize, nrows=n_row, ncols=n_col, sharex=True, sharey=True
        )

        fig.text(
            0.5,
            1.0,
            "Near/far judgment in RDSs as a function of dot density ({})".format(
                self.sbjID
            ),
            ha="center",
        )
        fig.text(-0.03, 0.5, "Proportion correct", va="center", rotation=90)
        fig.text(0.5, -0.03, "Dot density", ha="center")

        fig.tight_layout()
        plt.subplots_adjust(wspace=0.2, hspace=0.2)

        ## plot the error bar for ards
        dotMatch = 0.0
        x = np.array(psycho_stat_df.dotDens.unique().tolist())
        y = np.array(
            psycho_stat_df.loc[psycho_stat_df.dotMatch1 == dotMatch].mean_correct
        )
        y_err = np.array(
            psycho_stat_df.loc[psycho_stat_df.dotMatch1 == dotMatch].sem_correct
        )
        axes.errorbar(x, y, yerr=y_err, lw=3, c="red", ls="-", capsize=7)

        # plot the marker
        axes.plot(x, y, "o", markersize=12, c="red")

        ## plot the error bar for hmrds
        dotMatch = 0.5
        x = np.array(psycho_stat_df.dotDens.unique().tolist())
        y = np.array(
            psycho_stat_df.loc[psycho_stat_df.dotMatch1 == dotMatch].mean_correct
        )
        y_err = np.array(
            psycho_stat_df.loc[psycho_stat_df.dotMatch1 == dotMatch].sem_correct
        )
        axes.errorbar(x, y, yerr=y_err, lw=3, c="green", ls="-", capsize=7)

        # plot the marker
        axes.plot(x, y, "o", markersize=12, c="green")

        ## plot the error bar for crds
        dotMatch = 1.0
        x = np.array(psycho_stat_df.dotDens.unique().tolist())
        y = np.array(
            psycho_stat_df.loc[psycho_stat_df.dotMatch1 == dotMatch].mean_correct
        )
        y_err = np.array(
            psycho_stat_df.loc[psycho_stat_df.dotMatch1 == dotMatch].sem_correct
        )
        axes.errorbar(x, y, yerr=y_err, lw=3, c="blue", ls="-", capsize=7)

        # plot the marker
        axes.plot(x, y, "o", markersize=12, c="blue")

        # plot chance level
        axes.plot([0, 1], [0.5, 0.5], lw=3, ls="--", c="black")

        # legend
        plt.legend(["aRDS", "hmRDS", "cRDS"], fontsize=20)  # ,
        # loc="lower right")

        x_low = 0
        x_up = 1.05
        x_step = 0.2
        y_low = 0.0
        y_up = 1.05
        y_step = 0.2

        axes.set_xticks(np.round(np.arange(x_low, x_up, x_step), 2))
        axes.set_xticklabels(np.round(np.arange(x_low, x_up, x_step), 2))
        axes.set_yticks(np.round(np.arange(y_low, y_up, y_step), 2))
        axes.set_yticklabels(np.round(np.arange(y_low, y_up, y_step), 2))

        axes.set_xlim(x_low, x_up)
        axes.set_ylim(y_low, y_up)

        # hide the right and top spines
        axes.spines["right"].set_visible(False)
        axes.spines["top"].set_visible(False)

        # only show ticks on the left and bottom spines
        axes.yaxis.set_ticks_position("left")
        axes.xaxis.set_ticks_position("bottom")

        if save_flag == 1:
            fig.savefig(
                f"{self.plot_dir}/PlotLine_psycho_{self.sbjID}.pdf",
                dpi=600,
                bbox_inches="tight",
            )

        plt.close()

    def plotLine_psycho_avg(self, psycho_stat_all_df, save_flag):
        ## average across participant
        psycho_stat_df = (
            psycho_stat_all_df.groupby(["dotDens", "dotMatch1"])
            .mean_correct.agg(["mean", sem])
            .reset_index()
        )
        psycho_stat_df = psycho_stat_df.rename(
            columns={"mean": "mean_correct", "sem": "sem_correct"}
        )

        # start plotting
        sns.set()
        sns.set(context="paper", style="white", font_scale=3, palette="deep")

        figsize = (9, 9)
        n_row = 1
        n_col = 1
        fig, axes = plt.subplots(
            figsize=figsize, nrows=n_row, ncols=n_col, sharex=True, sharey=True
        )

        fig.text(
            0.5,
            1.0,
            "Near/far judgment in RDSs as a function of dot density (AVG)",
            ha="center",
        )
        fig.text(-0.03, 0.5, "Proportion correct", va="center", rotation=90)
        fig.text(0.5, -0.03, "Dot density", ha="center")

        fig.tight_layout()
        plt.subplots_adjust(wspace=0.2, hspace=0.2)

        ## plot the error bar for ards
        dotMatch = 0.0
        x = np.array(psycho_stat_df.dotDens.unique().tolist())
        y = np.array(
            psycho_stat_df.loc[psycho_stat_df.dotMatch1 == dotMatch].mean_correct
        )
        y_err = np.array(
            psycho_stat_df.loc[psycho_stat_df.dotMatch1 == dotMatch].sem_correct
        )
        axes.errorbar(x, y, yerr=y_err, lw=3, c="red", ls="-", capsize=7)

        # plot the marker
        axes.plot(x, y, "o", markersize=12, c="red")

        ## plot the error bar for hmrds
        dotMatch = 0.5
        x = np.array(psycho_stat_df.dotDens.unique().tolist())
        y = np.array(
            psycho_stat_df.loc[psycho_stat_df.dotMatch1 == dotMatch].mean_correct
        )
        y_err = np.array(
            psycho_stat_df.loc[psycho_stat_df.dotMatch1 == dotMatch].sem_correct
        )
        axes.errorbar(x, y, yerr=y_err, lw=3, c="green", ls="-", capsize=7)

        # plot the marker
        axes.plot(x, y, "o", markersize=12, c="green")

        ## plot the error bar for crds
        dotMatch = 1.0
        x = np.array(psycho_stat_df.dotDens.unique().tolist())
        y = np.array(
            psycho_stat_df.loc[psycho_stat_df.dotMatch1 == dotMatch].mean_correct
        )
        y_err = np.array(
            psycho_stat_df.loc[psycho_stat_df.dotMatch1 == dotMatch].sem_correct
        )
        axes.errorbar(x, y, yerr=y_err, lw=3, c="blue", ls="-", capsize=7)

        # plot the marker
        axes.plot(x, y, "o", markersize=12, c="blue")

        # plot chance level
        axes.plot([0, 1], [0.5, 0.5], lw=3, ls="--", c="black")

        # legend
        plt.legend(["aRDS", "hmRDS", "cRDS"], fontsize=20)  # ,
        # loc="lower right")

        x_low = 0.0
        x_up = 1.05
        x_step = 0.2
        y_low = 0.0
        y_up = 1.05
        y_step = 0.2

        axes.set_xticks(np.round(np.arange(x_low, x_up, x_step), 2))
        axes.set_xticklabels(np.round(np.arange(x_low, x_up, x_step), 2))
        axes.set_yticks(np.round(np.arange(y_low, y_up, y_step), 2))
        axes.set_yticklabels(np.round(np.arange(y_low, y_up, y_step), 2))

        axes.set_xlim(x_low, x_up)
        axes.set_ylim(y_low, y_up)

        # hide the right and top spines
        axes.spines["right"].set_visible(False)
        axes.spines["top"].set_visible(False)

        # only show ticks on the left and bottom spines
        axes.yaxis.set_ticks_position("left")
        axes.xaxis.set_ticks_position("bottom")

        if save_flag == 1:
            fig.savefig(
                f"{self.plot_dir}/PlotLine_psycho_avg.pdf", dpi=600, bbox_inches="tight"
            )

        plt.close()
