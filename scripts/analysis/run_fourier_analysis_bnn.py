# %%
from config.config_bnn import ConfigBNN
from engine.engine_bnn import EngineBNN
from config.config_bi import ConfigBI
from Fourier_analysis.fourier_analysis import FourierAnalysis


def main():

    config = ConfigBNN()
    config.load_state = True
    config.compile_mode = None  # prevent unexpected result
    config_bi = ConfigBI()
    engine = EngineBNN(config)

    fa = FourierAnalysis(engine, config_bi)
    fa.config.batch_size = 8
    fa.config.batch_size_val = 8

    # prepare dataset
    # train_loader, validation_loader, test_loader = engine.prepare_dataset()
    # fa.compute_fourier_power_ratio(train_loader)

    # # plot integration spectrum ratio for a single type of binocular interaction
    # fa.plotLine_fourier_power_ratio_interaction()

    # plot integration spectrum ratio for all interactions
    fa.plotLine_fourier_power_ratio_all_interactions()


if __name__ == "__main__":
    main()
