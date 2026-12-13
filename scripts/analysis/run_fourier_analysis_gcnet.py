# %%
from config.config_gcnet_lr import ConfigGCNet
from engine.engine_gcnet_lr import EngineGCNet
from config.config_bi import ConfigBI
from Fourier_analysis.fourier_analysis import FourierAnalysis


def main():

    config = ConfigGCNet()
    config.load_state = True
    config.compile_mode = None  # prevent unexpected result
    config.batch_size_val = 8
    config_bi = ConfigBI()
    engine = EngineGCNet(config)

    fa = FourierAnalysis(engine, config_bi)

    # prepare dataset
    # train_loader, validation_loader, test_loader = engine.prepare_dataset()
    # fa.compute_fourier_power_ratio(train_loader)

    # # plot integration spectrum ratio for a single type of binocular interaction
    # fa.plotLine_fourier_power_ratio_interaction()

    # # plot integration spectrum ratio for all interactions
    # fa.plotLine_fourier_power_ratio_all_interactions()

    # lesion test
    # ablated_performance, ablated_random_performance = (
    #     fa.lesion_test(test_loader)
    # )
    # fa.lesion_test_as_function_of_thresholds(test_loader)
    # fa.plotLine_lesion_analysis()

    # plot lesion analysis for all interactions
    fa.plotLine_lesion_analysis_all_interactions()


if __name__ == "__main__":
    main()
