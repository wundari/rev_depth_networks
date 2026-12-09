# %%
from config.config_gcnet_lr import ConfigGCNet
from engine.engine_gcnet_lr import EngineGCNet
from config.config_bi import ConfigBI
from Fourier_analysis.fourier_analysis import FourierAnalysis


def main():

    config = ConfigGCNet()
    config.load_state = True
    config.compile_mode = None  # prevent unexpected result
    config_bi = ConfigBI()
    engine = EngineGCNet(config)

    fa = FourierAnalysis(engine, config_bi)

    # prepare dataset
    train_loader, validation_loader, test_loader = engine.prepare_dataset()
    fa.compute_fourier_power_ratio(train_loader)

    # plot integration spectrum ratio for a single type of binocular interaction
    fa.plotLine_fourier_power_ratio_interaction()


if __name__ == "__main__":
    main()
