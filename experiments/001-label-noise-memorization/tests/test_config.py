from label_noise_memorization.config import (
    PROJECT_ROOT,
    DataConfig,
    OptimizationConfig,
    OutputConfig,
    TrainConfig,
    load_experiment_config,
)


def test_development_config_loads() -> None:
    config = load_experiment_config(PROJECT_ROOT / "configs/development.toml")

    assert config.run_kind == "development"
    assert config.data == DataConfig()
    assert config.model.name == "small_cnn"
    assert config.train == TrainConfig()
    assert config.optimization == OptimizationConfig()
    assert config.output == OutputConfig()
