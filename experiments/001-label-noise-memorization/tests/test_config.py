from label_noise_memorization.config import (
    PROJECT_ROOT,
    DataConfig,
    OptimizationConfig,
    OutputConfig,
    TrainConfig,
    load_experiment_config,
    load_formal_plan_config,
)


def test_development_config_loads() -> None:
    config = load_experiment_config(PROJECT_ROOT / "configs/development.toml")

    assert config.run_kind == "development"
    assert config.data == DataConfig()
    assert config.model.name == "small_cnn"
    assert config.train == TrainConfig()
    assert config.optimization == OptimizationConfig()
    assert config.output == OutputConfig()


def test_formal_config_loads_locked_primary_matrix() -> None:
    plan = load_formal_plan_config(PROJECT_ROOT / "configs/formal.toml")

    assert plan.run_kind == "formal"
    assert plan.noise_ratios == (0.0, 0.1, 0.2, 0.4)
    assert plan.train_seeds == (0, 1, 2)
    assert plan.data_seed == 2025
    assert plan.epochs == 30
    assert plan.batch_size == 128
    assert plan.optimization == OptimizationConfig()
    assert plan.device == "auto"
    assert plan.output_root == PROJECT_ROOT / "results" / "formal"
