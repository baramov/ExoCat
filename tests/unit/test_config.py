import pytest

from exocat.config import (
    RunRecord,
    Settings,
    apply_cli_overrides,
    load_dataset_settings,
    save_dataset_settings,
    validate_resume_change,
)
from exocat.errors import ConfigError

pytestmark = pytest.mark.unit


def test_settings_defaults_match_plan():
    s = Settings()
    assert s.epochs == 500
    assert s.checkpoint_interval == 50
    assert s.metrics_interval == 10
    assert s.model_size == "auto"
    assert s.batch_size == "auto"
    assert s.crop_size == 256
    assert s.loss_domain == "symlog"
    assert s.symlog_b == 0.18
    assert s.perceptual_loss is False
    assert s.perceptual_weights == ""
    assert s.ema is False
    assert s.resolution_stages is True
    assert s.cache is False
    assert s.augmentations is True
    assert s.seed == 1337
    assert s.device == "auto"
    assert s.gpu == "auto"
    assert s.quality_threshold is None
    assert s.residual is True
    assert s.channel_classes == {}


def test_settings_roundtrip():
    s = Settings(
        epochs=10, checkpoint_interval=5, model_size="M", batch_size=4, loss_domain="linear"
    )
    assert Settings.from_dict(s.to_dict()) == s


def test_settings_validation_rejects_bad_values():
    with pytest.raises(ConfigError):
        Settings(epochs=0).validate()
    with pytest.raises(ConfigError):
        Settings(checkpoint_interval=0).validate()
    with pytest.raises(ConfigError):
        Settings(metrics_interval=0).validate()
    with pytest.raises(ConfigError):
        Settings(model_size="XL").validate()
    with pytest.raises(ConfigError):
        Settings(batch_size=0).validate()
    with pytest.raises(ConfigError):
        Settings(batch_size=33).validate()
    with pytest.raises(ConfigError):
        Settings(crop_size=0).validate()
    with pytest.raises(ConfigError):
        Settings(loss_domain="cubic").validate()
    with pytest.raises(ConfigError):
        Settings(symlog_b=0.0).validate()
    with pytest.raises(ConfigError):
        Settings(device="tpu").validate()
    with pytest.raises(ConfigError):
        Settings(gpu=-1).validate()
    with pytest.raises(ConfigError):
        Settings(gpu="first").validate()
    with pytest.raises(ConfigError):
        Settings(gpu=True).validate()
    with pytest.raises(ConfigError):
        Settings(seed=-1).validate()
    with pytest.raises(ConfigError):
        Settings(channel_classes={"A": "unknown"}).validate()
    with pytest.raises(ConfigError):
        Settings(perceptual_weights=123).validate()


def test_settings_accepts_perceptual_loss_without_explicit_path():
    s = Settings(perceptual_loss=True, perceptual_weights="").validate()
    assert s.perceptual_loss is True


def test_settings_accepts_explicit_batch_size():
    s = Settings(batch_size=1)
    s.validate()
    assert s.batch_size == 1


def test_settings_gpu_roundtrip_and_overrides():
    s = Settings(gpu=2)
    s.validate()
    assert Settings.from_dict(s.to_dict()).gpu == 2
    assert apply_cli_overrides(Settings(), {"gpu": "0"}).gpu == 0
    assert apply_cli_overrides(Settings(gpu=1), {"gpu": "auto"}).gpu == "auto"
    with pytest.raises(ConfigError):
        apply_cli_overrides(Settings(), {"gpu": "first"})
    with pytest.raises(ConfigError):
        apply_cli_overrides(Settings(), {"gpu": "-1"})


def test_apply_cli_overrides_only_changes_given_flags():
    s = Settings()
    out = apply_cli_overrides(s, {"epochs": "20", "ema": "true", "loss_domain": "linear"})
    assert out.epochs == 20
    assert out.ema is True
    assert out.loss_domain == "linear"
    assert out.crop_size == 256


def test_apply_cli_overrides_rejects_unknown_and_bad_types():
    with pytest.raises(ConfigError):
        apply_cli_overrides(Settings(), {"paths": "x"})
    with pytest.raises(ConfigError):
        apply_cli_overrides(Settings(), {"epochs": "many"})
    with pytest.raises(ConfigError):
        apply_cli_overrides(Settings(), {"batch_size": "lots"})
    with pytest.raises(ConfigError):
        apply_cli_overrides(Settings(), {"ema": "maybe"})


def test_validate_resume_change_allows_epochs_interval_and_gpu():
    current = Settings(epochs=10, checkpoint_interval=5, seed=7, gpu=0)
    resume = Settings(epochs=20, checkpoint_interval=10, seed=7, gpu=1)
    assert validate_resume_change(current, resume, current_epoch=6) == resume
    with pytest.raises(ConfigError):
        validate_resume_change(current, resume, current_epoch=20)
    with pytest.raises(ConfigError):
        validate_resume_change(current, Settings(epochs=20, checkpoint_interval=5, seed=8), 6)
    with pytest.raises(ConfigError):
        validate_resume_change(
            current,
            Settings(epochs=20, checkpoint_interval=5, device="cpu"),
            6,
        )


def test_run_record_roundtrip_and_resume_history(tmp_path):
    record = RunRecord.create(
        dataset="shot01",
        suffix="20261226_183520",
        settings=Settings(),
        channels_in=["R", "G", "B"],
        channels_out=["R", "G", "B", "A"],
        norm_in={"R": 1.0, "G": 1.0, "B": 1.0},
        norm_out={"R": 1.0, "G": 1.0, "B": 1.0, "A": 1.0},
        versions={"exocat": "1.0.0", "torch": "2.16.0"},
        device="mps",
        view_transform="symlog_srgb",
        gpu=1,
    )
    path = tmp_path / "shot01_20261226_183520.json"
    record.save(path)
    loaded = RunRecord.load(path)
    assert loaded.dataset == "shot01"
    assert loaded.settings == Settings()
    assert loaded.gpu == 1
    assert loaded.channels_in == ["R", "G", "B"]
    assert loaded.norm_out["A"] == 1.0
    assert loaded.versions["torch"] == "2.16.0"
    assert loaded.resume_history == []

    loaded.record_resume(new_epochs=800, new_interval=100, new_gpu=2)
    loaded.save(path)
    again = RunRecord.load(path)
    assert again.settings.epochs == 800
    assert again.settings.checkpoint_interval == 100
    assert again.settings.gpu == 2
    assert len(again.resume_history) == 1
    assert again.resume_history[0]["epochs"] == {"from": 500, "to": 800}
    assert again.resume_history[0]["checkpoint_interval"] == {"from": 50, "to": 100}
    assert again.resume_history[0]["gpu"] == {"from": "auto", "to": 2}


def test_old_settings_and_records_without_gpu_default_to_auto(tmp_path):
    dataset = tmp_path / "shot01"
    dataset.mkdir()
    old_settings = Settings().to_dict()
    old_settings.pop("gpu")
    import json

    (dataset / "settings.json").write_text(json.dumps(old_settings), encoding="utf-8")
    loaded = load_dataset_settings(dataset)
    assert loaded is not None and loaded.gpu == "auto"
    record = RunRecord.create(
        dataset="shot01",
        suffix="20261226_183520",
        settings=Settings(),
        channels_in=["R", "G", "B"],
        channels_out=["R", "G", "B", "A"],
        norm_in={"R": 1.0},
        norm_out={"R": 1.0},
        versions={"exocat": "1.0.0"},
        device="cpu",
        view_transform="symlog_srgb",
    ).to_dict()
    record.pop("gpu")
    assert RunRecord.from_dict(record).gpu is None


def test_run_suffix_counter_avoids_overwrite(tmp_path):
    assert RunRecord.next_suffix(tmp_path, "20261226_183520") == "20261226_183520"
    (tmp_path / "shot01_20261226_183520.json").write_text("{}")
    assert RunRecord.next_suffix(tmp_path, "20261226_183520") == "20261226_183520_2"
    (tmp_path / "shot01_20261226_183520_2.json").write_text("{}")
    assert RunRecord.next_suffix(tmp_path, "20261226_183520") == "20261226_183520_3"


def test_dataset_settings_roundtrip_and_corrupt_fallback(tmp_path):
    assert load_dataset_settings(tmp_path) is None
    settings = Settings(epochs=12, crop_size=512, model_size="M")
    save_dataset_settings(tmp_path, settings)
    assert (tmp_path / "settings.json").is_file()
    assert load_dataset_settings(tmp_path) == settings
    (tmp_path / "settings.json").write_text("{not json", encoding="utf-8")
    assert load_dataset_settings(tmp_path) is None
    (tmp_path / "settings.json").write_text('{"unknown": 1}', encoding="utf-8")
    assert load_dataset_settings(tmp_path) is None
