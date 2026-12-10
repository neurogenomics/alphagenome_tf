from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("alphagenome_research")
pytest.importorskip("alphagenome_ft")

from alphagenome_tf.finetune import custom_model_local as cml


class _FakeCheckpointer:
    def __init__(self, restore_value=None) -> None:
        self._restore_value = restore_value

    def save(self, checkpoint_path, payload) -> None:
        del payload
        Path(checkpoint_path).mkdir(parents=True, exist_ok=True)

    def restore(self, checkpoint_path):
        del checkpoint_path
        return self._restore_value

    def wait_until_finished(self) -> None:
        return None


class _DummyReloadedModel:
    def __init__(self) -> None:
        self._params = {}
        self._state = {}
        self._device_context = SimpleNamespace(_device="cpu")

    def count_parameters(self) -> int:
        return 0


def test_infer_transformer_output_only_for_old_chip_tf_checkpoint() -> None:
    config = {
        "custom_heads": ["chip_head"],
        "head_configs": {
            "chip_head": {
                "source": "predefined",
                "resolutions": [128],
            }
        },
        "save_full_model": False,
        "save_minimal_model": False,
    }

    assert cml._infer_transformer_output_only_from_checkpoint_config(config) is True


def test_save_checkpoint_persists_transformer_output_only_flag(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(cml.ocp, "StandardCheckpointer", lambda: _FakeCheckpointer())

    model = cml.CustomAlphaGenomeModel.__new__(cml.CustomAlphaGenomeModel)
    model._custom_heads = ["chip_head"]
    model._head_configs = {}
    model._params = {}
    model._state = {}
    model._use_encoder_output = False
    model._use_transformer_output_only = True

    checkpoint_dir = tmp_path / "best"
    cml.CustomAlphaGenomeModel.save_checkpoint(model, checkpoint_dir)

    config = json.loads((checkpoint_dir / "config.json").read_text())
    assert config["use_transformer_output_only"] is True
    assert config["use_encoder_output"] is False


def test_load_checkpoint_restores_transformer_output_only_for_heads_only_checkpoint(
    tmp_path: Path, monkeypatch
) -> None:
    checkpoint_dir = tmp_path / "best"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "checkpoint").mkdir()
    (checkpoint_dir / "config.json").write_text(
        json.dumps(
            {
                "custom_heads": ["chip_head"],
                "head_configs": {
                    "chip_head": {
                        "source": "predefined",
                        "resolutions": [128],
                        "type": "GENOME_TRACKS",
                        "name": "chip_head",
                        "output_type": "CHIP_TF",
                    }
                },
                "save_full_model": False,
                "save_minimal_model": False,
                "use_encoder_output": False,
            }
        )
    )

    monkeypatch.setattr(
        cml, "create_model_with_heads", lambda *args, **kwargs: _DummyReloadedModel()
    )
    monkeypatch.setattr(cml.jax, "device_put", lambda x, device: x)
    monkeypatch.setattr(
        cml.ocp, "StandardCheckpointer", lambda: _FakeCheckpointer(({}, {}))
    )
    monkeypatch.setattr(
        cml.custom_heads_module, "is_head_registered", lambda name: True
    )
    monkeypatch.setattr(
        cml.custom_heads_module, "get_registered_head_config", lambda name: object()
    )

    captured: dict[str, object] = {}

    def _fake_create_model_with_heads(*args, **kwargs):
        captured.update(kwargs)
        return _DummyReloadedModel()

    monkeypatch.setattr(cml, "create_model_with_heads", _fake_create_model_with_heads)

    monkeypatch.chdir(tmp_path)
    model = cml.load_checkpoint("best", base_checkpoint_path="assets/all_folds")

    assert Path(captured["checkpoint_path"]) == tmp_path / "assets" / "all_folds"
    assert captured["use_transformer_output_only"] is True
    assert captured["use_encoder_output"] is False
    assert model._use_transformer_output_only is True


def test_explicit_false_encoder_mode_is_not_overridden_by_flat_head_keys(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    checkpoint_dir = tmp_path / "best"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "checkpoint").mkdir()
    (checkpoint_dir / "config.json").write_text(
        json.dumps({
            "custom_heads": ["chip_head"],
            "head_configs": {
                "chip_head": {
                    "source": "predefined",
                    "resolutions": [128],
                    "type": "GENOME_TRACKS",
                    "name": "chip_head",
                    "output_type": "CHIP_TF",
                }
            },
            "save_full_model": False,
            "save_minimal_model": False,
            "use_encoder_output": False,
            "use_transformer_output_only": True,
        })
    )

    captured: dict[str, object] = {}

    def _fake_create_model_with_heads(*args, **kwargs):
        captured.update(kwargs)
        return _DummyReloadedModel()

    monkeypatch.setattr(cml, "create_model_with_heads", _fake_create_model_with_heads)
    monkeypatch.setattr(cml.jax, "device_put", lambda x, device: x)
    monkeypatch.setattr(
        cml.ocp,
        "StandardCheckpointer",
        lambda: _FakeCheckpointer(({"head/chip_head/weight": 1}, {})),
    )
    monkeypatch.setattr(
        cml.custom_heads_module, "is_head_registered", lambda name: True
    )
    monkeypatch.setattr(
        cml.custom_heads_module, "get_registered_head_config", lambda name: object()
    )

    model = cml.load_checkpoint(
        checkpoint_dir, use_transformer_output_only=False
    )

    assert captured["use_encoder_output"] is False
    assert captured["use_transformer_output_only"] is False
    assert model._use_transformer_output_only is False
    assert "Inferred use_encoder_output=True" not in capsys.readouterr().out
