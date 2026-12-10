from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("alphagenome_research")
pytest.importorskip("alphagenome_ft")

from alphagenome.models import dna_model as ag_dna_model

from alphagenome_tf.vep import inference


def test_prediction_only_organism_settings_disable_external_resources() -> None:
    settings = inference.prediction_only_organism_settings()

    for organism_settings in settings.values():
        assert organism_settings.fasta_path is None
        assert organism_settings.gtf_feather_path is None
        assert organism_settings.pas_feather_path is None
        assert organism_settings.splice_site_starts_feather_path is None
        assert organism_settings.splice_site_ends_feather_path is None
        if hasattr(organism_settings, "calibration_path"):
            assert organism_settings.calibration_path is None


def test_load_predictor_uses_prediction_only_settings_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sentinel_settings = {"prediction_only": object()}
    captured: dict[str, object] = {}

    def _fake_load_checkpoint(*args, **kwargs):
        del args
        captured.update(kwargs)
        return SimpleNamespace(
            _metadata={
                ag_dna_model.Organism.HOMO_SAPIENS: SimpleNamespace(
                    strand_reindexing={}
                )
            }
        )

    monkeypatch.setattr(
        inference,
        "prediction_only_organism_settings",
        lambda: sentinel_settings,
    )

    from alphagenome_tf import finetune
    from alphagenome_tf.finetune import custom_model_local
    from alphagenome_tf.finetune import train

    monkeypatch.setattr(
        finetune,
        "prepare_head_specs_from_targets_csv",
        lambda **kwargs: [kwargs],
    )
    monkeypatch.setattr(train, "register_predefined_heads", lambda specs: None)
    monkeypatch.setattr(custom_model_local, "load_checkpoint", _fake_load_checkpoint)

    inference.load_predictor_from_checkpoint(
        tmp_path,
        targets_csv=tmp_path / "targets.csv",
        head_name="chip_head",
        seq_length=2048,
    )

    assert captured["organism_settings"] is sentinel_settings
