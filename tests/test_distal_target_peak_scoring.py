"""Target-peak scoring tests, without model weights or a GPU."""

import csv
import json
import sys
from contextlib import nullcontext
from enum import Enum, auto
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from figures.fig4 import run_fig4_score_peaks as module
from alphagenome_tf import vep
from alphagenome_tf.vep import base_atac


@pytest.fixture
def research_model(monkeypatch):
    """Stub the research API so adapter tests need neither weights nor its deps."""
    class Organism(Enum):
        HOMO_SAPIENS = auto()

    class OutputType(Enum):
        ATAC = auto()

    class ModelVersion(Enum):
        ALL_FOLDS = auto()

    package = ModuleType("alphagenome_research")
    model_package = ModuleType("alphagenome_research.model")
    dna_model = ModuleType("alphagenome_research.model.dna_model")
    dna_model.Organism = Organism
    dna_model.OutputType = OutputType
    dna_model.ModelVersion = ModelVersion
    dna_model.convert_to_organism_index = lambda _: 0
    dna_model.create_from_kaggle = lambda *a, **kw: None
    dna_model.create = lambda *a, **kw: None
    model_package.dna_model = dna_model
    package.model = model_package
    monkeypatch.setitem(sys.modules, "alphagenome_research", package)
    monkeypatch.setitem(sys.modules, "alphagenome_research.model", model_package)
    monkeypatch.setitem(sys.modules, "alphagenome_research.model.dna_model", dna_model)
    return dna_model


def test_exact_base_sums_and_boundaries():
    ref = np.array([[100, 1, 2, 3, 100]], dtype=np.float32)
    alt = np.array([[0, 3, 4, 5, 0]], dtype=np.float32)
    score = module.score_peak_lfc(
        ref, alt, output_start=100, peak_start=101, peak_end=104, resolution=1
    )
    np.testing.assert_allclose(score, [np.log2(13) - np.log2(7)])
    reverse = module.score_peak_lfc(
        alt, ref, output_start=100, peak_start=101, peak_end=104, resolution=1
    )
    np.testing.assert_allclose(reverse, -score)
    with pytest.raises(ValueError, match="outside output"):
        module.score_peak_lfc(
            ref, alt, output_start=100, peak_start=99, peak_end=101, resolution=1
        )


@pytest.mark.parametrize("source", ["base-atac", "finetuned"])
def test_run_target_filtering_reuse_and_centre_output(monkeypatch, tmp_path, source):
    import pysam

    pairs_path = tmp_path / "pairs.csv"
    with pairs_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["variant_id", "peak_id", "peak_chr", "peak_start",
                         "peak_end", "proximity_class"])
        for index, proximity in enumerate(("local_overlap", "proximal", "distal")):
            writer.writerow(["chr1:65:A:G", str(index), "chr1", 2, 4, proximity])
    args = module.build_parser().parse_args([
        "--model-source", source, "--pairs-csv", str(pairs_path),
        "--output-dir", str(tmp_path / "scores"), "--seq-length", "128",
        "--checkpoint-dir", str(tmp_path / "checkpoint"),
    ])
    snp = SimpleNamespace(chrom="chr1", pos=65, ref_allele="A", alt_allele="G")
    calls = []

    def predict(sequences):
        calls.append(sequences)
        return np.full((1, 1, 128), 1 if len(calls) == 1 else 2, dtype=np.float32)

    predictor = SimpleNamespace(
        model_resolution=1 if source == "base-atac" else 128, model_crop=0,
        targets=pd.DataFrame({"ontology_curie": [base_atac.HEPG2]}),
        predict_with_rc=predict,
    )
    monkeypatch.setattr(pysam, "FastaFile", lambda _: nullcontext(object()))
    monkeypatch.setattr(vep, "parse_vcf", lambda *a, **kw: [snp])
    monkeypatch.setattr(vep, "prepare_sequences", lambda *a, **kw: (
        np.zeros((128, 4)), np.zeros((128, 4)), 0
    ))
    monkeypatch.setattr(base_atac, "load_base_atac_predictor", lambda *a: predictor)
    monkeypatch.setattr(vep, "load_predictor_from_checkpoint", lambda *a, **kw: predictor)
    monkeypatch.setattr(vep, "load_targets", lambda *a: predictor.targets)

    def centre(*a, **kw):
        if source == "base-atac":
            pytest.fail("ATAC mode must not calculate centre scores")
        return np.ones((1, 1, 1)), np.full((1, 1, 1), 2), np.array([[0.5]])

    monkeypatch.setattr(vep, "predict_centre_lfc_batch", centre)
    module.run(args)
    peak_path, = args.output_dir.glob("*target_peak_lfc.csv")
    with peak_path.open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == (2 if source == "base-atac" else 3)
    centre_paths = list(args.output_dir.glob("*variant_centre_lfc.csv"))
    assert len(centre_paths) == (0 if source == "base-atac" else 1)
    if source == "base-atac":
        assert len(calls) == 2  # One REF/ALT prediction pair for both peaks.
        assert {row["proximity_class"] for row in rows} == {"proximal", "distal"}
        np.testing.assert_allclose(float(rows[0]["track_0"]), np.log2(5 / 3))
        metadata_path, = args.output_dir.glob("*score_metadata.json")
        metadata = json.loads(metadata_path.read_text())
        assert metadata["resolution_bp"] == 1
        assert metadata["centre_mask_bins"] is None
    with pytest.raises(FileExistsError):
        module.run(args)


def test_mode_validation():
    args = module.build_parser().parse_args([])
    with pytest.raises(ValueError, match="checkpoint-dir"):
        module.run(args)
    args.model_source = "base-atac"
    args.proximity_class = "local_overlap"
    with pytest.raises(ValueError, match="proximal/distal"):
        module.run(args)


@pytest.mark.parametrize("matches", [0, 1, 2])
def test_local_predictor_channel_selection_and_rc(matches, research_model):
    import jax
    import jax.numpy as jnp
    dna_model = research_model

    output_type = dna_model.OutputType.ATAC
    tracks = pd.DataFrame({
        "ontology_curie": ["other", *([base_atac.HEPG2] * matches), base_atac.HEPG2],
        "name": ["other", *(["HepG2"] * matches), "padding"],
    }, index=np.arange(matches + 2) + 10)
    metadata = SimpleNamespace(
        get=lambda _: tracks,
        padding={output_type: np.array([False] * (matches + 1) + [True])},
        strand_reindexing={},
    )
    device = jax.devices("cpu")[0]

    class Context:
        _device = device

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    def predict(params, state, sequences, organisms, **kwargs):
        assert kwargs["requested_outputs"] == (output_type,)
        signal = sequences[:, :, 0]  # A signal becomes T signal after RC alignment.
        return {output_type: jnp.stack([signal * (i + 1) for i in range(len(tracks))], axis=-1)}

    model = SimpleNamespace(
        _metadata={dna_model.Organism.HOMO_SAPIENS: metadata},
        _params={}, _state={}, _device_context=Context(), _predict=predict,
    )
    if matches != 1:
        with pytest.raises(ValueError, match=f"found {matches}"):
            base_atac.BaseAtacPredictor(model)
        return
    predictor = base_atac.BaseAtacPredictor(model)
    assert predictor.targets["track_index"].tolist() == [1]
    # Distinct A/C/T bases detect both RC channel and position alignment errors.
    sequence = np.eye(4, dtype=np.float32)[[0, 1, 3]][None, :, :]
    np.testing.assert_array_equal(predictor.predict_with_rc(sequence), [[[1, 0, 1]]])


def test_base_loader_uses_all_folds_enum(monkeypatch, research_model):
    dna_model = research_model

    calls = []
    monkeypatch.setattr(base_atac, "prediction_only_organism_settings", lambda: {})
    monkeypatch.setattr(dna_model, "create_from_kaggle", lambda version, **kw: calls.append(version))
    monkeypatch.setattr(base_atac, "BaseAtacPredictor", lambda model: model)
    base_atac.load_base_atac_predictor(None, "all_folds")
    assert calls == [dna_model.ModelVersion.ALL_FOLDS]
