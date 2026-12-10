"""Unit tests for bw_to_h5 and make_targets_csv preprocessing scripts."""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyBigWig
import pytest

from alphagenome_tf.scripts.data_processing.bw_to_h5 import bw_to_h5
from alphagenome_tf.scripts.data_processing.make_targets_csv import discover_targets_csv


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def synthetic_bw(tmp_path: Path) -> Path:
    """Minimal BigWig: two canonical chroms and one non-canonical (chrM).

    chr1: positions 0–99 = 2.0, positions 100–199 uncovered (NaN), 200–299 = -1.0
    chr2: positions 0–99 = 5.0
    chrM: positions 0–49 = 9.0  (non-canonical, should be dropped)
    """
    path = tmp_path / "test.bw"
    bw = pyBigWig.open(str(path), "w")
    bw.addHeader([("chr1", 300), ("chr2", 150), ("chrM", 50)])
    bw.addEntries(
        chroms=["chr1", "chr1", "chr2", "chrM"],
        starts=[0, 200, 0, 0],
        ends=[100, 300, 100, 50],
        values=[2.0, -1.0, 5.0, 9.0],
    )
    bw.close()
    return path


# ---------------------------------------------------------------------------
# bw_to_h5 tests
# ---------------------------------------------------------------------------


def test_canonical_chroms_only(synthetic_bw: Path, tmp_path: Path) -> None:
    out = tmp_path / "out.h5"
    bw_to_h5(str(synthetic_bw), str(out))
    with h5py.File(out, "r") as f:
        assert "chr1" in f
        assert "chr2" in f
        assert "chrM" not in f, "chrM is not canonical and should be excluded"


def test_output_dtype_and_shape(synthetic_bw: Path, tmp_path: Path) -> None:
    out = tmp_path / "out.h5"
    bw_to_h5(str(synthetic_bw), str(out))
    with h5py.File(out, "r") as f:
        assert f["chr1"].dtype == np.float16
        assert f["chr1"].shape == (300,)
        assert f["chr2"].shape == (150,)


def test_nan_replaced_with_zero(synthetic_bw: Path, tmp_path: Path) -> None:
    out = tmp_path / "out.h5"
    bw_to_h5(str(synthetic_bw), str(out))
    with h5py.File(out, "r") as f:
        arr = f["chr1"][:]
    assert not np.any(np.isnan(arr))


def test_clip_zero_removes_negatives(synthetic_bw: Path, tmp_path: Path) -> None:
    out = tmp_path / "out.h5"
    bw_to_h5(str(synthetic_bw), str(out), clip_zero=True)
    with h5py.File(out, "r") as f:
        arr = f["chr1"][:]
    assert np.all(arr >= 0), "clip_zero should remove negative values"


def test_without_clip_zero_preserves_negatives(
    synthetic_bw: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out.h5"
    bw_to_h5(str(synthetic_bw), str(out), clip_zero=False)
    with h5py.File(out, "r") as f:
        arr = f["chr1"][:]
    assert np.any(arr < 0), "negatives should be preserved without clip_zero"


# ---------------------------------------------------------------------------
# make_targets_csv tests
# ---------------------------------------------------------------------------


def test_discover_targets_csv_finds_merged_h5_files(tmp_path: Path) -> None:
    hepg2_adnp = tmp_path / "hepg2" / "ADNP"
    hepg2_aff4 = tmp_path / "hepg2" / "AFF4"
    k562_ctcf = tmp_path / "k562" / "CTCF"
    for target_dir in (hepg2_adnp, hepg2_aff4, k562_ctcf):
        target_dir.mkdir(parents=True)
        with h5py.File(target_dir / "merged.h5", "w") as handle:
            handle.create_dataset("chr1", data=np.zeros(10, dtype=np.float16))

    out = tmp_path / "targets.csv"
    discover_targets_csv(
        data_dir=tmp_path,
        output=out,
        cell_types=["hepg2", "k562"],
    )
    df = pd.read_csv(out)

    assert list(df.columns) == ["index", "cell_type", "TF", "file_path"]
    assert list(df["index"]) == [0, 1, 2]
    assert list(df["cell_type"]) == ["hepg2", "hepg2", "k562"]
    assert list(df["TF"]) == ["ADNP", "AFF4", "CTCF"]
    assert all(Path(path).name == "merged.h5" for path in df["file_path"])


def test_discover_targets_csv_missing_cell_type_warns_and_skips(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "targets.csv"
    with pytest.raises(ValueError):
        discover_targets_csv(
            data_dir=tmp_path,
            output=out,
            cell_types=["hepg2"],
        )
    assert "does not exist, skipping" in capsys.readouterr().out
