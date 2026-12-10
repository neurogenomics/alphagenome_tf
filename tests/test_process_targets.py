import csv
from pathlib import Path

from alphagenome_tf.scripts.data_processing import process_targets


def _write_urls(path: Path, rows: list[tuple[str, str]]) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  with path.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=["target", "download_url"])
    writer.writeheader()
    for target, url in rows:
      writer.writerow({"target": target, "download_url": url})


def test_prepare_manifest_is_sorted_and_deduplicated(tmp_path):
  metadata_dir = tmp_path / "metadata"
  _write_urls(
      metadata_dir / "encode_hepg2_urls.csv",
      [("B", "https://example/B1.bigWig"), ("A", "https://example/A.bigWig")],
  )
  _write_urls(
      metadata_dir / "encode_k562_urls.csv",
      [("B", "https://example/B1.bigWig"), ("B", "https://example/B2.bigWig")],
  )
  output = tmp_path / "targets.tsv"

  count = process_targets.prepare_manifest(metadata_dir, output)

  assert count == 3
  assert output.read_text().splitlines() == ["hepg2\tA", "hepg2\tB", "k562\tB"]


def test_process_single_target_cleans_intermediates(tmp_path, monkeypatch):
  workdir = tmp_path / "work"
  metadata_dir = workdir / "data" / "metadata"
  _write_urls(
      metadata_dir / "encode_hepg2_urls.csv",
      [("A", "https://example/A.bigWig")],
  )
  task_manifest = workdir / "targets.tsv"
  task_manifest.write_text("hepg2\tA\n")
  bigwig = workdir / "data" / "hepg2" / "A" / "A.bigWig"
  bigwig.parent.mkdir(parents=True)
  bigwig.write_bytes(b"bigwig")

  def fake_bw_to_h5(bw_path, h5_path, *, clip_zero):
    assert Path(bw_path) == bigwig
    assert clip_zero is True
    Path(h5_path).write_bytes(b"hdf5")

  monkeypatch.setattr(process_targets, "bw_to_h5", fake_bw_to_h5)

  merged = process_targets.process_target(
      task_manifest=task_manifest,
      task_index=1,
      workdir=workdir,
  )

  assert merged.read_bytes() == b"hdf5"
  assert not bigwig.exists()
  assert not (workdir / "converted_h5" / "hepg2" / "A").exists()


def test_process_replicates_calls_merge_and_keeps_bigwigs(tmp_path, monkeypatch):
  workdir = tmp_path / "work"
  metadata_dir = workdir / "data" / "metadata"
  _write_urls(
      metadata_dir / "encode_k562_urls.csv",
      [
          ("B", "https://example/B1.bigWig"),
          ("B", "https://example/B2.bigWig"),
      ],
  )
  task_manifest = workdir / "targets.tsv"
  task_manifest.write_text("k562\tB\n")
  bigwigs = [
      workdir / "data" / "k562" / "B" / "B1.bigWig",
      workdir / "data" / "k562" / "B" / "B2.bigWig",
  ]
  bigwigs[0].parent.mkdir(parents=True)
  for bigwig in bigwigs:
    bigwig.write_bytes(b"bigwig")

  def fake_bw_to_h5(_bw_path, h5_path, *, clip_zero):
    assert clip_zero is True
    Path(h5_path).write_bytes(b"hdf5")

  def fake_run(command, *, check):
    assert check is True
    assert command[2:4] == [
        "-m",
        "alphagenome_tf.scripts.data_processing.merge_h5",
    ]
    Path(command[4]).write_bytes(b"merged")

  monkeypatch.setattr(process_targets, "bw_to_h5", fake_bw_to_h5)
  monkeypatch.setattr(process_targets.subprocess, "run", fake_run)

  merged = process_targets.process_target(
      task_manifest=task_manifest,
      task_index=1,
      workdir=workdir,
      keep_bigwigs=True,
  )

  assert merged.read_bytes() == b"merged"
  assert all(path.exists() for path in bigwigs)
