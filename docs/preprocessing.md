# ChIP Preprocessing

The ChIP data processing scripts are present in `alphagenome_tf/scripts/data_processing/`.

## Scripts

| Step | Script | Purpose |
| --- | --- | --- |
| ENCODE URL manifest generation | `download_metadata.py` | Queries ENCODE for released GRCh38 fold-change-over-control BigWig files using ENCODE summary CSVs. |
| File/reference download | `download_files.py` | Downloads BigWigs, hg38 FASTA, ENCODE exclusion regions, RepeatMasker satellite regions, and Umap mappability regions. |
| BigWig to per-chromosome HDF5 | `bw_to_h5.py` | Converts ENCODE BigWigs into one HDF5 dataset per canonical chromosome at 1 bp resolution. |
| Replicate HDF5 merge | `merge_h5.py` | Averages replicate HDF5 tracks into one `merged.h5` per `(cell_type, TF)`. |
| Batch target processing | `process_targets.py` | Prepares a target manifest and batch-runs `bw_to_h5` + `merge_h5` across all `(cell_type, TF)` targets (used on a cluster) |
| Target manifest creation | `make_targets_csv.py` | Creates `targets.csv` mapping channel indices to TF/cell-type HDF5 files. |
| AlphaGenome split building | `build_training_splits.py` | Builds AlphaGenome-ready `train.h5`, `valid.h5`, and `test.h5` files. |


## Inputs

The full pipeline uses:

- `data/metadata/encode_hepg2_summary.csv`
- `data/metadata/encode_k562_summary.csv`
- ENCODE GRCh38 fold-change-over-control BigWig files, downloaded by the pipeline.
- `data/hg38.fa`, downloaded by the pipeline if absent.
- One HDF5 file per `(cell_type, TF)` track.
- `targets.csv` with `index`, `cell_type`, `TF`, and `file_path` columns.

The ENCODE summary CSVs come from the ENCODE query:

- Assay title: TF ChIP-seq.
- Target category: transcription factor.
- Organism: Homo sapiens.
- Biosample classification: cell line.
- Biosample: HepG2 or K562.
- Assembly: GRCh38.

## Pipeline

### 1. Generate ENCODE Download Metadata

```bash
python -m alphagenome_tf.scripts.data_processing.download_metadata
```

This reads `data/metadata/encode_hepg2_summary.csv` and `data/metadata/encode_k562_summary.csv`, then writes:

- `data/metadata/encode_hepg2_urls.csv`
- `data/metadata/encode_k562_urls.csv`

### 2. Download BigWigs and Reference Data

```bash
python -m alphagenome_tf.scripts.data_processing.download_files
```

This downloads:

- TF ChIP-seq BigWigs into `data/{cell_type}/{TF}/`.
- `data/hg38.fa.gz`, then decompresses it to `data/hg38.fa`.
- ENCODE exclusion regions.
- RepeatMasker satellite-region source data.
- Umap mappability regions.

### 3. Convert BigWigs to Per-Chromosome HDF5

Run the converter for each downloaded BigWig:

```bash
python -m alphagenome_tf.scripts.data_processing.bw_to_h5 \
  --bw-file data/hepg2/ADNP/ENCFF000AAA.bigWig \
  --h5-file tmp_h5/ADNP/ENCFF000AAA.h5 \
  --clip-zero
```

The output format is one `float16` HDF5 dataset per canonical chromosome, compressed with gzip and shuffle. Missing BigWig values are replaced with zero unless `--interp-nan` is used.

### 4. Merge Replicate HDF5 Tracks Per Target

Merge multiple converted HDF5 files for the same TF/cell type:

```bash
python -m alphagenome_tf.scripts.data_processing.merge_h5 \
  data/hepg2/ADNP/merged.h5 \
  tmp_h5/ADNP/ENCFF000AAA.h5 tmp_h5/ADNP/ENCFF000BBB.h5 \
  -z
```

If a target only has one converted HDF5 file, the script copies it to `merged.h5` rather than averaging.

### 5. Create `targets.csv`

To discover targets in the HepG2/K562 layout, run:

```bash
python -m alphagenome_tf.scripts.data_processing.make_targets_csv \
  --data-dir data \
  --out-file data/targets.csv \
  --cell-types hepg2 k562
```

The script expects:

```text
data/
  hepg2/
    ADNP/
      merged.h5
    AFF4/
      merged.h5
  k562/
    CTCF/
      merged.h5
```

It writes `index`, `cell_type`, `TF`, and `file_path` columns by iterating cell types in the requested order and sorting TF directories alphabetically within each cell type.

### 6. Build AlphaGenome Training Splits

```bash
python -m alphagenome_tf.scripts.data_processing.build_training_splits \
  --targets-csv data/targets.csv \
  --fasta-path data/hg38.fa \
  --output-dir data/ \
  --fold 3 \
  --window-size 1048576 \
  --target-bin-size 128 \
  --target-pooling mean
```

This script:

- Loads `targets.csv` and sorts rows by `index`.
- Loads train/valid/test intervals from `alphagenome_ft.finetune.data.prepare_intervals_from_fold`.
- Extracts fixed-width sequence windows from hg38.
- Encodes bases as integer indices: A=0, C=1, G=2, T=3, other/N=4.
- Reads each target signal over each interval from the HDF5 files.
- Pools 1 bp signal into 128 bp bins using `mean`, `sum`, or `max` pooling.
- Writes `train.h5`, `valid.h5`, and `test.h5`.

Each HDF5 contains:

| Dataset | Shape | Description |
| --- | --- | --- |
| `sequence` | `(num_samples, window_size)` | Integer-encoded DNA sequence. |
| `targets` | `(num_samples, target_len, num_targets)` | Pooled ChIP signal. |
| `chrom` | `(num_samples,)` | Interval chromosome. |
| `start` | `(num_samples,)` | Interval start coordinate. |
| `end` | `(num_samples,)` | Interval end coordinate. |

Important attributes include `split`, `num_seqs`, `seq_len`, `target_len`, `target_bin_size`, `target_pooling`, `num_targets`, `track_labels`, `channel_indices`, `source_paths`, `fasta_path`, and `targets_csv`.

### 7. Train AlphaGenome-TF

```bash
python -m alphagenome_tf.scripts.train_heads_only \
  --data_dir data/ \
  --targets data/targets.csv \
  --checkpoint_dir checkpoints/heads_only \
  --batch_size 2
```

The training data module expects `train.h5`, `valid.h5` and `test.h5` in `--data_dir`.
