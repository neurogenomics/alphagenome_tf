# Variant Scoring and Interpretation

## 1. Variant Effect Scoring (`score_snps`)

Score SNPs and indels in a VCF across all 901 HepG2/K562 TF tracks at 128 bp
resolution:

```bash
python -m alphagenome_tf.scripts.score_snps \
  --checkpoint_dir assets/alphagenome_tf/best \
  --output_dir results/vep_scores \
  --targets_csv data/targets.csv \
  --vcf variants.vcf.gz \
  --fasta data/hg38.fa \
```

Notes:
- SNPs and indels use AlphaGenome-style fixed-length REF/ALT sequence extraction.
- Output HDF5 stores `centre_mask_lfc` (local 4-bin variant-centred log2 fold-change) and sparse per-peak LFC scores.
- When splitting large VCFs across jobs on a cluster, merge shards with:

```bash
python -m alphagenome_tf.scripts.concatenate_scores \
  results/vep_scores/shard_*.h5 \
  --output results/vep_scores/merged.h5
```

## 2. First-Order In Silico Mutagenesis (`first_order_ism`)

Run local first-order ISM across selected TFs and cell types (reference,
alternate, or both backgrounds):

```bash
python -m alphagenome_tf.scripts.first_order_ism \
  --checkpoint_dir assets/alphagenome_tf/best \
  --variant chr2:193792041:A:C \
  --cell_type hepg2 \
  --tf FOXA2 \
  --allele both
```

Writes a CSV with substitution effects and `.npz` arrays
(`one_hot`, `contributions`, `positions`) for motif matching.
The `--allele both` flag is the default and runs comparative
ISM similar to the AlphaGenome paper.

## 3. End-to-End Variant Interpretation (`interpret_variant`)

Install the motif extras (`pip install -e '.[motif]'`), then rank affected
tracks, run comparative REF/ALT ISM, and match JASPAR motifs via FIMO + TF-MINDI:

```bash
python -m alphagenome_tf.scripts.interpret_variant \
  --checkpoint_dir assets/alphagenome_tf/best \
  --variant chr1:109274968:G:T \
  --cell_type hepg2
```

## 4. Personal Haplotype Background Interpretation (`interpret_variant_background`)

Compare the same focal edit on hg38 and a coordinate-aligned personal haplotype
FASTA (as in Figure 5E–F).

### Build a personal FASTA

The [FASTA builder](../alphagenome_tf/scripts/make_personal_fasta.sh) requires
`bcftools`, `samtools`, an hg38 reference FASTA (see
[preprocessing](preprocessing.md)), and one or more local phased VCFs from the
[IGSR high-coverage 1000 Genomes release](https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000G_2504_high_coverage/working/20220422_3202_phased_SNV_INDEL_SV/).
For the `HG02465` case study, only the chr16 VCF is needed. Run from the repo root:

```bash
VCF=1kGP_high_coverage_Illumina.chr16.filtered.SNV_INDEL_SV_phased_panel.vcf.gz
curl -fLO "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000G_2504_high_coverage/working/20220422_3202_phased_SNV_INDEL_SV/$VCF"
bash alphagenome_tf/scripts/make_personal_fasta.sh \
  HG02465 data/hg38.fa data/1000G/HG02465 "$VCF"
```

The script writes `HG02465.h1.fa` and `HG02465.h2.fa` and their `.fai` indexes.
It only applies biallelic SNPs so that coordinates remain aligned to hg38.

### Interpret a variant on haplotype 1

```bash
python -m alphagenome_tf.scripts.interpret_variant_background \
  --checkpoint_dir assets/alphagenome_tf/best \
  --variant chr16:86607416:G:A \
  --personal_fasta data/1000G/HG02465/HG02465.h1.fa \
  --tf NFE2 \
  --cell_type K562
```

The personal-background label defaults to the FASTA filename without its
extension (`HG02465.h1` in this example). Use `--background_label` to override
the name used in output paths and plots.
