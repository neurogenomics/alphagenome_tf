"""Variant parsing and sequence preparation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
import warnings

import numpy as np

if TYPE_CHECKING:
    import pysam


_BASE_LOOKUP = np.full((256,), 4, dtype=np.uint8)
_BASE_LOOKUP[ord("A")] = 0
_BASE_LOOKUP[ord("C")] = 1
_BASE_LOOKUP[ord("G")] = 2
_BASE_LOOKUP[ord("T")] = 3
_BASE_LOOKUP[ord("N")] = 4

_ONE_HOT_LOOKUP = np.zeros((5, 4), dtype=np.float32)
_ONE_HOT_LOOKUP[0, 0] = 1.0
_ONE_HOT_LOOKUP[1, 1] = 1.0
_ONE_HOT_LOOKUP[2, 2] = 1.0
_ONE_HOT_LOOKUP[3, 3] = 1.0


@dataclass(frozen=True)
class SNP:
    """Simple VCF variant container."""

    chrom: str
    pos: int
    snp_id: str
    ref_allele: str
    alt_allele: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "ref_allele", self.ref_allele.upper())
        object.__setattr__(self, "alt_allele", self.alt_allele.upper())

    def is_indel(self) -> bool:
        return len(self.ref_allele) != len(self.alt_allele)

    def indel_size(self) -> int:
        return len(self.alt_allele) - len(self.ref_allele)


@dataclass(frozen=True)
class BackgroundSequences:
    """Observed background and matched focal REF/ALT sequence states."""

    observed: np.ndarray
    ref: np.ndarray
    alt: np.ndarray
    seq_start: int
    observed_focal_allele: str


def parse_vcf(
    vcf_file: Path,
    *,
    start_idx: int = 0,
    stop_idx: int | None = None,
) -> list[SNP]:
    """Parse a VCF slice into simple SNP records."""
    import pysam

    snps: list[SNP] = []
    current_idx = 0

    with pysam.VariantFile(str(vcf_file)) as vcf:
        for record in vcf:
            if current_idx < start_idx:
                current_idx += 1
                continue
            if stop_idx is not None and current_idx >= stop_idx:
                break

            if not record.alts:
                current_idx += 1
                continue

            alt_allele = record.alts[0]
            snps.append(
                SNP(
                    chrom=str(record.chrom),
                    pos=int(record.pos),
                    snp_id=record.id or f"{record.chrom}_{record.pos}",
                    ref_allele=str(record.ref),
                    alt_allele=str(alt_allele),
                )
            )
            current_idx += 1

    return snps


def extract_sequence(
    genome: "pysam.FastaFile", chrom: str, start: int, end: int
) -> str:
    """Extract a sequence with N-padding past chromosome boundaries."""
    chrom_len = genome.get_reference_length(chrom)
    seq_len = end - start

    if seq_len <= 0:
        return ""

    if end <= 0 or start >= chrom_len:
        return "N" * seq_len

    left_pad = ""
    right_pad = ""
    if start < 0:
        left_pad = "N" * (-start)
        start = 0
    if end > chrom_len:
        right_pad = "N" * (end - chrom_len)
        end = chrom_len

    seq = genome.fetch(chrom, start, end).upper()
    extracted = left_pad + seq + right_pad
    if len(extracted) < seq_len:
        extracted = extracted + ("N" * (seq_len - len(extracted)))
    return extracted[:seq_len]


def encode_sequence(seq: str) -> np.ndarray:
    """One-hot encode an A/C/G/T/N sequence to [seq_len, 4]."""
    seq_bytes = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    return _ONE_HOT_LOOKUP[_BASE_LOOKUP[seq_bytes]]


def reverse_complement(sequence: str) -> str:
    """Reverse complement a DNA sequence string."""
    return sequence.translate(str.maketrans("ACGTN", "TGCAN"))[::-1]


class PysamFastaExtractor:
    """Minimal extractor compatible with AlphaGenome Research helpers."""

    def __init__(self, genome: "pysam.FastaFile") -> None:
        self._genome = genome

    def extract(self, interval: Any) -> str:
        sequence = extract_sequence(
            self._genome,
            chrom=interval.chromosome,
            start=interval.start,
            end=interval.end,
        )
        if getattr(interval, "negative_strand", False):
            return reverse_complement(sequence)
        return sequence


def _prepare_sequences_fallback(
    snp: SNP,
    genome: "pysam.FastaFile",
    *,
    seq_length: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Fallback ref/alt extraction that pads across contig boundaries."""
    seq_start = snp.pos - 1 - seq_length // 2
    seq_end = seq_start + seq_length

    ref_seq = extract_sequence(genome, snp.chrom, seq_start, seq_end)
    ref_prefix = ref_seq[: max(snp.pos - 1 - seq_start, 0)]
    ref_suffix = ref_seq[max(snp.pos - 1 - seq_start + len(snp.ref_allele), 0) :]
    ref_seq = (ref_prefix + snp.ref_allele + ref_suffix)[:seq_length]

    if len(ref_seq) < seq_length:
        ref_seq = ref_seq + ("N" * (seq_length - len(ref_seq)))

    alt_prefix = ref_seq[: max(snp.pos - 1 - seq_start, 0)]
    alt_suffix = ref_seq[max(snp.pos - 1 - seq_start + len(snp.ref_allele), 0) :]
    alt_seq = (alt_prefix + snp.alt_allele + alt_suffix)[:seq_length]
    if len(alt_seq) < seq_length:
        alt_seq = alt_seq + ("N" * (seq_length - len(alt_seq)))

    return encode_sequence(ref_seq), encode_sequence(alt_seq), seq_start


def _is_coordinate_error(error: ValueError) -> bool:
    message = str(error).lower()
    return "invalid coordinates" in message or "start" in message and "stop" in message


def prepare_sequences(
    snp: SNP,
    genome: "pysam.FastaFile",
    *,
    seq_length: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Prepare fixed-length reference and alternate one-hot sequences."""
    seq_start = snp.pos - 1 - seq_length // 2
    seq_end = seq_start + seq_length
    from alphagenome.data import genome as ag_genome
    from alphagenome_research.io import genome as genome_io

    interval = ag_genome.Interval(snp.chrom, seq_start, seq_end)
    variant = ag_genome.Variant(
        snp.chrom,
        snp.pos,
        snp.ref_allele,
        snp.alt_allele,
        name=snp.snp_id,
    )
    try:
        ref_seq, alt_seq = genome_io.extract_variant_sequences(
            interval,
            variant,
            PysamFastaExtractor(genome),
        )
        ref_1hot = encode_sequence(ref_seq)
        alt_1hot = encode_sequence(alt_seq)
    except ValueError as error:
        if not _is_coordinate_error(error):
            raise
        warnings.warn(
            (
                "Falling back to padded sequence extraction for variant "
                f"{snp.snp_id} at {snp.chrom}:{snp.pos} after coordinate error: {error}"
            ),
            RuntimeWarning,
            stacklevel=2,
        )
        ref_1hot, alt_1hot, _ = _prepare_sequences_fallback(
            snp,
            genome,
            seq_length=seq_length,
        )

    return (
        ref_1hot.astype(np.float32, copy=False),
        alt_1hot.astype(np.float32, copy=False),
        seq_start,
    )


def prepare_background_sequences(
    snp: SNP,
    genome: "pysam.FastaFile",
    *,
    seq_length: int,
) -> BackgroundSequences:
    """Force focal REF and ALT states onto an otherwise fixed SNP background."""
    if snp.is_indel() or len(snp.ref_allele) != 1:
        raise ValueError("Background interpretation currently requires a SNP")
    if seq_length <= 0:
        raise ValueError("seq_length must be positive")

    seq_start = snp.pos - 1 - seq_length // 2
    seq_end = seq_start + seq_length
    focal_offset = snp.pos - 1 - seq_start
    if not 0 <= focal_offset < seq_length:
        raise ValueError("Focal variant does not fall within the input sequence")

    observed_string = extract_sequence(genome, snp.chrom, seq_start, seq_end)
    observed_focal_allele = observed_string[focal_offset]
    observed = encode_sequence(observed_string).astype(np.float32, copy=False)
    ref = observed.copy()
    alt = observed.copy()
    ref[focal_offset] = 0.0
    ref[focal_offset, "ACGT".index(snp.ref_allele)] = 1.0
    alt[focal_offset] = 0.0
    alt[focal_offset, "ACGT".index(snp.alt_allele)] = 1.0

    differences = np.flatnonzero(np.any(ref != alt, axis=1))
    if not np.array_equal(differences, np.asarray([focal_offset])):
        raise RuntimeError("Focal REF/ALT states differ outside the focal SNP")
    return BackgroundSequences(
        observed=observed,
        ref=ref,
        alt=alt,
        seq_start=seq_start,
        observed_focal_allele=observed_focal_allele,
    )


def get_background_allele(
    snp: SNP,
    genome: "pysam.FastaFile",
) -> tuple[str, int]:
    """
    Get the background allele for a SNP (the one not in the reference).
    Also return a code indicating the type of background allele:
     - 0 for a reference base (for SNPs)
     - 1 for an alt allele
     - 2 for another allele
     - 3 for an N or missing base
     - 4 for an indel (meaning ignore for now)
    """
    if snp.is_indel():
        # For indels, we can use the reference allele as the background.
        return snp.ref_allele[0], 4

    # For SNPs, we can fetch the reference base from the genome.
    ref_base = genome.fetch(
        reference=snp.chrom,
        start=snp.pos - 1,
        end=snp.pos,
    ).upper()

    # Return background code
    if ref_base == snp.ref_allele:
        return snp.ref_allele, 0
    elif ref_base == snp.alt_allele:
        return snp.alt_allele, 1
    elif ref_base in "ACGT":
        return ref_base, 2
    else:
        return ref_base, 3
