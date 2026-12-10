import warnings

import numpy as np

from alphagenome_tf.vep.variants import SNP, extract_sequence, prepare_sequences


def test_prepare_sequences_uses_native_alphagenome_variant_extractor() -> None:
    import sys
    import types

    call_log: dict[str, object] = {}

    class DummyGenome:
        def __init__(self, sequence: str) -> None:
            self.sequence = sequence

        def get_reference_length(self, chrom: str) -> int:
            del chrom
            return len(self.sequence)

        def fetch(self, chrom: str, start: int, end: int) -> str:
            del chrom
            return self.sequence[start:end]

    class FakeInterval:
        def __init__(self, chromosome: str, start: int, end: int) -> None:
            self.chromosome = chromosome
            self.start = start
            self.end = end
            self.negative_strand = False

    class FakeVariant:
        def __init__(
            self,
            chromosome: str,
            position: int,
            reference_bases: str,
            alternate_bases: str,
            name: str = "",
        ) -> None:
            self.chromosome = chromosome
            self.position = position
            self.reference_bases = reference_bases
            self.alternate_bases = alternate_bases
            self.name = name

    def fake_extract_variant_sequences(interval, variant, extractor):
        call_log["interval"] = interval
        call_log["variant"] = variant
        call_log["extractor"] = extractor
        return "A" * 12, "C" * 12

    alphagenome_mod = types.ModuleType("alphagenome")
    alphagenome_data_mod = types.ModuleType("alphagenome.data")
    alphagenome_genome_mod = types.ModuleType("alphagenome.data.genome")
    alphagenome_genome_mod.Interval = FakeInterval
    alphagenome_genome_mod.Variant = FakeVariant
    alphagenome_data_mod.genome = alphagenome_genome_mod
    alphagenome_mod.data = alphagenome_data_mod

    ag_research_mod = types.ModuleType("alphagenome_research")
    ag_research_io_mod = types.ModuleType("alphagenome_research.io")
    ag_research_genome_mod = types.ModuleType("alphagenome_research.io.genome")
    ag_research_genome_mod.extract_variant_sequences = fake_extract_variant_sequences
    ag_research_io_mod.genome = ag_research_genome_mod
    ag_research_mod.io = ag_research_io_mod

    old_modules = {
        name: sys.modules.get(name)
        for name in [
            "alphagenome",
            "alphagenome.data",
            "alphagenome.data.genome",
            "alphagenome_research",
            "alphagenome_research.io",
            "alphagenome_research.io.genome",
        ]
    }
    try:
        sys.modules["alphagenome"] = alphagenome_mod
        sys.modules["alphagenome.data"] = alphagenome_data_mod
        sys.modules["alphagenome.data.genome"] = alphagenome_genome_mod
        sys.modules["alphagenome_research"] = ag_research_mod
        sys.modules["alphagenome_research.io"] = ag_research_io_mod
        sys.modules["alphagenome_research.io.genome"] = ag_research_genome_mod

        genome = DummyGenome("A" * 64)
        snp = SNP("chr2", 21, "rs_del", "AT", "A")
        ref_1hot, alt_1hot, seq_start = prepare_sequences(snp, genome, seq_length=12)
    finally:
        for name, value in old_modules.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value

    assert seq_start == 14
    assert ref_1hot.shape == (12, 4)
    assert alt_1hot.shape == (12, 4)
    assert call_log["interval"].chromosome == "chr2"
    assert call_log["interval"].start == 14
    assert call_log["interval"].end == 26
    assert call_log["variant"].position == 21
    assert call_log["variant"].reference_bases == "AT"
    assert call_log["variant"].alternate_bases == "A"
    np.testing.assert_array_equal(
        ref_1hot[0], np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        alt_1hot[0], np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    )


def test_extract_sequence_returns_ns_beyond_chromosome_end() -> None:
    class DummyGenome:
        def __init__(self, sequence: str) -> None:
            self.sequence = sequence

        def get_reference_length(self, chrom: str) -> int:
            del chrom
            return len(self.sequence)

        def fetch(self, chrom: str, start: int, end: int) -> str:
            del chrom
            return self.sequence[start:end]

    genome = DummyGenome("ACGT")

    assert extract_sequence(genome, "chr1", 10, 16) == "NNNNNN"


def test_extract_sequence_returns_ns_before_chromosome_start() -> None:
    class DummyGenome:
        def __init__(self, sequence: str) -> None:
            self.sequence = sequence

        def get_reference_length(self, chrom: str) -> int:
            del chrom
            return len(self.sequence)

        def fetch(self, chrom: str, start: int, end: int) -> str:
            del chrom
            return self.sequence[start:end]

    genome = DummyGenome("ACGT")

    assert extract_sequence(genome, "chr1", -6, -2) == "NNNN"


def test_prepare_sequences_warns_and_falls_back_on_coordinate_error() -> None:
    import sys
    import types

    class DummyGenome:
        def __init__(self, sequence: str) -> None:
            self.sequence = sequence

        def get_reference_length(self, chrom: str) -> int:
            del chrom
            return len(self.sequence)

        def fetch(self, chrom: str, start: int, end: int) -> str:
            del chrom
            return self.sequence[start:end]

    class FakeInterval:
        def __init__(self, chromosome: str, start: int, end: int) -> None:
            self.chromosome = chromosome
            self.start = start
            self.end = end
            self.negative_strand = False

    class FakeVariant:
        def __init__(
            self,
            chromosome: str,
            position: int,
            reference_bases: str,
            alternate_bases: str,
            name: str = "",
        ) -> None:
            self.chromosome = chromosome
            self.position = position
            self.reference_bases = reference_bases
            self.alternate_bases = alternate_bases
            self.name = name

    def fake_extract_variant_sequences(interval, variant, extractor):
        del interval, variant, extractor
        raise ValueError("invalid coordinates: start (10) > stop (4)")

    alphagenome_mod = types.ModuleType("alphagenome")
    alphagenome_data_mod = types.ModuleType("alphagenome.data")
    alphagenome_genome_mod = types.ModuleType("alphagenome.data.genome")
    alphagenome_genome_mod.Interval = FakeInterval
    alphagenome_genome_mod.Variant = FakeVariant
    alphagenome_data_mod.genome = alphagenome_genome_mod
    alphagenome_mod.data = alphagenome_data_mod

    ag_research_mod = types.ModuleType("alphagenome_research")
    ag_research_io_mod = types.ModuleType("alphagenome_research.io")
    ag_research_genome_mod = types.ModuleType("alphagenome_research.io.genome")
    ag_research_genome_mod.extract_variant_sequences = fake_extract_variant_sequences
    ag_research_io_mod.genome = ag_research_genome_mod
    ag_research_mod.io = ag_research_io_mod

    old_modules = {
        name: sys.modules.get(name)
        for name in [
            "alphagenome",
            "alphagenome.data",
            "alphagenome.data.genome",
            "alphagenome_research",
            "alphagenome_research.io",
            "alphagenome_research.io.genome",
        ]
    }
    try:
        sys.modules["alphagenome"] = alphagenome_mod
        sys.modules["alphagenome.data"] = alphagenome_data_mod
        sys.modules["alphagenome.data.genome"] = alphagenome_genome_mod
        sys.modules["alphagenome_research"] = ag_research_mod
        sys.modules["alphagenome_research.io"] = ag_research_io_mod
        sys.modules["alphagenome_research.io.genome"] = ag_research_genome_mod

        genome = DummyGenome("A" * 4)
        snp = SNP("chr2", 21, "rs_oob", "A", "G")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ref_1hot, alt_1hot, seq_start = prepare_sequences(
                snp, genome, seq_length=12
            )
    finally:
        for name, value in old_modules.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value

    assert seq_start == 14
    assert ref_1hot.shape == (12, 4)
    assert alt_1hot.shape == (12, 4)
    assert len(caught) == 1
    assert "Falling back to padded sequence extraction" in str(caught[0].message)
    np.testing.assert_array_equal(
        ref_1hot[0], np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        ref_1hot[6], np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        alt_1hot[6], np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    )
