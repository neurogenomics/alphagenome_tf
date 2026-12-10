"""Curate Currin liver caQTL lead pairs for native variant scoring.

Run from anywhere; defaults are resolved relative to this repository layout.
The output VCF is accepted by alphagenome_tf.scripts.score_snps. No model
inference or peak calling happens in this script.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET


SEQ_LENGTH = 1_048_576
XML = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
PKG_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"
TARGET_FIELDS = (
    "variant_id", "peak_id", "peak_chr", "peak_start", "peak_end",
    "beta", "q_value", "imputation_r2", "maf",
    "distance_to_peak_centre", "signed_distance_to_peak_centre",
    "proximity_class", "coordinated_set_id", "driver_status",
    "driver_peak", "driver_proxy_overlap", "driver_phm",
    "driver_method", "driver_methods_agree", "source",
)
VARIANT_FIELDS = (
    "variant_id", "chrom", "pos", "ref", "alt", "input_start",
    "input_end", "sampling_stratum",
)


def workbook_rows(path: Path, sheet_name: str):
    """Read the named XLSX sheet with the standard library."""
    with zipfile.ZipFile(path) as zf:
        workbook = ET.fromstring(zf.read("xl/workbook.xml"))
        relationships = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rel_targets = {item.attrib["Id"]: item.attrib["Target"]
                       for item in relationships.iter(PKG_REL + "Relationship")}
        sheet_path = None
        for sheet in workbook.find(XML + "sheets"):
            if sheet.attrib["name"] == sheet_name:
                target = rel_targets[sheet.attrib[REL + "id"]]
                sheet_path = target.lstrip("/") if target.startswith("/") else "xl/" + target
                break
        if sheet_path is None:
            raise ValueError(f"Sheet {sheet_name!r} absent from {path}")
        strings = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            strings = ["".join(node.text or "" for node in item.iter(XML + "t"))
                       for item in root]
        root = ET.fromstring(zf.read(sheet_path))
        for row in root.find(XML + "sheetData"):
            values = {}
            for cell in row:
                col = re.match(r"[A-Z]+", cell.attrib["r"]).group()
                value = cell.find(XML + "v")
                inline = cell.find(XML + "is")
                if cell.attrib.get("t") == "s" and value is not None:
                    values[col] = strings[int(value.text)]
                elif value is not None:
                    values[col] = value.text or ""
                elif inline is not None:
                    values[col] = "".join(node.text or "" for node in inline.iter(XML + "t"))
                else:
                    values[col] = ""
            yield int(row.attrib["r"]), values


def load_coordinated_sets(path: Path):
    rows = workbook_rows(path, "S9A coordinatedPeaks")
    header = None
    sets = {}
    peak_to_set = {}
    for row_num, row in rows:
        if row_num == 3:
            header = {col: value for col, value in row.items() if value}
            required = {"CoordinatedSet_ID", "caPeaks", "driver_peak",
                        "driver_proxyOverlap", "driver_PHM"}
            if not required.issubset(header.values()):
                raise ValueError("Table 9A has unexpected headers")
            continue
        if row_num < 4:
            continue
        if header is None:
            raise ValueError("Table 9A header row missing")
        record = {name: row.get(col, "") for col, name in header.items()}
        set_id = record["CoordinatedSet_ID"]
        if not set_id:
            continue
        if set_id in sets:
            raise ValueError(f"Duplicate coordinated set ID: {set_id}")
        sets[set_id] = record
        peaks = [item.strip() for item in record["caPeaks"].split(",") if item.strip()]
        for peak in peaks:
            if peak in peak_to_set:
                raise ValueError(f"Peak {peak} occurs in multiple coordinated sets")
            peak_to_set[peak] = set_id
        if len(peaks) != int(record["number_caPeaks"]):
            raise ValueError(f"Peak-count disagreement for set {set_id}")
    return sets, peak_to_set


def load_fasta_index(path: Path):
    index = Path(str(path) + ".fai")
    if not index.is_file():
        raise FileNotFoundError(f"FASTA index missing: {index}")
    result = {}
    with index.open() as handle:
        for line in handle:
            chrom, size, offset, bases_per_line, bytes_per_line, *_ = line.rstrip("\n").split("\t")
            result[chrom] = tuple(map(int, (size, offset, bases_per_line, bytes_per_line)))
    return result


def fasta_base(handle, index, chrom: str, pos: int):
    if chrom not in index or not 1 <= pos <= index[chrom][0]:
        return None
    _, offset, bases_per_line, bytes_per_line = index[chrom]
    zero_pos = pos - 1
    handle.seek(offset + (zero_pos // bases_per_line) * bytes_per_line + zero_pos % bases_per_line)
    return handle.read(1).decode("ascii").upper()


def annotations(peak_id: str, sets, peak_to_set):
    set_id = peak_to_set.get(peak_id)
    if set_id is None:
        return dict(coordinated_set_id="", driver_status="not_annotated",
                    driver_peak="", driver_proxy_overlap="", driver_phm="",
                    driver_method="", driver_methods_agree="")
    record = sets[set_id]
    proxy = record["driver_proxyOverlap"]
    phm = record["driver_PHM"]
    driver = record["driver_peak"]
    proxy = "" if proxy.lower() == "na" else proxy
    phm = "" if phm.lower() == "na" else phm
    driver = "" if driver.lower() == "na" else driver
    if proxy and phm:
        method = "both_agree" if proxy == phm else "both_disagree_proxy_selected"
        agreement = "yes" if proxy == phm else "no"
    else:
        method = "proxy" if proxy else "phm" if phm else "none"
        agreement = ""
    status = "driver" if peak_id == driver else "response" if driver else "no_nominated_driver"
    return dict(coordinated_set_id=set_id, driver_status=status,
                driver_peak=driver, driver_proxy_overlap=proxy, driver_phm=phm,
                driver_method=method, driver_methods_agree=agreement)


def write_csv(path: Path, fields, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def variant_sort_key(variant_id: str):
    chrom, pos, ref, alt = variant_id.split(":")
    name = chrom.removeprefix("chr")
    rank = int(name) if name.isdigit() else {"X": 23, "Y": 24, "M": 25}.get(name, 99)
    return rank, int(pos), ref, alt


def sample_variants(targets, sample_size: int, seed: int):
    """Proportionally sample unique SNPs across set membership and distance."""
    by_variant = defaultdict(list)
    for target in targets:
        by_variant[target["variant_id"]].append(target)
    strata = defaultdict(list)
    priority = {"local_overlap": 0, "proximal": 1, "distal": 2}
    for variant, rows in by_variant.items():
        membership = "set" if any(row["coordinated_set_id"] for row in rows) else "unannotated"
        distance = max((row["proximity_class"] for row in rows), key=priority.get)
        strata[(membership, distance)].append(variant)
    n = min(sample_size, len(by_variant))
    quotas = {key: n * len(ids) / len(by_variant) for key, ids in strata.items()}
    take = {key: int(value) for key, value in quotas.items()}
    remaining = n - sum(take.values())
    for key in sorted(strata, key=lambda key: (-(quotas[key] - take[key]), key))[:remaining]:
        take[key] += 1
    rng = random.Random(seed)
    chosen = {}
    for key in sorted(strata):
        for variant in rng.sample(sorted(strata[key], key=variant_sort_key), take[key]):
            chosen[variant] = "/".join(key)
    return chosen, strata


def build(args):
    if args.seq_length <= 0 or args.seq_length % 128:
        raise ValueError("Sequence length must be positive and divisible by 128")
    if args.pilot_variants <= 0:
        raise ValueError("Pilot SNP count must be positive")
    sets, peak_to_set = load_coordinated_sets(args.table9)
    index = load_fasta_index(args.fasta)
    counters = Counter()
    reasons = Counter()
    excluded = []
    eligible = []
    variants = {}
    seen_pairs = {}
    observed_peaks = set()
    with args.fasta.open("rb") as fasta, gzip.open(args.leads, "rt") as handle:
        for source in csv.DictReader(handle, delimiter="\t"):
            counters["source_pairs"] += 1
            variant_id, peak_id = source["lead_variant_ID"], source["peak_ID"]
            key = variant_id, peak_id
            if key in seen_pairs:
                if seen_pairs[key] != source:
                    raise ValueError(f"Conflicting duplicate variant-peak pair: {key}")
                counters["exact_duplicates"] += 1
                continue
            seen_pairs[key] = source
            observed_peaks.add(peak_id)
            reason = None
            try:
                chrom, pos_text, ref, alt = variant_id.split(":")
                pos = int(pos_text)
                peak_chrom = source["#peak_chr_hg38"]
                start, end = int(source["peak_start_hg38"]), int(source["peak_stop_hg38"])
                beta = float(source["beta"])
                q_value = float(source["q_val"])
                r2 = float(source["lead_imputation_r2"])
                maf = float(source["lead_MAF"])
                signed_distance = int(source["distance_between_leadVariant_peakCenter"])
            except (KeyError, TypeError, ValueError):
                reason = "missing_or_malformed_field"
            if reason is None and (not 0 <= q_value < 0.05):
                reason = "q_value"
            if reason is None and not math.isfinite(beta):
                reason = "invalid_beta"
            if reason is None:
                counters["passing_q_and_beta"] += 1
            if reason is None and (not 0.8 < r2 <= 1):
                reason = "imputation_r2"
            if reason is None:
                counters["passing_imputation_r2"] += 1
            if reason is None and not (len(ref) == len(alt) == 1 and ref in "ACGT" and alt in "ACGT" and ref != alt):
                reason = "not_biallelic_snv"
            if reason is None:
                counters["passing_snv"] += 1
            if reason is None and (chrom != peak_chrom or chrom not in index or pos < 1 or start < 0 or end <= start or end > index[chrom][0]):
                reason = "invalid_coordinates"
            if reason is None and not (0 <= maf <= 0.5):
                reason = "invalid_maf"
            if reason is None and peak_id in peak_to_set and sets[peak_to_set[peak_id]]["#chr"] != chrom:
                reason = "table9_chrom_disagreement"
            if reason is None and fasta_base(fasta, index, chrom, pos) != ref:
                reason = "ref_mismatch"
            if reason is None:
                counters["passing_reference_and_coordinates"] += 1
            zero_pos = pos - 1 if reason is None else None
            window_start = zero_pos - args.seq_length // 2 if zero_pos is not None else None
            window_end = window_start + args.seq_length if window_start is not None else None
            if reason is None and (window_start < 0 or window_end > index[chrom][0]):
                reason = "window_crosses_chromosome_end"
            if reason is None and (start < window_start or end > window_end):
                reason = "peak_outside_input"
            if reason:
                reasons[reason] += 1
                excluded.append({"variant_id": variant_id, "peak_id": peak_id, "reason": reason})
                continue
            observed_distance = abs(signed_distance)
            if abs((zero_pos - (start + end) / 2) - signed_distance) > 1:
                raise ValueError(f"Distance disagrees with coordinates for {key}")
            proximity = ("local_overlap" if start <= zero_pos < end else
                         "proximal" if observed_distance <= 10_000 else "distal")
            row = dict(variant_id=variant_id, peak_id=peak_id, peak_chr=peak_chrom,
                       peak_start=start, peak_end=end, beta=beta, q_value=q_value,
                       imputation_r2=r2, maf=maf,
                       distance_to_peak_centre=observed_distance,
                       signed_distance_to_peak_centre=signed_distance,
                       proximity_class=proximity, source="lead_1mb")
            row.update(annotations(peak_id, sets, peak_to_set))
            eligible.append(row)
            variants[variant_id] = dict(variant_id=variant_id, chrom=chrom, pos=pos,
                                        ref=ref, alt=alt, input_start=window_start,
                                        input_end=window_end)
    if not set(peak_to_set).issubset(observed_peaks):
        missing = set(peak_to_set) - observed_peaks
        raise ValueError(f"{len(missing)} Table 9 peaks absent from lead file")
    chosen, strata = sample_variants(eligible, args.pilot_variants, args.seed)
    pilot_targets = [row for row in eligible if row["variant_id"] in chosen]
    pilot_variants = []
    for variant_id in sorted(chosen, key=variant_sort_key):
        row = variants[variant_id].copy()
        row["sampling_stratum"] = chosen[variant_id]
        pilot_variants.append(row)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "all-eligible-targets.csv", TARGET_FIELDS, eligible)
    write_csv(args.output_dir / "variant-peak-targets.csv", TARGET_FIELDS, pilot_targets)
    write_csv(args.output_dir / "variants-to-predict.csv", VARIANT_FIELDS, pilot_variants)
    write_csv(args.output_dir / "excluded-pairs.csv", ("variant_id", "peak_id", "reason"), excluded)
    with (args.output_dir / "variants-to-predict.vcf").open("w") as handle:
        handle.write("##fileformat=VCFv4.2\n")
        handle.write("##source=make_benchmark_set.py\n")
        for chrom in sorted({row["chrom"] for row in pilot_variants}, key=lambda c: variant_sort_key(c + ":1:A:C")):
            handle.write(f"##contig=<ID={chrom},length={index[chrom][0]}>\n")
        handle.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
        for row in pilot_variants:
            handle.write(f"{row['chrom']}\t{row['pos']}\t{row['variant_id']}\t{row['ref']}\t{row['alt']}\t.\tPASS\t.\n")
    summary = {
        "source_pairs": counters["source_pairs"],
        "exact_duplicates": counters["exact_duplicates"],
        "passing_q_and_beta": counters["passing_q_and_beta"],
        "passing_imputation_r2": counters["passing_imputation_r2"],
        "passing_snv": counters["passing_snv"],
        "passing_reference_and_coordinates": counters["passing_reference_and_coordinates"],
        "excluded_by_first_reason": dict(sorted(reasons.items())),
        "eligible_pairs": len(eligible),
        "eligible_unique_variants": len(variants),
        "eligible_by_proximity": dict(Counter(row["proximity_class"] for row in eligible)),
        "eligible_coordinated_pairs": sum(bool(row["coordinated_set_id"]) for row in eligible),
        "eligible_coordinated_sets": len({row["coordinated_set_id"] for row in eligible if row["coordinated_set_id"]}),
        "table9_sets": len(sets),
        "table9_peaks": len(peak_to_set),
        "pilot_unique_variants": len(pilot_variants),
        "pilot_pairs": len(pilot_targets),
        "pilot_by_proximity": dict(Counter(row["proximity_class"] for row in pilot_targets)),
        "pilot_coordinated_pairs": sum(bool(row["coordinated_set_id"]) for row in pilot_targets),
        "pilot_coordinated_sets": len({row["coordinated_set_id"] for row in pilot_targets if row["coordinated_set_id"]}),
        "sampling_strata_available": {"/".join(key): len(ids) for key, ids in sorted(strata.items())},
        "sampling_strata_selected": dict(Counter(chosen.values())),
        "seed": args.seed,
        "seq_length": args.seq_length,
        "bin_size": 128,
        "window_policy": "variant centred; exclude windows crossing chromosome ends",
    }
    (args.output_dir / "counts.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


def main():
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--leads", type=Path, default=repo / "data/currin_caqtl/liver_significant_caQTL_leads_1mb.bed.gz")
    parser.add_argument("--table9", type=Path, default=repo / "data/currin_caqtl/Supplemental_Tables.xlsx")
    parser.add_argument("--fasta", type=Path, default=repo / "data/hg38.fa")
    parser.add_argument("--output-dir", type=Path, default=repo / "data/currin_caqtl/benchmark_set")
    parser.add_argument("--pilot-variants", type=int, default=5_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seq-length", type=int, default=SEQ_LENGTH)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
