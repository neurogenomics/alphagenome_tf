"""Config helpers for H5-backed predefined or custom head training."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pandas as pd
from alphagenome.models import dna_client
from alphagenome_research.model.metadata import metadata as metadata_lib

from alphagenome_ft import get_predefined_head_config

from alphagenome_ft.finetune.config import HeadSpec, TrackInfo


def _metadata_field_name_for_output_type(output_type) -> str:
    """Return the AlphaGenomeOutputMetadata field matching an output type."""
    for field in dataclasses.fields(metadata_lib.AlphaGenomeOutputMetadata):
        if field.metadata.get("output_type") == output_type:
            return field.name
    raise ValueError(f"Unsupported predefined head output type: {output_type!r}.")


def prepare_head_specs_from_targets_csv(
    targets_csv: Path,
    *,
    head_id: str | None = None,
    head_name: str | None = None,
    h5_path: Path,
    source: str = "predefined",
    kind: str = "chip_tf",
    organism: str = "HOMO_SAPIENS",
) -> list[HeadSpec]:
    """Build a single HeadSpec from a targets CSV.

    The CSV row order is preserved, and the ``index`` column is used to define
    channel order. Each track label is built as ``{TF}_{cell_type}``.
    """
    df = pd.read_csv(Path(targets_csv))
    if "index" in df.columns:
        ordered = df.sort_values("index", kind="stable")
    else:
        ordered = df.copy()

    tracks: list[TrackInfo] = []
    shared_path = Path(h5_path)
    for row in ordered.itertuples(index=False):
        tf = str(getattr(row, "TF"))
        cell_type = str(getattr(row, "cell_type"))
        label = f"{tf}_{cell_type}"
        nonzero_mean = getattr(row, "nonzero_mean", None)
        if pd.notna(nonzero_mean):
            nonzero_mean = float(nonzero_mean)
        else:
            nonzero_mean = None
        tracks.append(
            TrackInfo(name=label, path=shared_path, nonzero_mean=nonzero_mean)
        )

    resolved_head_id = head_id or head_name
    if resolved_head_id is None:
        raise ValueError("Provide either head_id or head_name.")

    if source not in {"custom", "predefined"}:
        raise ValueError("source must be 'custom' or 'predefined'.")

    if source == "custom":
        spec = HeadSpec(
            head_id=str(resolved_head_id),
            source="custom",
            kind=kind,
            tracks=tracks,
            config=None,
            metadata=None,
        )
        return [spec]

    try:
        organism_enum = dna_client.Organism[organism]
    except KeyError as exc:
        raise ValueError(f"Unknown organism {organism!r}.") from exc

    config = get_predefined_head_config(kind, num_tracks=len(tracks))
    metadata_field_name = _metadata_field_name_for_output_type(config.output_type)
    nonzero_means = [track.nonzero_mean for track in tracks]
    track_metadata = pd.DataFrame(
        {
            "name": [track.name for track in tracks],
            "nonzero_mean": [
                1.0 if value is None else float(value) for value in nonzero_means
            ],
        }
    )
    metadata = {
        organism_enum: metadata_lib.AlphaGenomeOutputMetadata(
            **{metadata_field_name: track_metadata}
        )
    }

    spec = HeadSpec(
        head_id=str(resolved_head_id),
        source="predefined",
        kind=kind,
        tracks=tracks,
        config=config,
        metadata=metadata,
    )
    return [spec]
