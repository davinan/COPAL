"""Normalize identifiers and metadata columns used in COPAL analysis."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

EXCLUDE_SUFFIXES = ("LONG", "SHORT", "MED")
SMILES_COL = "smi"


def load_no_leakage_names(path: Path) -> set[str]:
    """Load the no-leakage CSV and return a set of uppercased LuxR names."""
    df = pd.read_csv(path)
    return set(df["refahl_id"].astype(str).str.upper().str.strip())


def normalize_token(value: object) -> str:
    """Normalize a string token to stripped uppercase."""
    return str(value).strip().upper()


def normalize_optional_token(value: object) -> str | None:
    """Normalize token or return None if empty/unknown/pending."""
    if pd.isna(value):
        return None
    token = normalize_token(value)
    if token in {"", "NAN", "NONE", "UNKNOWN", "PENDING"}:
        return None
    return token


def _normalize_rankings(rankings_raw: pd.DataFrame) -> pd.DataFrame:
    """Apply the rankings-half of `normalize_inputs`."""
    out = rankings_raw.copy()
    out["luxr"] = out["luxr"].apply(normalize_token)
    out["ahl"] = out["ahl"].apply(normalize_token)
    out["model"] = out["model"].astype(str).str.strip().str.lower()
    out["rank"] = pd.to_numeric(out["rank"], errors="coerce")
    out["luxr_ahl"] = out["luxr"] + "_" + out["ahl"]
    return out


def _normalize_ensemble(ensemble_raw: pd.DataFrame) -> pd.DataFrame:
    """Apply the ensemble-half of `normalize_inputs`."""
    out = ensemble_raw.copy()
    out["luxr_ahl"] = out["luxr_ahl"].apply(normalize_token)
    split = out["luxr_ahl"].str.rsplit("_", n=1)
    out["luxr"] = split.str[0]
    out["ahl"] = split.str[1]
    out["ensemble_rank"] = pd.to_numeric(out["ensemble_rank"], errors="coerce")
    return out


def normalize_labels(labels_raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize benchmark labels for report generation and set filtering."""
    labels_norm = labels_raw.copy()
    labels_norm["LuxR_name"] = labels_norm["refahl_id"].apply(normalize_token)
    labels_norm["split"] = labels_norm["split"].astype(str)
    labels_norm["confidence"] = pd.to_numeric(
        labels_norm["refahl_confidence_rating"], errors="coerce"
    )
    labels_norm["true_ahl_id"] = labels_norm["true_ahl_id"].apply(
        normalize_optional_token
    )
    return labels_norm[
        ["LuxR_name", "split", "confidence", "true_ahl_id", "true_ahl_abbrev"]
    ].drop_duplicates()


def normalize_ligands(ligands_raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize ligand identifiers and retain their metadata."""
    ligands_norm = ligands_raw.copy()
    ligands_norm["AHLid"] = ligands_norm["AHLid"].apply(normalize_token)
    return ligands_norm


def normalize_inputs(
    labels: pd.DataFrame,
    rankings: pd.DataFrame,
    ensemble: pd.DataFrame,
    ligands: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Normalize and standardize columns for labels, rankings, ensemble, ligands."""
    ligands_norm = normalize_ligands(ligands)
    ligands_norm["abbreviation"] = ligands_norm["abbreviation"].where(
        ligands_norm["abbreviation"].notna(), np.nan
    )
    ligands_norm["subcategory"] = ligands_norm["subcategory"].where(
        ligands_norm["subcategory"].notna(), np.nan
    )
    ligands_norm[SMILES_COL] = ligands_norm[SMILES_COL].where(
        ligands_norm[SMILES_COL].notna(), np.nan
    )

    return (
        normalize_labels(labels),
        _normalize_rankings(rankings),
        _normalize_ensemble(ensemble),
        ligands_norm,
    )


def apply_global_suffix_exclusion(labels_df: pd.DataFrame) -> pd.DataFrame:
    """Drop label rows whose LuxR_name ends with EXCLUDE_SUFFIXES."""
    return labels_df[
        ~labels_df["LuxR_name"].str.endswith(EXCLUDE_SUFFIXES, na=False)
    ].copy()
