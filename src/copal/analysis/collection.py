"""Read per-model confidence files into COPAL prediction records."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from tqdm import tqdm

from copal.organizer import split_pair_name
from copal.prediction_path_managers import _extract_matrix_pair_metrics

_PAIR_METRIC_PREFIXES = (
    "iptm__",
    "pae_interface__",
    "min_pae_interface__",
    "min_pae_interface_af3__",
)
_RF3_METRIC_RE = re.compile(r"^iptm\.iptm_protein_ligand_(\d+)$")


def _strip_chain_copy_suffix(chain_label: object) -> str:
    """Convert RF3 interface label `A_1` -> `A`."""
    return str(chain_label).split("_")[0].strip().upper()


def compute_af3_iptm(confidences_json_path: Path) -> float:
    """Compute interface pTM from an AF3 confidences JSON (PAE + token_chain_ids)."""
    with confidences_json_path.open() as fh:
        data = json.load(fh)
    pae = np.array(data["pae"])
    token_chain_ids = np.array(data["token_chain_ids"])
    num_tokens = len(token_chain_ids)

    clipped_num_res = max(num_tokens, 19)
    d0 = 1.24 * (clipped_num_res - 15) ** (1.0 / 3) - 1.8
    tm_adjusted_pae = 1.0 / (1.0 + np.square(pae) / np.square(d0))

    interface_mask = (token_chain_ids[:, None] != token_chain_ids[None, :]).astype(float)
    if interface_mask.sum() == 0:
        return float("nan")

    normed = interface_mask / (1e-8 + interface_mask.sum(axis=-1, keepdims=True))
    per_alignment = (tm_adjusted_pae * normed).sum(axis=-1)
    return float(per_alignment.max())


def load_af3_iptm_from_json(model_dir: Path) -> dict[int, float]:
    """Load default A-B ipTM per batch from *_summary_confidences.json files in model_dir."""
    batch_to_pairs = load_af3_pair_iptm_from_json(model_dir)
    return {
        batch_idx: pairs["iptm__A_B"]
        for batch_idx, pairs in batch_to_pairs.items()
        if "iptm__A_B" in pairs
    }


def load_af3_pair_iptm_from_json(model_dir: Path) -> dict[int, dict[str, float]]:
    """Load full per-chain-pair ipTM dicts per batch from *_summary_confidences.json files."""
    batch_to_pairs: dict[int, dict[str, float]] = {}
    for jf in sorted(model_dir.glob("*_summary_confidences.json")):
        match = re.search(r"_sample-(\d+)_summary_confidences\.json$", jf.name)
        if match is None:
            continue
        batch_idx = int(match.group(1))
        with jf.open() as fh:
            data = json.load(fh)
        pair_metrics = _extract_matrix_pair_metrics(data.get("chain_pair_iptm"), "iptm")
        if pair_metrics:
            batch_to_pairs[batch_idx] = pair_metrics
    return batch_to_pairs


def collect_all_from_basepath(
    path: Path, af3_basepath: Path | None = None
) -> dict[str, dict[str, list[Path]]]:
    """Map run directory to (luxr_name -> ligand -> list of model dirs). AF3 can be from af3_basepath."""
    confs = list(path.glob("confidences/*/*"))
    name_to_confs: dict[str, dict[str, list[Path]]] = {}
    for c in confs:
        # Uppercase before splitting: AF3 lowercases its output dir names
        # (metha_001a_ahl03), so case-insensitive splitting is required.
        dirname = c.parent.name.upper()
        name, lig = split_pair_name(dirname)
        if not name:
            name = dirname
        name_to_confs.setdefault(name, {}).setdefault(lig, [])

        if c.name == "af3" and af3_basepath is not None:
            af3_candidate = af3_basepath / path.name / c.relative_to(path)
            if af3_candidate.exists():
                name_to_confs[name][lig].append(af3_candidate)
                continue
        name_to_confs[name][lig].append(c)
    return name_to_confs


def _copy_extra_metrics(row_dict: dict[str, Any], rec: dict[str, Any]) -> None:
    """Copy affinity and per-chain-pair metric columns onto `rec`."""
    for key, value in row_dict.items():
        if "affinity" in key or key.startswith(_PAIR_METRIC_PREFIXES):
            rec[key] = value


def records_from_model_dir(
    name: str,
    lig: str,
    model_dir: Path,
    af3_iptm_source: Literal["base", "json"] = "json",
) -> list[dict[str, Any]]:
    """
    Build benchmark records from one model directory (confidences.csv or .score + optional metrics).
    For AF3: if af3_iptm_source is "base", use CSV columns only; if "json", read chain-pair ipTM from the summary JSON.
    """
    model_name = model_dir.name.lower()
    luxr_ahl = f"{name}_{lig}"

    conf_csv = model_dir / "confidences.csv"
    score_files = list(model_dir.glob("*.score"))
    if len(score_files) == 1:
        cdf = pd.read_csv(score_files[0])
    elif conf_csv.exists():
        cdf = pd.read_csv(conf_csv)
    else:
        return []

    rf3_pair_extras: dict[int, dict[str, float]] = {}
    af3_pair_iptm: dict[int, dict[str, float]] = {}
    batch_to_iptm: dict[int, float] = {}

    if model_name == "rf3" and "chain_i_interface" in cdf.columns:
        if not score_files:
            raise FileNotFoundError(
                f"RF3 interface scores in {model_dir} require a .score file "
                "to locate its companion _metrics.csv."
            )
        score = score_files[0]
        metrics_path = score.with_name(f"{score.stem}_metrics.csv")
        metrics_df = pd.read_csv(metrics_path)
        for col_name in metrics_df.columns:
            m = _RF3_METRIC_RE.match(col_name)
            if m is not None and not metrics_df.empty:
                val = metrics_df[col_name].values[0]
                if pd.notna(val):
                    batch_to_iptm[int(m.group(1))] = float(val)

        # Preserve per-chain-pair metrics across all interface rows per batch_idx
        for _, row in cdf.iterrows():
            b_idx = row.get("batch_idx")
            if pd.isna(b_idx):
                continue
            b_int = int(b_idx)
            ci = _strip_chain_copy_suffix(row["chain_i_interface"])
            cj = _strip_chain_copy_suffix(row["chain_j_interface"])
            extras = rf3_pair_extras.setdefault(b_int, {})
            if "pae_interface" in row and pd.notna(row["pae_interface"]):
                extras[f"pae_interface__{ci}_{cj}"] = float(row["pae_interface"])
            if "min_pae_interface" in row and pd.notna(row["min_pae_interface"]):
                extras[f"min_pae_interface__{ci}_{cj}"] = float(row["min_pae_interface"])
            if "iptm" in row and pd.notna(row["iptm"]):
                extras[f"iptm__{ci}_{cj}"] = float(row["iptm"])

        cdf = cdf[(cdf.chain_i_interface == "A_1") & (cdf.chain_j_interface == "B_1")]
    elif model_name == "af3" and af3_iptm_source == "json":
        af3_pair_iptm = load_af3_pair_iptm_from_json(model_dir)
        batch_to_iptm = {
            k: pairs["iptm__A_B"] for k, pairs in af3_pair_iptm.items() if "iptm__A_B" in pairs
        }

    records: list[dict[str, Any]] = []
    for _, row in cdf.iterrows():
        row_dict = row.to_dict()
        if "pae_interface" not in row_dict:
            continue
        min_pae = row_dict.get("min_pae_interface")
        if model_name == "af3" and "min_pae_interface_af3" in row_dict:
            min_pae = row_dict["min_pae_interface_af3"]
        row_iptm = row_dict.get("iptm")
        batch_idx: int | None = None
        if row_dict.get("batch_idx") is not None and pd.notna(row_dict.get("batch_idx")):
            batch_idx = int(row_dict["batch_idx"])
            if batch_idx in batch_to_iptm:
                row_iptm = batch_to_iptm[batch_idx]
        rec: dict[str, Any] = {
            "batch_idx": row_dict.get("batch_idx"),
            "structure_path": None,
            "luxr": name,
            "ahl": lig,
            "luxr_ahl": luxr_ahl,
            "pae_interface": row_dict.get("pae_interface"),
            "min_pae_interface": min_pae,
            "iptm": row_iptm,
            "seed": row_dict.get("seed"),
            "model": model_name,
        }
        _copy_extra_metrics(row_dict, rec)
        if batch_idx is not None:
            if batch_idx in rf3_pair_extras:
                for key, value in rf3_pair_extras[batch_idx].items():
                    rec.setdefault(key, value)
                if batch_idx in batch_to_iptm:
                    rec["iptm__A_B"] = batch_to_iptm[batch_idx]
            if batch_idx in af3_pair_iptm:
                rec.update(af3_pair_iptm[batch_idx])
        records.append(rec)

    if model_name == "boltz2" and "model" in cdf.columns:
        for _, row in cdf.iterrows():
            row_dict = row.to_dict()
            if (
                str(row_dict.get("model", "")).lower() == "boltz2affinity"
                and "affinity_probability_binary" in row_dict
            ):
                affinity_rec: dict[str, Any] = {
                    "batch_idx": row_dict.get("batch_idx"),
                    "structure_path": None,
                    "luxr": name,
                    "ahl": lig,
                    "luxr_ahl": luxr_ahl,
                    "pae_interface": None,
                    "min_pae_interface": None,
                    "iptm": None,
                    "seed": None,
                    "model": "boltz2affinity",
                }
                for key, value in row_dict.items():
                    if "affinity" in key:
                        affinity_rec[key] = value
                records.append(affinity_rec)
    return records


def collect_records(
    basepath: Path,
    af3_basepath: Path | None = None,
    af3_iptm_source: Literal["base", "json"] = "json",
) -> pd.DataFrame:
    """Collect all benchmark records from basepath (and optional af3_basepath) into one DataFrame."""
    paths = [p for p in basepath.glob("*") if "_to_" not in p.name]
    dfs: list[pd.DataFrame] = []
    for path in tqdm(paths, desc="Collecting benchmark records"):
        if not path.is_dir():
            continue
        name_to_confs = collect_all_from_basepath(path, af3_basepath=af3_basepath)
        subdirs = {
            model_dir.parent.parent.parent.name
            for name in name_to_confs
            for lig in name_to_confs[name]
            for model_dir in name_to_confs[name][lig]
        }
        for subdir in subdirs:
            for luxr in name_to_confs:
                records: list[dict[str, Any]] = []
                for lig in name_to_confs[luxr]:
                    for model_dir in name_to_confs[luxr][lig]:
                        if model_dir.parent.parent.parent.name != subdir:
                            continue
                        records.extend(
                            records_from_model_dir(
                                luxr, lig, model_dir, af3_iptm_source=af3_iptm_source
                            )
                        )
                if not records:
                    continue
                df = pd.DataFrame(records)
                if "structure_path" in df.columns:
                    df["structure_path"] = df["structure_path"].apply(
                        lambda x: str(x) if x is not None else None
                    )
                dfs.append(df)
    if not dfs:
        raise RuntimeError("No benchmark records were collected.")
    return pd.concat(dfs, ignore_index=True)
