"""Expand illustrative scores into the five-sample AF3 and RF3 output layouts."""

import csv
import json
import sys
from pathlib import Path


def main(output: Path) -> None:
    output.mkdir()
    with Path(__file__).with_name("scores.csv").open() as scores:
        for row in csv.DictReader(scores):
            for model in ("AF3", "RF3"):
                name = f"DEMO_{row['AHLid']}"
                for idx in range(5):
                    sample = f"seed-1_sample-{idx}"
                    folder = output / model / "chunk0" / name / sample
                    folder.mkdir(parents=True)
                    prefix = f"{name}_{sample}"
                    # The organizer stages the CIF. This example only consumes scores.
                    (folder / f"{prefix}_model.cif").write_text("data_illustrative_placeholder\n")
                    score = round(float(row[model.lower()]) - (4 - idx) / 100, 2)
                    pae = [[0, 2], [2, 0]]
                    if model == "AF3":
                        confidence = {"pae": pae, "token_chain_ids": ["A", "B"]}
                        (folder / f"{prefix}_confidences.json").write_text(json.dumps(confidence))
                        summary = {"chain_pair_iptm": [[1, score], [score, 1]], "chain_pair_pae_min": pae}
                    else:
                        summary = {"iptm": score, "chain_pair_pae": pae, "chain_pair_pae_min": pae}
                    (folder / f"{prefix}_summary_confidences.json").write_text(json.dumps(summary))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
