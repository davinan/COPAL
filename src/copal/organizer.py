"""Move freshly produced AF3/Boltz2/RF3 outputs into a hierarchical
predictions store, keeping a JSON log of bytes saved/deleted per run.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
from typing import Literal

from copal.prediction_path_managers import AF3PathManager, Boltz2PathManager, RF3PathManager

StoreLayout = Literal["flat", "chunked"]
VALID_LAYOUTS: tuple[StoreLayout, ...] = ("flat", "chunked")


def split_pair_name(name: str) -> tuple[str, str]:
    """Split `<receptor>_<ligand>` into `(receptor, ligand)`, preserving case.

    Handles receptors containing underscores (e.g. `LasR_demo_3OC8`,
    `metha_001a_ahl03`, `METHA_001A_HEHEAA_V2`) identically for organizer
    staging and score collection.
    """
    upper = name.upper()
    receptor, sep, ligand = name.rpartition("_")
    if not sep:
        return name, ""
    for marker in ("_AHL", "_HEHEAA"):
        idx = upper.find(marker)
        if idx != -1:
            receptor = name[:idx]
            break
    return receptor, ligand


class Organizer:
    def __init__(
        self,
        manager_dict,
        dst_dir,
        log_path: Path | None = None,
        layout: StoreLayout = "flat",
        chunk_size: int = 200,
    ):
        if layout not in VALID_LAYOUTS:
            raise ValueError(f"layout must be one of {VALID_LAYOUTS}, got {layout!r}")
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        self.manager_dict = manager_dict
        self.dst_dir = Path(dst_dir)
        self.log_path = log_path
        self.layout: StoreLayout = layout
        self.chunk_size = chunk_size

    def load_log(self):
        if self.log_path is None or not self.log_path.exists():
            return {}
        with open(self.log_path) as fh:
            return json.load(fh)

    def save_log(self, data):
        if self.log_path is None:
            return
        with open(self.log_path, "w") as fh:
            json.dump(data, fh)

    @staticmethod
    def _split_name(name: str) -> tuple[str, str]:
        return split_pair_name(name)

    def get_range_string(self, name: str, batch_size: int | None = None) -> str:
        """Return the top-level bucket directory under `dst_dir`.

        - ``layout="flat"`` (default): always returns ``"all"``.
        - ``layout="chunked"``: buckets numeric-suffix IDs (legacy 5-char prefix
          followed by digits) into ``<start>_to_<end>`` directories of size
          ``chunk_size``; other names fall back to ``"all"``.
        """
        if self.layout == "flat":
            return "all"
        size = self.chunk_size if batch_size is None else batch_size
        suffix = name[5:]
        if len(name) > 5 and suffix.isdigit():
            batch_id = int(suffix)
            i = batch_id // size
            return f"{size * i}_to_{size * i + size - 1}"
        return "all"

    def organize(self, stage_only: bool = False):
        curr_log = self.load_log()
        time_string = datetime.now().strftime("%H:%M %Y-%m-%d")
        curr_log[time_string] = {}

        for manager_name, manager in self.manager_dict.items():
            curr_log[time_string][manager_name] = {}
            count = 0
            save_sum = 0.0
            delete_sum = 0.0
            t0 = time.time()
            print(f"Organizing: {manager_name}")

            for chunk, name in manager.pred_dir_iter():
                count += 1
                ok, org = manager.get(chunk, name)
                if stage_only:
                    print(f"name: {name} ok: {ok}")
                    continue

                to_delete = org.get("to_delete", [])
                to_delete_mb = org.get("to_delete_total_MB", 0.0)
                if self.check_moved(manager_name, name) and to_delete:
                    self.delete_files(to_delete)
                    delete_sum += to_delete_mb / 1024

                if ok:
                    save_sum += org["saving_total_MB"] / 1024
                    delete_sum += to_delete_mb / 1024
                    self.move_structures(manager_name, name, org["structures_to_save"])
                    self.move_confidences(manager_name, name, org["confidence_to_save"])
                    if self.check_moved(manager_name, name):
                        self.delete_files(to_delete)

                if count % 100 == 1:
                    curr_log[time_string][manager_name].update({
                        "saved_GB": save_sum,
                        "deleted_GB": delete_sum,
                        "processed": count,
                        "time_elapsed_min": f"{(time.time() - t0) / 60:.2f} minutes",
                    })
                    self.save_log(curr_log)

            curr_log[time_string][manager_name].update({
                "saved_GB": save_sum,
                "deleted_GB": delete_sum,
                "processed": count,
                "time_elapsed_min": f"{(time.time() - t0) / 60:.2f} minutes",
            })
            self.save_log(curr_log)
            print("Organize_status:")
            print(curr_log[time_string][manager_name])
            print("*" * 100)

    def delete_files(self, file_list):
        for file in file_list:
            if Path(file).exists():
                os.remove(file)

    def check_moved(self, model_name, name):
        luxr_name, _ahl = self._split_name(name)
        chunk_name = self.get_range_string(luxr_name)
        struct_dir = self.dst_dir / chunk_name / luxr_name.upper() / "structures" / name / model_name
        conf_dir = self.dst_dir / chunk_name / luxr_name.upper() / "confidences" / name / model_name
        if not conf_dir.exists() or not struct_dir.exists():
            return False
        return any(struct_dir.iterdir()) and any(conf_dir.iterdir())

    def _move_into(self, model_name, name, file_list, kind):
        luxr_name, _ahl = self._split_name(name)
        chunk_name = self.get_range_string(luxr_name)
        dest = self.dst_dir / chunk_name / luxr_name.upper() / kind / name / model_name
        dest.mkdir(parents=True, exist_ok=True)
        for file in file_list:
            shutil.move(str(file), str(dest / Path(file).name))

    def move_structures(self, model_name, name, file_list):
        self._move_into(model_name, name, file_list, "structures")

    def move_confidences(self, model_name, name, file_list):
        self._move_into(model_name, name, file_list, "confidences")


def main(argv: list[str] | None = None) -> None:
    parser = ArgumentParser(description="Organize raw model predictions into a hierarchical store.")
    parser.add_argument("--pred-dir", type=Path, required=True,
                        help="Root containing AF3/, Boltz2/, RF3/ subdirs from inference.")
    parser.add_argument("--dst-dir", type=Path, required=True,
                        help="Destination root for organized predictions.")
    parser.add_argument("--log-path", type=Path, default=None,
                        help="Optional JSON log path for run statistics.")
    parser.add_argument("--models", default="boltz2,af3,rf3",
                        help="Comma-separated subset of {boltz2,af3,rf3} to organize.")
    parser.add_argument("--layout", choices=VALID_LAYOUTS, default="flat",
                        help="Store layout: 'flat' (under all/, default) or 'chunked' "
                             "(legacy numeric range buckets).")
    parser.add_argument("--chunk-size", type=int, default=200,
                        help="Bucket size when --layout=chunked (default 200).")
    parser.add_argument("--stage-only", action="store_true")
    args = parser.parse_args(argv)

    factory = {
        "af3": lambda p: AF3PathManager(p / "AF3"),
        "boltz2": lambda p: Boltz2PathManager(p / "Boltz2"),
        "rf3": lambda p: RF3PathManager(p / "RF3"),
    }
    selected = [m.strip() for m in args.models.split(",") if m.strip()]
    man_dict = {m: factory[m](args.pred_dir) for m in selected}
    Organizer(
        man_dict,
        args.dst_dir,
        args.log_path,
        layout=args.layout,
        chunk_size=args.chunk_size,
    ).organize(stage_only=args.stage_only)


if __name__ == "__main__":
    main()
