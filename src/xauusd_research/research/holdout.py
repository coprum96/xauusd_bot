"""One-shot hold-out lock. Preset must be frozen (and PASS) before running."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pandas as pd

from xauusd_research.config import Paths
from xauusd_research.strategies.base import Preset, file_content_hash


class HoldoutLockError(RuntimeError):
    pass


class PresetNotFrozenError(RuntimeError):
    pass


def _git_commit() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except Exception:
        return "UNKNOWN"


def frozen_path(preset_name: str) -> Path:
    return Paths().frozen_dir / f"{preset_name}.json"


def _preset_has_pass_verdict(preset_name: str) -> bool:
    """Require a saved report with an explicit PASS verdict for this preset."""
    paths = Paths()
    preset_report = paths.reports_dir / preset_name / "report.md"
    summary = paths.reports_dir / "summary.md"
    pattern = re.compile(rf"###\s+{re.escape(preset_name)}\s+—\s+\*\*PASS\*\*|##\s+Verdict:\s+\*\*PASS\*\*")
    for path in (preset_report, summary):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if path == preset_report and "**PASS**" in text and "Verdict" in text:
            return True
        if path == summary and pattern.search(text):
            return True
        # summary line form: ### name — **PASS**
        if f"### {preset_name} — **PASS**" in text:
            return True
    return False


def freeze_preset(preset: Preset) -> Path:
    if not _preset_has_pass_verdict(preset.name):
        raise HoldoutLockError(
            f"refusing to freeze {preset.name!r}: no PASS verdict in reports/ "
            f"(expected reports/{preset.name}/report.md or reports/summary.md). "
            "Only PASS presets may be frozen for hold-out."
        )
    paths = Paths()
    paths.frozen_dir.mkdir(parents=True, exist_ok=True)
    path = frozen_path(preset.name)
    payload = {
        "preset": preset.to_dict(),
        "params_hash": preset.params_hash(),
        "frozen_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "git_commit": _git_commit(),
        "required_verdict": "PASS",
    }
    preset_file = paths.presets_dir / f"{preset.name}.json"
    if preset_file.is_file():
        payload["config_file_hash"] = file_content_hash(preset_file)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def load_frozen(preset_name: str) -> dict:
    path = frozen_path(preset_name)
    if not path.is_file():
        raise PresetNotFrozenError(
            f"preset {preset_name!r} is not frozen; freeze it before xau-holdout "
            f"(expected {path})"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _already_ran(preset_name: str, params_hash: str) -> bool:
    path = Paths().holdout_log
    if not path.is_file():
        return False
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("preset") == preset_name or row.get("params_hash") == params_hash:
            return True
    return False


def assert_can_run_holdout(preset_name: str) -> tuple[Preset, dict]:
    frozen = load_frozen(preset_name)
    preset = Preset(**frozen["preset"])
    paths = Paths()
    preset_file = paths.presets_dir / f"{preset_name}.json"
    if preset_file.is_file() and frozen.get("config_file_hash"):
        if file_content_hash(preset_file) != frozen["config_file_hash"]:
            raise HoldoutLockError(
                f"preset file {preset_file} changed after freeze; re-freeze deliberately if intended"
            )
    if _already_ran(preset_name, preset.params_hash()):
        raise HoldoutLockError(
            f"hold-out already used for preset={preset_name!r} or params_hash={preset.params_hash()}. "
            "Refusing a second run (no bypass)."
        )
    return preset, frozen


def write_holdout_log_entry(*, preset: Preset, extra: dict | None = None) -> None:
    paths = Paths()
    paths.state_dir.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "preset": preset.name,
        "params_hash": preset.params_hash(),
        "git_commit": _git_commit(),
    }
    if extra:
        entry.update(extra)
    with paths.holdout_log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, default=str) + "\n")
