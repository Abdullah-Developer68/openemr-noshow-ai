"""Per-age-band review thresholds (error analysis Table 19 group 5, risk register R-06).

The file is written by scripts/calibrate_thresholds.py from the validation split.
It can only move the LOW/MEDIUM boundary (review_low) for a band. The HIGH /
overbooking boundary (review_high) is never read from this file.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

# (band name, lowest age, highest age or None for no upper limit), both ends inclusive.
AGE_BANDS: tuple[tuple[str, int, int | None], ...] = (
    ("0-12", 0, 12),
    ("13-35", 13, 35),
    ("36-64", 36, 64),
    ("65+", 65, None),
)
BAND_NAMES: tuple[str, ...] = tuple(name for name, _, _ in AGE_BANDS)
CALIBRATION_SPLIT = "validation"


class AgeThresholdError(ValueError):
    """The threshold file exists but must not be used."""


def age_band(age: int) -> str | None:
    """Name of the band that contains this age, or None for an impossible (negative) age."""
    for name, low, high in AGE_BANDS:
        if age >= low and (high is None or age <= high):
            return name
    return None


def band_definitions() -> dict[str, list[int | None]]:
    """The bands in the JSON form stored in the threshold file."""
    return {name: [low, high] for name, low, high in AGE_BANDS}


@dataclass(frozen=True)
class AgeThresholds:
    review_low: dict[str, float]  # band name -> LOW/MEDIUM boundary
    model_version: str  # the model whose scores were calibrated
    source: str = ""

    def for_age(self, age: int | None, model_version: str) -> tuple[str, float] | None:
        """(band, review_low) for this patient, or None if the global threshold applies."""
        if age is None or model_version != self.model_version:
            return None
        band = age_band(age)
        if band is None or band not in self.review_low:
            return None
        return band, self.review_low[band]


def load_age_thresholds(path: str, review_high: float) -> AgeThresholds | None:
    """Load the optional threshold file.

    Returns None when no path is configured (feature off).
    Raises AgeThresholdError when a configured file is missing, unreadable or invalid,
    so the service logs why it is using the global threshold (A4 edit: the tool's
    draft returned None for a missing file, which hid a wrong path silently).
    """
    if not path.strip():
        return None
    file = Path(path.strip())
    try:
        if not file.exists():
            raise AgeThresholdError(f"{file.name}: file not found")
        text = file.read_text(encoding="utf-8")
    except (OSError, ValueError) as exc:
        raise AgeThresholdError(f"{file.name}: cannot read file ({exc})") from exc
    try:
        data = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise AgeThresholdError(f"{file.name}: not valid JSON ({exc})") from exc
    return parse_age_thresholds(data, review_high, source=file.name)


def parse_age_thresholds(data: object, review_high: float, source: str = "") -> AgeThresholds:
    """Validate the decoded JSON document. Raises AgeThresholdError with a clear reason."""
    where = source or "age threshold file"
    if not isinstance(data, dict):
        raise AgeThresholdError(f"{where}: expected a JSON object")
    if data.get("split") != CALIBRATION_SPLIT:
        raise AgeThresholdError(
            f"{where}: 'split' must be {CALIBRATION_SPLIT!r}, got {data.get('split')!r}"
        )
    version = data.get("model_version")
    if not isinstance(version, str) or not version.strip():
        raise AgeThresholdError(f"{where}: 'model_version' must be a non-empty string")
    if data.get("bands") != band_definitions():
        raise AgeThresholdError(
            f"{where}: 'bands' must be exactly {json.dumps(band_definitions())}"
        )
    thresholds = _check_thresholds(data.get("thresholds"), review_high, where)
    return AgeThresholds(thresholds, version, source)


def _check_thresholds(raw: object, review_high: float, where: str) -> dict[str, float]:
    if not isinstance(raw, dict):
        raise AgeThresholdError(f"{where}: 'thresholds' must be an object of band -> number")
    missing = [band for band in BAND_NAMES if band not in raw]
    if missing:
        raise AgeThresholdError(f"{where}: missing threshold for age band(s) {missing}")
    unknown = sorted(str(band) for band in raw if band not in BAND_NAMES)
    if unknown:
        raise AgeThresholdError(f"{where}: unknown age band(s) {unknown}")
    return {band: _check_value(band, raw[band], review_high, where) for band in BAND_NAMES}


def _check_value(band: str, value: object, review_high: float, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise AgeThresholdError(f"{where}: threshold for band {band} is not a number: {value!r}")
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise AgeThresholdError(f"{where}: threshold for band {band} is outside 0-1: {number}")
    if number > review_high:
        raise AgeThresholdError(
            f"{where}: threshold for band {band} ({number}) is above review_high ({review_high})"
        )
    return number
