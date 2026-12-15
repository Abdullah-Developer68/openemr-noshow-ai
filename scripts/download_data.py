"""Download the public 'Medical Appointment No Shows' dataset and verify it.

Source: Kaggle, joniarroba/noshowappointments (110,527 appointments,
Vitoria, Brazil, 2016; licence CC BY-NC-SA 4.0). Kaggle requires a login,
so a public GitHub LFS mirror of the identical file is used and checked
against a fixed SHA-256 digest.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

URL = (
    "https://media.githubusercontent.com/media/TokoniK/exploratory-data-analysis/HEAD/"
    "data/Database_No_show_appointments/noshowappointments-kagglev2-may-2016.csv"
)
# Public dataset checksum, not a secret.
# pragma: allowlist nextline secret
SHA256 = "9132d3e7d0246617df9041d3764f20ad6f08e7b0d9f0997fa254fc5e52eda27d"
TARGET = Path(__file__).resolve().parents[1] / "data" / "raw" / "KaggleV2-May-2016.csv"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if not TARGET.exists():
        print(f"Downloading {URL}")
        urllib.request.urlretrieve(URL, TARGET)  # noqa: S310 - fixed https URL
    digest = sha256(TARGET)
    if digest != SHA256:
        print(f"Checksum mismatch: {digest}", file=sys.stderr)
        return 1
    print(f"OK {TARGET.name} sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
