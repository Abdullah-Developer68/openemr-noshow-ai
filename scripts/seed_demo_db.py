"""Create a demo OpenEMR-like database from the public dataset.

Patients are the dataset's own anonymous records; names and phone numbers are
placeholders ("Patient", "P-<n>") so that the privacy tests can check that
such fields never reach the model or the logs.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

from noshow.ai.features import load_raw
from noshow.data.repository import Repository

ROOT = Path(__file__).resolve().parents[1]


def seed(repo: Repository, n_patients: int = 300, seed: int = 7) -> list[int]:
    df = load_raw(str(ROOT / "data" / "raw" / "KaggleV2-May-2016.csv"))
    counts = df.groupby("patient_id").size()
    regulars = counts[counts >= 3].sample(n=n_patients, random_state=seed).index
    repo.add_user(1, "front.desk", "receptionist")
    repo.add_user(2, "nurse.review", "reviewer")
    repo.add_user(3, "admin", "admin")
    repo.add_user(7, "dr.provider", "provider")
    pids = []
    today = date.today()
    for n, patient_id in enumerate(regulars, start=1001):
        rows = df[df["patient_id"] == patient_id].sort_values("appointment_day")
        first = rows.iloc[0]
        dob = today - timedelta(days=int(first["age"]) * 365 + 180)
        repo.add_patient(
            pid=n,
            fname="Patient",
            lname=f"P-{n}",
            DOB=dob.isoformat(),
            sex=first["gender"],
            phone_cell="0300-0000000",
            postal_code="00000",
            scholarship=int(first["scholarship"]),
            hypertension=int(first["hypertension"]),
            diabetes=int(first["diabetes"]),
            alcoholism=int(first["alcoholism"]),
            handicap=int(first["handicap"]),
        )
        # Replay the patient's history as past appointments with known outcomes.
        for k, (_, row) in enumerate(rows.iterrows()):
            past_day = today - timedelta(days=60 - k * 7)
            eid = repo.insert_appointment(
                n, 7, past_day, "09:00", "follow-up", True, status="Completed"
            )
            repo.add_feedback(eid, "No-Show" if row["no_show"] else "Arrived")
        pids.append(n)
    return pids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=str(ROOT / "data" / "openemr_sim.sqlite3"))
    parser.add_argument("--patients", type=int, default=300)
    args = parser.parse_args()
    Path(args.db).unlink(missing_ok=True)
    repo = Repository(args.db)
    repo.conn.execute("PRAGMA synchronous = OFF")  # demo data only: faster bulk load
    pids = seed(repo, args.patients)
    print(f"Seeded {len(pids)} patients into {Path(args.db).name} (pid {pids[0]}..{pids[-1]})")


if __name__ == "__main__":
    main()
