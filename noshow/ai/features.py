"""Feature engineering shared by training, evaluation and live inference.

Only de-identified attributes are used. Neighbourhood (a geographic unit
smaller than a state, i.e. a HIPAA Safe Harbor identifier) is deliberately
excluded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "age",
    "is_female",
    "lead_days",
    "weekday",
    "scholarship",
    "hypertension",
    "diabetes",
    "alcoholism",
    "handicap",
    "sms_received",
    "prior_appointments",
    "prior_no_shows",
]

RAW_COLUMNS = {
    "PatientId": "patient_id",
    "AppointmentID": "appointment_id",
    "Gender": "gender",
    "ScheduledDay": "scheduled_day",
    "AppointmentDay": "appointment_day",
    "Age": "age",
    "Neighbourhood": "neighbourhood",
    "Scholarship": "scholarship",
    "Hipertension": "hypertension",
    "Diabetes": "diabetes",
    "Alcoholism": "alcoholism",
    "Handcap": "handicap",
    "SMS_received": "sms_received",
    "No-show": "no_show",
}


def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path).rename(columns=RAW_COLUMNS)
    df["scheduled_day"] = pd.to_datetime(df["scheduled_day"], utc=True)
    df["appointment_day"] = pd.to_datetime(df["appointment_day"], utc=True)
    df["no_show"] = (df["no_show"] == "Yes").astype(int)
    return df


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop rows that are impossible at booking time. Returns the report of drops."""
    lead = (df["appointment_day"].dt.normalize() - df["scheduled_day"].dt.normalize()).dt.days
    report = {
        "negative_lead_time": int((lead < 0).sum()),
        "negative_age": int((df["age"] < 0).sum()),
    }
    keep = (lead >= 0) & (df["age"] >= 0)
    return df.loc[keep].copy(), report


def add_history(df: pd.DataFrame) -> pd.DataFrame:
    """Count each patient's earlier appointments whose outcome was known at booking.

    An earlier appointment counts only if its appointment day is strictly
    before the day the current appointment was booked; this avoids leaking
    outcomes that the receptionist could not have known.
    """
    df = df.copy()
    prior_appts = np.zeros(len(df), dtype=int)
    prior_ns = np.zeros(len(df), dtype=int)
    # Convert columns to arrays ONCE; the first draft did this inside the loop,
    # which made the function O(rows x patients) and it never finished.
    booked = df["scheduled_day"].dt.normalize().to_numpy()
    appt_days = df["appointment_day"].to_numpy()
    outcomes_all = df["no_show"].to_numpy()
    for idx in df.groupby("patient_id").indices.values():
        if len(idx) == 1:
            continue
        days = appt_days[idx]
        order = np.argsort(days, kind="stable")
        sorted_days = days[order]
        cum_ns = np.concatenate([[0], np.cumsum(outcomes_all[idx][order])])
        known = np.searchsorted(sorted_days, booked[idx], side="left")
        prior_appts[idx] = known
        prior_ns[idx] = cum_ns[known]
    df["prior_appointments"] = prior_appts
    df["prior_no_shows"] = prior_ns
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["lead_days"] = (
        df["appointment_day"].dt.normalize() - df["scheduled_day"].dt.normalize()
    ).dt.days
    df["weekday"] = df["appointment_day"].dt.day_of_week
    df["is_female"] = (df["gender"] == "F").astype(int)
    df["handicap"] = (df["handicap"] > 0).astype(int)
    return df


def prepare(path: str) -> tuple[pd.DataFrame, dict[str, int]]:
    df, report = clean(load_raw(path))
    df = build_features(add_history(df))
    return df, report


def time_split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Chronological split on the appointment day (no shuffling across time)."""
    day = df["appointment_day"].dt.strftime("%Y-%m-%d")
    return {
        "train": df[day <= "2016-05-19"],
        "validation": df[(day >= "2016-05-20") & (day <= "2016-05-31")],
        "test": df[day >= "2016-06-01"],
    }
