def add_history(df: pd.DataFrame) -> pd.DataFrame:
    """Count each patient's earlier appointments whose outcome was known at booking.

    An earlier appointment counts only if its appointment day is strictly
    before the day the current appointment was booked; this avoids leaking
    outcomes that the receptionist could not have known.
    """
    df = df.copy()
    prior_appts = np.zeros(len(df), dtype=int)
    prior_ns = np.zeros(len(df), dtype=int)
    booked = df["scheduled_day"].dt.normalize().to_numpy()
    for _, idx in df.groupby("patient_id").indices.items():
        if len(idx) == 1:
            continue
        days = df["appointment_day"].to_numpy()[idx]
        outcomes = df["no_show"].to_numpy()[idx]
        order = np.argsort(days, kind="stable")
        sorted_days = days[order]
        cum_ns = np.concatenate([[0], np.cumsum(outcomes[order])])
        known = np.searchsorted(sorted_days, booked[idx], side="left")
        prior_appts[idx] = known
        prior_ns[idx] = cum_ns[known]
    df["prior_appointments"] = prior_appts
    df["prior_no_shows"] = prior_ns
    return df
