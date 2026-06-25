import numpy as np
import pandas as pd

from src.utils import MAINTENANCE_REPORT_PATH, ensure_directories


def calculate_risk_score(row: pd.Series) -> float:
    deposition = row.get("recipe_step") == "Deposition"
    temp_risk = np.clip(abs(row.get("temperature_error", 0)) / 6, 0, 1) * 25 if deposition else 0
    pressure_risk = np.clip(abs(row.get("pressure_error", 0)) / 0.35, 0, 1) * 25 if deposition else 0
    precursor_risk = np.clip(abs(row.get("precursor_flow_error", 0)) / 8, 0, 1) * 15 if deposition else 0
    carrier_risk = np.clip(abs(row.get("carrier_flow_error", 0)) / 25, 0, 1) * 10 if deposition else 0
    throttle_risk = np.clip((row["throttle_valve_position"] - 70) / 25, 0, 1) * 10
    pump_risk = (
        np.clip((row["pump_vibration"] - 0.18) / 0.42, 0, 1) * 10
        + np.clip((row["pump_motor_current"] - 4.8) / 1.9, 0, 1) * 5
    )
    return round(float(temp_risk + pressure_risk + precursor_risk + carrier_risk + throttle_risk + pump_risk), 1)


def classify_risk(score: float) -> str:
    if score <= 30:
        return "Normal"
    if score <= 60:
        return "Warning"
    if score <= 80:
        return "High Risk"
    return "Critical"


def _most_common_alarm_type(df: pd.DataFrame) -> str:
    alarms = df.loc[df["alarm_type"].ne("None"), "alarm_type"]
    if alarms.empty:
        return "None"

    counts = {}
    for alarm_list in alarms:
        for alarm in str(alarm_list).split("; "):
            counts[alarm] = counts.get(alarm, 0) + 1
    return max(counts, key=counts.get) if counts else "None"


def _mean_time_between_alarms_minutes(df: pd.DataFrame) -> float:
    alarm_times = pd.to_datetime(df.loc[df["overall_status"] != "Normal", "timestamp"])
    if len(alarm_times) < 2:
        return 0.0
    return round(float(alarm_times.diff().dropna().dt.total_seconds().mean() / 60), 1)


def calculate_equipment_metrics(df: pd.DataFrame, save: bool = True) -> dict:
    if df.empty:
        return {
            "tool_availability": 0,
            "total_alarm_count": 0,
            "critical_alarm_count": 0,
            "warning_alarm_count": 0,
            "mean_time_between_alarms": 0,
            "downtime_risk_score": 0,
            "downtime_risk_class": "Normal",
            "most_common_alarm_type": "None",
            "most_likely_current_root_cause": "Normal operation",
            "most_likely_cvd_fault": "Normal",
            "process_impact": "No data available.",
        }

    total_minutes = len(df)
    critical_count = int((df["overall_status"] == "Critical").sum())
    warning_count = int((df["overall_status"] == "Warning").sum())
    total_alarm_count = int((df["overall_status"] != "Normal").sum())
    uptime_minutes = total_minutes - critical_count
    availability = uptime_minutes / total_minutes if total_minutes else 0

    enriched = df.copy()
    enriched["downtime_risk_score"] = enriched.apply(calculate_risk_score, axis=1)
    enriched["downtime_risk_class"] = enriched["downtime_risk_score"].apply(classify_risk)
    current = enriched.iloc[-1]
    abnormal = enriched[enriched["overall_status"] != "Normal"]
    meaningful = abnormal[abnormal["likely_root_cause"].ne("Normal operation")]
    root_source = meaningful.iloc[-1] if not meaningful.empty else (abnormal.iloc[-1] if not abnormal.empty else current)

    metrics = {
        "tool_availability": round(availability * 100, 2),
        "total_alarm_count": total_alarm_count,
        "critical_alarm_count": critical_count,
        "warning_alarm_count": warning_count,
        "mean_time_between_alarms": _mean_time_between_alarms_minutes(enriched),
        "downtime_risk_score": float(current["downtime_risk_score"]),
        "downtime_risk_class": current["downtime_risk_class"],
        "most_common_alarm_type": _most_common_alarm_type(enriched),
        "most_likely_current_root_cause": root_source.get("likely_root_cause", "Normal operation"),
        "most_likely_cvd_fault": (
            root_source.get("fault_type", "Normal")
            if root_source.get("fault_type", "Normal") != "Normal"
            else root_source.get("likely_root_cause", "Normal operation")
        ),
        "process_impact": root_source.get("process_impact", "Equipment impact not classified."),
    }

    if save:
        ensure_directories()
        pd.DataFrame([metrics]).to_csv(MAINTENANCE_REPORT_PATH, index=False)

    return metrics
