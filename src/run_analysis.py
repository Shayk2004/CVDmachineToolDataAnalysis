import numpy as np
import pandas as pd


DEPOSITION_SETPOINTS = {
    "susceptor_temp": {"setpoint": 425.0, "tolerance": 3.0, "unit": "C"},
    "chamber_pressure": {"setpoint": 2.0, "tolerance": 0.15, "unit": "Torr"},
    "precursor_flow": {"setpoint": 50.0, "tolerance": 2.5, "unit": "sccm"},
    "carrier_flow": {"setpoint": 200.0, "tolerance": 10.0, "unit": "sccm"},
}

SETPOINT_COLUMN_MAP = {
    "susceptor_temp": "susceptor_temp_setpoint",
    "chamber_pressure": "chamber_pressure_setpoint",
    "precursor_flow": "precursor_flow_setpoint",
    "carrier_flow": "carrier_flow_setpoint",
}

STABILITY_SIGNALS = [
    "susceptor_temp",
    "chamber_pressure",
    "precursor_flow",
    "carrier_flow",
    "throttle_valve_position",
    "pump_vibration",
    "pump_motor_current",
]


def _prepare_run(run_df: pd.DataFrame) -> pd.DataFrame:
    prepared = run_df.copy()
    prepared["timestamp"] = pd.to_datetime(prepared["timestamp"])
    return prepared.sort_values("timestamp").reset_index(drop=True)


def segment_recipe_steps(run_df: pd.DataFrame) -> pd.DataFrame:
    run = _prepare_run(run_df)
    segment_id = run["recipe_step"].ne(run["recipe_step"].shift()).cumsum()
    segments = []

    for _, segment in run.groupby(segment_id):
        start_time = segment["timestamp"].iloc[0]
        end_time = segment["timestamp"].iloc[-1]
        duration_seconds = max((end_time - start_time).total_seconds(), 0)
        segments.append(
            {
                "recipe_step": segment["recipe_step"].iloc[0],
                "start_time": start_time,
                "end_time": end_time,
                "duration_seconds": round(duration_seconds, 1),
                "duration_minutes": round(duration_seconds / 60, 2),
                "row_count": len(segment),
            }
        )

    return pd.DataFrame(segments)


def _slope_per_minute(deposition: pd.DataFrame, signal: str) -> float:
    if len(deposition) < 2:
        return 0.0
    elapsed = (
        deposition["timestamp"].sub(deposition["timestamp"].iloc[0]).dt.total_seconds() / 60
    ).to_numpy()
    values = deposition[signal].to_numpy(dtype=float)
    if np.allclose(elapsed, elapsed[0]):
        return 0.0
    return round(float(np.polyfit(elapsed, values, 1)[0]), 5)


def calculate_deposition_stability(run_df: pd.DataFrame) -> pd.DataFrame:
    run = _prepare_run(run_df)
    deposition = run[run["recipe_step"].eq("Deposition")].copy()
    rows = []

    for signal in [column for column in STABILITY_SIGNALS if column in deposition.columns]:
        if deposition.empty:
            rows.append(
                {
                    "signal": signal,
                    "mean": np.nan,
                    "standard_deviation": np.nan,
                    "min": np.nan,
                    "max": np.nan,
                    "drift_slope_per_minute": np.nan,
                }
            )
            continue

        rows.append(
            {
                "signal": signal,
                "mean": round(float(deposition[signal].mean()), 4),
                "standard_deviation": round(float(deposition[signal].std(ddof=0)), 4),
                "min": round(float(deposition[signal].min()), 4),
                "max": round(float(deposition[signal].max()), 4),
                "drift_slope_per_minute": _slope_per_minute(deposition, signal),
            }
        )

    return pd.DataFrame(rows)


def compare_to_setpoints(run_df: pd.DataFrame) -> pd.DataFrame:
    run = _prepare_run(run_df)
    deposition = run[run["recipe_step"].eq("Deposition")].copy()
    rows = []

    for signal, config in DEPOSITION_SETPOINTS.items():
        setpoint_column = SETPOINT_COLUMN_MAP[signal]
        hardcoded_setpoint = config["setpoint"]
        tolerance = config["tolerance"]

        if deposition.empty or signal not in deposition.columns:
            setpoint = hardcoded_setpoint
            mean_actual = np.nan
            average_error = np.nan
            max_absolute_error = np.nan
            percent_time_out = np.nan
            status = "No Data"
        else:
            setpoints = deposition[setpoint_column] if setpoint_column in deposition.columns else hardcoded_setpoint
            error = deposition[signal] - setpoints
            outside = error.abs() > tolerance
            setpoint = round(float(np.mean(setpoints)), 4) if hasattr(setpoints, "__len__") else hardcoded_setpoint
            mean_actual = round(float(deposition[signal].mean()), 4)
            average_error = round(float(error.mean()), 4)
            max_absolute_error = round(float(error.abs().max()), 4)
            percent_time_out = round(float(outside.mean() * 100), 2)
            if percent_time_out <= 5:
                status = "Pass"
            elif percent_time_out <= 20:
                status = "Warning"
            else:
                status = "Fail"

        rows.append(
            {
                "signal": signal,
                "setpoint": setpoint,
                "tolerance": tolerance,
                "unit": config["unit"],
                "mean_actual": mean_actual,
                "average_error": average_error,
                "max_absolute_error": max_absolute_error,
                "percent_time_out_of_limit": percent_time_out,
                "status": status,
            }
        )

    return pd.DataFrame(rows)


def _setpoint_percent(setpoint_df: pd.DataFrame, signal: str) -> float:
    row = setpoint_df[setpoint_df["signal"].eq(signal)]
    if row.empty:
        return 0.0
    value = row["percent_time_out_of_limit"].iloc[0]
    return 0.0 if pd.isna(value) else float(value)


def _stability_slope(stability_df: pd.DataFrame, signal: str) -> float:
    row = stability_df[stability_df["signal"].eq(signal)]
    if row.empty:
        return 0.0
    value = row["drift_slope_per_minute"].iloc[0]
    return 0.0 if pd.isna(value) else float(value)


def _stability_mean(stability_df: pd.DataFrame, signal: str) -> float:
    row = stability_df[stability_df["signal"].eq(signal)]
    if row.empty:
        return 0.0
    value = row["mean"].iloc[0]
    return 0.0 if pd.isna(value) else float(value)


def identify_abnormal_run(run_df: pd.DataFrame, stability_df: pd.DataFrame, setpoint_df: pd.DataFrame) -> dict:
    pressure_out = _setpoint_percent(setpoint_df, "chamber_pressure")
    precursor_out = _setpoint_percent(setpoint_df, "precursor_flow")
    temp_slope = _stability_slope(stability_df, "susceptor_temp")
    pump_vibration = _stability_mean(stability_df, "pump_vibration")
    pump_current = _stability_mean(stability_df, "pump_motor_current")

    if pressure_out > 20:
        return {
            "run_status": "Abnormal",
            "main_issue": "Chamber pressure outside deposition control limits",
            "likely_root_cause": "Pressure-control instability, throttle valve issue, pump degradation, foreline restriction, or vacuum leak",
            "process_impact": "Reduced chamber pressure-control margin and possible run-to-run equipment repeatability issue",
            "recommended_action": "Review throttle valve behavior, pump load, foreline pressure, and leak indicators",
            "evidence": f"Chamber pressure was outside deposition limits for {pressure_out:.1f}% of the deposition window.",
        }
    if precursor_out > 20:
        return {
            "run_status": "Abnormal",
            "main_issue": "Precursor flow did not track deposition setpoint",
            "likely_root_cause": "MFC drift, precursor delivery restriction, valve issue, or line blockage",
            "process_impact": "Unstable machine gas-delivery telemetry during recipe execution",
            "recommended_action": "Check MFC calibration, gas bottle pressure, valve state, and precursor line restriction",
            "evidence": f"Precursor flow was outside deposition limits for {precursor_out:.1f}% of the deposition window.",
        }
    if abs(temp_slope) > 0.15:
        return {
            "run_status": "Warning",
            "main_issue": "Susceptor temperature drift during deposition",
            "likely_root_cause": "Heater instability, cooling-loop degradation, thermocouple drift, or susceptor thermal issue",
            "process_impact": "Reduced thermal-control stability during recipe execution",
            "recommended_action": "Check heater zones, cooling flow, thermocouple calibration, and susceptor condition",
            "evidence": f"Susceptor temperature drift slope was {temp_slope:.3f} C/min during deposition.",
        }
    if pump_vibration > 0.38 and pump_current > 5.9:
        return {
            "run_status": "Abnormal" if pump_vibration > 0.5 or pump_current > 6.5 else "Warning",
            "main_issue": "Pump mechanical health indicators elevated",
            "likely_root_cause": "Dry pump bearing wear, pump load increase, or exhaust restriction",
            "process_impact": "Possible pressure instability and increased downtime risk",
            "recommended_action": "Inspect dry pump vibration trend, motor current, foreline restriction, and service interval",
            "evidence": f"Deposition pump vibration averaged {pump_vibration:.3f} g and current averaged {pump_current:.2f} A.",
        }

    return {
        "run_status": "Normal",
        "main_issue": "No major abnormality detected",
        "likely_root_cause": "Normal equipment variation",
        "process_impact": "No major equipment risk detected from available machine logs",
        "recommended_action": "No immediate maintenance action required",
        "evidence": "Deposition setpoint tracking and stability metrics stayed within analysis rules.",
    }


def analyze_completed_run(run_df: pd.DataFrame) -> dict:
    step_segments = segment_recipe_steps(run_df)
    deposition_stability = calculate_deposition_stability(run_df)
    setpoint_tracking = compare_to_setpoints(run_df)
    diagnosis = identify_abnormal_run(run_df, deposition_stability, setpoint_tracking)
    return {
        "step_segments": step_segments,
        "deposition_stability": deposition_stability,
        "setpoint_tracking": setpoint_tracking,
        "diagnosis": diagnosis,
    }
