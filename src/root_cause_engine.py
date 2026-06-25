import pandas as pd


NORMAL_ACTION = "No action required."
NORMAL_IMPACT = "Machine telemetry remains within expected CVD equipment operating limits."


def _diagnosis(root_cause: str, action: str, severity: str, subsystem: str, impact: str, pm: str) -> pd.Series:
    return pd.Series(
        {
            "likely_root_cause": root_cause,
            "recommended_action": action,
            "severity": severity,
            "likely_subsystem": subsystem,
            "process_impact": impact,
            "preventive_maintenance": pm,
        }
    )


def diagnose_row(row: pd.Series) -> pd.Series:
    severity = row.get("overall_status", "Normal")
    if severity == "Normal":
        return _diagnosis(
            "Normal operation",
            NORMAL_ACTION,
            "Normal",
            "None",
            NORMAL_IMPACT,
            "Continue routine CVD machine-log monitoring.",
        )

    high_pressure_error = bool(row.get("pressure_alarm", False)) or abs(row.get("pressure_error", 0)) > 0.12
    high_throttle = bool(row.get("throttle_valve_alarm", False)) or row.get("throttle_valve_position", 0) > 88
    normal_pump_current = row.get("pump_motor_current", 0) < 5.8
    low_precursor = bool(row.get("precursor_flow_alarm", False)) and row.get("precursor_flow_error", 0) < 0
    temp_error = bool(row.get("temperature_alarm", False)) or abs(row.get("temperature_error", 0)) > 2.5
    high_pump_vibration = bool(row.get("pump_vibration_alarm", False)) or row.get("pump_vibration", 0) > 0.42
    high_pump_current = bool(row.get("pump_motor_current_alarm", False)) or row.get("pump_motor_current", 0) > 6.2
    fault_type = row.get("fault_type", "Normal")

    if high_pressure_error and high_throttle:
        return _diagnosis(
            "Pressure-control instability, pump degradation, or foreline restriction",
            "Inspect dry pump performance, foreline restriction, throttle valve behavior, and pressure sensor.",
            severity,
            "Pressure control and vacuum exhaust",
            "Pressure tracking error can indicate unstable chamber control and reduced recipe repeatability.",
            "Review throttle valve saturation events and dry pump service history.",
        )
    if high_pressure_error and normal_pump_current:
        return _diagnosis(
            "Vacuum leak, pressure sensor drift, or chamber seal issue",
            "Check chamber seals, leak rate, door O-ring, and pressure sensor calibration.",
            severity,
            "Chamber vacuum control",
            "Pressure error can reduce equipment control margin during the deposition step.",
            "Add leak-rate check and pressure gauge calibration to the next PM activity.",
        )
    if low_precursor or fault_type == "MFC / Precursor Flow Drift":
        return _diagnosis(
            "MFC drift, gas delivery restriction, valve issue, or line blockage",
            "Check MFC readback, gas bottle pressure, valve state, and precursor line restriction.",
            severity,
            "Gas delivery",
            "Precursor flow tracking error indicates unstable recipe delivery from machine telemetry.",
            "Trend MFC command/readback and inspect gas delivery hardware.",
        )
    if temp_error or fault_type == "Susceptor Temperature Drift":
        return _diagnosis(
            "Heater control instability, cooling loop degradation, thermocouple drift, or susceptor thermal issue",
            "Check heater zones, cooling water flow, thermocouple calibration, and susceptor condition.",
            severity,
            "Thermal control",
            "Temperature tracking error indicates reduced thermal control margin.",
            "Schedule heater-zone balance check and cooling-loop flow verification.",
        )
    if high_pump_vibration and high_pump_current:
        return _diagnosis(
            "Dry pump bearing wear, pump load increase, or exhaust restriction",
            "Inspect pump vibration trend, motor current trend, exhaust path, and service interval.",
            severity,
            "Dry pump",
            "Pump mechanical indicators are elevated and may increase downtime risk.",
            "Plan dry pump inspection and compare vibration/current trends to baseline.",
        )
    if severity != "Normal" and fault_type != "Normal":
        return _diagnosis(
            fault_type,
            "Review equipment telemetry against recipe setpoints and inspect the affected subsystem.",
            severity,
            "CVD equipment module",
            "Machine telemetry shows abnormal drift that may affect recipe repeatability or maintenance risk.",
            "Keep the tool under observation and schedule targeted inspection if the trend persists.",
        )

    return _diagnosis(
        "CVD equipment drift warning",
        "Review rolling telemetry trends, recent recipe transitions, and equipment qualification data.",
        severity,
        "Equipment monitoring",
        "A statistical drift warning may indicate early movement away from the normal machine baseline.",
        "Continue trending and add targeted checks if the warning repeats across recipe cycles.",
    )


def add_root_cause_analysis(df: pd.DataFrame) -> pd.DataFrame:
    diagnosed = df.copy()
    diagnosis = diagnosed.apply(diagnose_row, axis=1)
    return pd.concat([diagnosed, diagnosis], axis=1)
