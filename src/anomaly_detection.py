import numpy as np
import pandas as pd

from src.utils import ACTUAL_SENSOR_COLUMNS, ALARM_LOG_PATH, clean_sensor_data, ensure_directories


def _during(df: pd.DataFrame, step: str) -> pd.Series:
    return df["recipe_step"].eq(step)


def add_equipment_errors(df: pd.DataFrame) -> pd.DataFrame:
    detected = df.copy()
    detected["temperature_error"] = detected["susceptor_temp"] - detected["susceptor_temp_setpoint"]
    detected["pressure_error"] = detected["chamber_pressure"] - detected["chamber_pressure_setpoint"]
    detected["precursor_flow_error"] = detected["precursor_flow"] - detected["precursor_flow_setpoint"]
    detected["carrier_flow_error"] = detected["carrier_flow"] - detected["carrier_flow_setpoint"]
    return detected


def add_equipment_alarms(df: pd.DataFrame) -> pd.DataFrame:
    detected = df.copy()
    deposition = _during(detected, "Deposition")
    stabilization = _during(detected, "Stabilization")

    detected["temperature_alarm"] = deposition & detected["temperature_error"].abs().gt(3.0)
    detected["pressure_alarm"] = deposition & detected["pressure_error"].abs().gt(0.15)
    detected["precursor_flow_alarm"] = deposition & detected["precursor_flow_error"].abs().gt(2.5)
    detected["carrier_flow_alarm"] = deposition & detected["carrier_flow_error"].abs().gt(10.0)
    detected["throttle_valve_alarm"] = (deposition | stabilization) & detected["throttle_valve_position"].gt(90.0)
    detected["pump_vibration_alarm"] = detected["pump_vibration"].gt(0.5)
    detected["pump_motor_current_alarm"] = detected["pump_motor_current"].gt(6.5)
    detected["pump_alarm"] = detected["pump_vibration_alarm"] | detected["pump_motor_current_alarm"]
    return detected


def add_rolling_features(df: pd.DataFrame, window: int = 30) -> pd.DataFrame:
    detected = df.copy()
    min_periods = max(5, window // 3)

    for column in ACTUAL_SENSOR_COLUMNS:
        detected[f"{column}_rolling_avg"] = (
            detected[column].rolling(window=window, min_periods=min_periods).mean()
        )
        detected[f"{column}_rolling_std"] = (
            detected[column].rolling(window=window, min_periods=min_periods).std().fillna(0)
        )
        detected[f"{column}_slope"] = detected[column].diff(periods=10).fillna(0) / 10

    deposition = _during(detected, "Deposition")
    detected["rolling_warning"] = (
        (deposition & detected["temperature_error"].rolling(window=window, min_periods=min_periods).mean().abs().gt(2.0))
        | (deposition & detected["pressure_error"].rolling(window=window, min_periods=min_periods).mean().abs().gt(0.10))
        | (deposition & detected["precursor_flow_error"].rolling(window=window, min_periods=min_periods).mean().abs().gt(1.8))
        | (detected["pump_vibration_rolling_avg"].gt(0.38))
        | (detected["pump_motor_current_rolling_avg"].gt(5.9))
    )
    return detected


def add_zscore_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    detected = df.copy()
    flags = []

    for column in ACTUAL_SENSOR_COLUMNS:
        std = detected[column].std()
        if std == 0 or np.isnan(std):
            detected[f"{column}_zscore"] = 0.0
        else:
            detected[f"{column}_zscore"] = (detected[column] - detected[column].mean()) / std
        flags.append(detected[f"{column}_zscore"].abs() > 3.5)

    detected["zscore_anomaly"] = np.logical_or.reduce(flags) if flags else False
    return detected


def add_alarm_type(df: pd.DataFrame) -> pd.DataFrame:
    detected = df.copy()
    alarm_map = [
        ("Temperature Control Alarm", "temperature_alarm"),
        ("Pressure Control Alarm", "pressure_alarm"),
        ("Precursor Flow Tracking Alarm", "precursor_flow_alarm"),
        ("Carrier Flow Tracking Alarm", "carrier_flow_alarm"),
        ("Throttle Valve Saturation Alarm", "throttle_valve_alarm"),
        ("Pump Vibration Alarm", "pump_vibration_alarm"),
        ("Pump Motor Current Alarm", "pump_motor_current_alarm"),
        ("Statistical Equipment Telemetry Anomaly", "zscore_anomaly"),
    ]

    def labels_for(row: pd.Series) -> str:
        labels = [label for label, column in alarm_map if bool(row.get(column, False))]
        if not labels and bool(row.get("rolling_warning", False)):
            labels.append("Rolling Equipment Drift Warning")
        return "; ".join(labels) if labels else "None"

    detected["alarm_type"] = detected.apply(labels_for, axis=1)
    return detected


def detect_anomalies(df: pd.DataFrame, save: bool = True) -> pd.DataFrame:
    detected = clean_sensor_data(df)
    detected = add_equipment_errors(detected)
    detected = add_equipment_alarms(detected)
    detected = add_rolling_features(detected)
    detected = add_zscore_anomalies(detected)
    detected = add_alarm_type(detected)

    critical_alarm = (
        detected["temperature_alarm"]
        | detected["pressure_alarm"]
        | detected["precursor_flow_alarm"]
        | detected["carrier_flow_alarm"]
        | detected["throttle_valve_alarm"]
        | detected["pump_alarm"]
    )
    warning_alarm = (
        detected["rolling_warning"]
        | detected["zscore_anomaly"]
        | (detected.get("fault_type", "Normal") != "Normal")
    )

    detected["overall_status"] = np.select(
        [critical_alarm, warning_alarm],
        ["Critical", "Warning"],
        default="Normal",
    )

    if save:
        ensure_directories()
        detected[detected["overall_status"] != "Normal"].to_csv(ALARM_LOG_PATH, index=False)

    return detected
