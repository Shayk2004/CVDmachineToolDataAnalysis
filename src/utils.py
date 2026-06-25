from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DATA_PATH = DATA_DIR / "simulated_tool_data.csv"
ALARM_LOG_PATH = OUTPUTS_DIR / "alarm_log.csv"
MAINTENANCE_REPORT_PATH = OUTPUTS_DIR / "maintenance_report.csv"


RECIPE_STEPS = [
    "Idle",
    "Pumpdown",
    "Stabilization",
    "Deposition",
    "Purge",
    "Vent",
]

ACTUAL_SENSOR_COLUMNS = [
    "susceptor_temp",
    "chamber_pressure",
    "precursor_flow",
    "carrier_flow",
    "throttle_valve_position",
    "pump_vibration",
    "pump_motor_current",
]

SETPOINT_COLUMNS = [
    "susceptor_temp_setpoint",
    "chamber_pressure_setpoint",
    "precursor_flow_setpoint",
    "carrier_flow_setpoint",
]

CVD_SENSOR_COLUMNS = [*ACTUAL_SENSOR_COLUMNS, *SETPOINT_COLUMNS]
SENSOR_COLUMNS = CVD_SENSOR_COLUMNS

RAW_MACHINE_LOG_COLUMNS = [
    "timestamp",
    "run_id",
    "recipe_step",
    *ACTUAL_SENSOR_COLUMNS,
    *SETPOINT_COLUMNS,
    "tool_state",
    "fault_type",
    "alarm_code",
]

REQUIRED_CVD_COLUMNS = RAW_MACHINE_LOG_COLUMNS


def ensure_directories() -> None:
    """Create project output directories when they do not already exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def has_cvd_schema(df) -> bool:
    return all(column in df.columns for column in REQUIRED_CVD_COLUMNS)


def clean_sensor_data(df):
    """Sort timestamps and fill missing CVD equipment telemetry conservatively."""
    cleaned = df.copy()
    if "timestamp" in cleaned.columns:
        cleaned["timestamp"] = cleaned["timestamp"].astype("datetime64[ns]")
        cleaned = cleaned.sort_values("timestamp").reset_index(drop=True)

    for column in CVD_SENSOR_COLUMNS:
        if column in cleaned.columns:
            cleaned[column] = cleaned[column].ffill().bfill()

    defaults = {
        "run_id": "LIVE_RUN",
        "recipe_step": "Idle",
        "fault_type": "Normal",
        "tool_state": "Running",
        "alarm_code": "NONE",
    }
    for column, value in defaults.items():
        if column in cleaned.columns:
            cleaned[column] = cleaned[column].fillna(value)

    return cleaned
