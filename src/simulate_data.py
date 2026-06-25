import numpy as np
import pandas as pd

try:
    from src.utils import DATA_PATH, RECIPE_STEPS, ensure_directories
except ModuleNotFoundError:
    from utils import DATA_PATH, RECIPE_STEPS, ensure_directories


STEP_DURATIONS = {
    "Idle": 20,
    "Pumpdown": 20,
    "Stabilization": 25,
    "Deposition": 70,
    "Purge": 25,
    "Vent": 20,
}

RUN_FAULTS = [
    ("RUN_001", "Normal"),
    ("RUN_002", "Normal"),
    ("RUN_003", "Normal"),
    ("RUN_004", "Susceptor Temperature Drift"),
    ("RUN_005", "Pressure Control Fault"),
    ("RUN_006", "MFC / Precursor Flow Drift"),
    ("RUN_007", "Dry Pump Degradation"),
    ("RUN_008", "Pressure Control Fault"),
]

FAULT_WINDOWS = {
    "Susceptor Temperature Drift": (190, 340),
    "Pressure Control Fault": (430, 575),
    "MFC / Precursor Flow Drift": (660, 790),
    "Dry Pump Degradation": (850, 1010),
}

SEVERITY_MULTIPLIER = {
    "Low": 0.45,
    "Medium": 0.75,
    "High": 1.0,
}


def _cycle_position(index: int) -> tuple[str, float]:
    cycle_length = sum(STEP_DURATIONS.values())
    position = index % cycle_length
    elapsed = 0
    for step in RECIPE_STEPS:
        duration = STEP_DURATIONS[step]
        if position < elapsed + duration:
            return step, (position - elapsed) / max(duration - 1, 1)
        elapsed += duration
    return "Idle", 0.0


def _setpoints_for_step(step: str, progress: float) -> dict:
    if step == "Idle":
        return {
            "susceptor_temp_setpoint": 120.0,
            "chamber_pressure_setpoint": 760.0,
            "precursor_flow_setpoint": 0.0,
            "carrier_flow_setpoint": 0.0,
        }
    if step == "Pumpdown":
        return {
            "susceptor_temp_setpoint": 120.0 + 300.0 * progress,
            "chamber_pressure_setpoint": 760.0 - 758.0 * progress,
            "precursor_flow_setpoint": 0.0,
            "carrier_flow_setpoint": 80.0,
        }
    if step == "Stabilization":
        return {
            "susceptor_temp_setpoint": 425.0,
            "chamber_pressure_setpoint": 2.0,
            "precursor_flow_setpoint": 0.0,
            "carrier_flow_setpoint": 200.0,
        }
    if step == "Deposition":
        return {
            "susceptor_temp_setpoint": 425.0,
            "chamber_pressure_setpoint": 2.0,
            "precursor_flow_setpoint": 50.0,
            "carrier_flow_setpoint": 200.0,
        }
    if step == "Purge":
        return {
            "susceptor_temp_setpoint": 400.0,
            "chamber_pressure_setpoint": 2.1,
            "precursor_flow_setpoint": 0.0,
            "carrier_flow_setpoint": 350.0,
        }
    return {
        "susceptor_temp_setpoint": 120.0,
        "chamber_pressure_setpoint": 760.0,
        "precursor_flow_setpoint": 0.0,
        "carrier_flow_setpoint": 0.0,
    }


def _base_row(step: str, progress: float, rng: np.random.Generator) -> dict:
    setpoints = _setpoints_for_step(step, progress)
    throttle = 5.0
    pump_vibration = 0.18 + rng.normal(0, 0.012)
    pump_current = 4.8 + rng.normal(0, 0.12)

    if step == "Idle":
        throttle = 5.0 + rng.normal(0, 0.4)
        tool_state = "Standby"
    elif step == "Pumpdown":
        throttle = 76.0 + rng.normal(0, 2.0)
        pump_current += 0.35
        tool_state = "Running"
    elif step == "Stabilization":
        throttle = 48.0 + rng.normal(0, 1.5)
        pump_current += 0.2
        tool_state = "Running"
    elif step == "Deposition":
        throttle = 45.0 + rng.normal(0, 1.7)
        pump_current += 0.25
        tool_state = "Running"
    elif step == "Purge":
        throttle = 58.0 + rng.normal(0, 2.0)
        pump_current += 0.2
        tool_state = "Running"
    else:
        throttle = 12.0 + rng.normal(0, 0.8)
        tool_state = "Standby"

    return {
        "recipe_step": step,
        "susceptor_temp": setpoints["susceptor_temp_setpoint"] + rng.normal(0, 0.9),
        "chamber_pressure": max(0.05, setpoints["chamber_pressure_setpoint"] + rng.normal(0, 0.025 if step in {"Stabilization", "Deposition", "Purge"} else 2.0)),
        "precursor_flow": max(0.0, setpoints["precursor_flow_setpoint"] + rng.normal(0, 0.7 if step == "Deposition" else 0.04)),
        "carrier_flow": max(0.0, setpoints["carrier_flow_setpoint"] + rng.normal(0, 2.8 if step in {"Deposition", "Purge", "Stabilization"} else 0.5)),
        "throttle_valve_position": float(np.clip(throttle, 0, 100)),
        "pump_vibration": max(0.01, pump_vibration),
        "pump_motor_current": max(0.0, pump_current),
        "tool_state": tool_state,
        "alarm_code": "NONE",
        **setpoints,
    }


def _apply_fault(row: dict, fault_type: str, severity: str, age: int) -> dict:
    multiplier = SEVERITY_MULTIPLIER.get(severity, 0.75)
    deposition = row["recipe_step"] == "Deposition"
    controlled_pressure_step = row["recipe_step"] in {"Stabilization", "Deposition"}

    if fault_type == "Susceptor Temperature Drift":
        drift = min(age / 80, 1.0) * 8.0 * multiplier
        row["susceptor_temp"] += drift
        row["alarm_code"] = "TEMP_DRIFT"
    elif fault_type == "Pressure Control Fault" and controlled_pressure_step:
        row["chamber_pressure"] += (0.18 + 0.16 * np.sin(age / 4)) * multiplier
        row["throttle_valve_position"] += 45.0 * multiplier
        row["alarm_code"] = "PRESS_CTRL"
    elif fault_type == "MFC / Precursor Flow Drift" and deposition:
        row["precursor_flow"] -= min(age / 70, 1.0) * 9.0 * multiplier
        row["alarm_code"] = "MFC_DRIFT"
    elif fault_type == "Dry Pump Degradation":
        row["pump_vibration"] += min(age / 100, 1.0) * 0.48 * multiplier
        row["pump_motor_current"] += min(age / 100, 1.0) * 2.4 * multiplier
        if controlled_pressure_step:
            row["chamber_pressure"] += 0.12 * multiplier
            row["throttle_valve_position"] += 25.0 * multiplier
        row["alarm_code"] = "PUMP_DEGRADE"

    row["fault_type"] = fault_type
    return row


def generate_cvd_row(
    index: int,
    timestamp,
    fault_type: str = "Normal",
    severity: str = "Medium",
    seed: int = 42,
    fault_age: int | None = None,
) -> dict:
    rng = np.random.default_rng(seed + index)
    step, progress = _cycle_position(index)
    row = _base_row(step, progress, rng)
    row["timestamp"] = timestamp
    row["run_id"] = "LIVE_RUN"
    row["fault_type"] = "Normal"

    if fault_type != "Normal":
        row = _apply_fault(row, fault_type, severity, fault_age if fault_age is not None else index)

    if row["alarm_code"] != "NONE":
        row["tool_state"] = "Degraded"

    return {
        "timestamp": row["timestamp"],
        "run_id": row["run_id"],
        "recipe_step": row["recipe_step"],
        "susceptor_temp": round(row["susceptor_temp"], 2),
        "chamber_pressure": round(row["chamber_pressure"], 4),
        "precursor_flow": round(row["precursor_flow"], 2),
        "carrier_flow": round(row["carrier_flow"], 2),
        "throttle_valve_position": round(float(np.clip(row["throttle_valve_position"], 0, 100)), 2),
        "pump_vibration": round(row["pump_vibration"], 4),
        "pump_motor_current": round(row["pump_motor_current"], 2),
        "susceptor_temp_setpoint": round(row["susceptor_temp_setpoint"], 2),
        "chamber_pressure_setpoint": round(row["chamber_pressure_setpoint"], 4),
        "precursor_flow_setpoint": round(row["precursor_flow_setpoint"], 2),
        "carrier_flow_setpoint": round(row["carrier_flow_setpoint"], 2),
        "tool_state": row["tool_state"],
        "fault_type": row["fault_type"],
        "alarm_code": row["alarm_code"],
    }


def generate_tool_data(minutes: int = 1200, seed: int = 42) -> pd.DataFrame:
    """Generate a legacy single historical CVD machine-log run."""
    timestamps = pd.date_range("2026-01-01 00:00:00", periods=minutes, freq="min")
    rows = []

    for index, timestamp in enumerate(timestamps):
        fault_type = "Normal"
        fault_age = 0
        for fault, (start, end) in FAULT_WINDOWS.items():
            if start <= index < end:
                fault_type = fault
                fault_age = index - start
                break

        row = generate_cvd_row(
            index,
            timestamp,
            fault_type=fault_type,
            severity="High" if fault_type != "Normal" else "Medium",
            seed=seed + index,
            fault_age=fault_age,
        )
        row["run_id"] = "RUN_001"
        rows.append(row)

    return pd.DataFrame(rows)


def generate_completed_runs(run_count: int = 8, seed: int = 42) -> pd.DataFrame:
    """Generate multiple completed CVD machine-log runs for analysis."""
    rows = []
    start_time = pd.Timestamp("2026-01-01 06:00:00")

    for run_number, (run_id, fault_type) in enumerate(RUN_FAULTS[:run_count]):
        run_start = start_time + pd.Timedelta(hours=run_number * 4)
        for index in range(sum(STEP_DURATIONS.values())):
            step_fault = fault_type if fault_type != "Normal" and index >= STEP_DURATIONS["Idle"] else "Normal"
            row = generate_cvd_row(
                index=index,
                timestamp=run_start + pd.Timedelta(minutes=index),
                fault_type=step_fault,
                severity="High" if step_fault != "Normal" else "Medium",
                seed=seed + run_number * 1000,
                fault_age=max(0, index - STEP_DURATIONS["Idle"]),
            )
            row["run_id"] = run_id
            rows.append(row)

    return pd.DataFrame(rows)


def save_tool_data(minutes: int = 1200, seed: int = 42) -> pd.DataFrame:
    ensure_directories()
    df = generate_completed_runs(seed=seed)
    df.to_csv(DATA_PATH, index=False)
    return df


if __name__ == "__main__":
    output = save_tool_data()
    print(f"Saved {len(output)} CVD machine-log rows to {DATA_PATH}")
