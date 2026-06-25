# CVD Machine-Log Monitoring & Equipment Fault Detection System

## Overview

This project is a Python and Streamlit dashboard for monitoring and analyzing synthetic CVD equipment machine logs. It simulates a single-wafer CVD chamber, generates machine telemetry, detects abnormal equipment behavior, maps fault patterns to likely root causes, and recommends troubleshooting actions.


## What I Built

The dashboard has two workflows:

### Current Run Monitoring

A live synthetic CVD run that streams one machine-telemetry row per dashboard refresh.

It shows:

* Current recipe step
* Live sensor values
* Equipment trend charts
* Current alarms
* Root-cause diagnosis
* Downtime risk score
* Maintenance recommendation

### Previous Run Analysis

A completed-run analysis page for historical CVD logs stored in `data/simulated_tool_data.csv`.

For each selected run, the app shows:

* Raw machine log
* Refined analysis data
* Recipe step segmentation
* Deposition-window stability
* Setpoint tracking
* Abnormal-run diagnosis

## Machine Telemetry

Each row includes:

* `run_id`
* `timestamp`
* `recipe_step`
* `susceptor_temp`
* `chamber_pressure`
* `precursor_flow`
* `carrier_flow`
* `throttle_valve_position`
* `pump_vibration`
* `pump_motor_current`
* recipe setpoints
* `tool_state`
* `fault_type`
* `alarm_code`

Recipe steps:

* Idle
* Pumpdown
* Stabilization
* Deposition
* Purge
* Vent

## Analysis Pipeline

```text
Raw CVD machine log
        ↓
Organize by run and recipe step
        ↓
Compare actual values to recipe setpoints
        ↓
Calculate deposition stability
        ↓
Detect alarms and abnormal behavior
        ↓
Identify likely root cause
        ↓
Recommend troubleshooting action
```

## Faults Detected

The system detects:

* Susceptor temperature drift
* Chamber pressure control faults
* MFC / precursor flow drift
* Dry pump degradation

## Tech Stack

* Python
* pandas
* NumPy
* scikit-learn
* Streamlit
* Plotly

## How to Run

```bash
pip install -r requirements.txt
python src/simulate_data.py
streamlit run app.py
```

The app regenerates `data/simulated_tool_data.csv` if the file is missing or outdated.

## Project Structure

```text
MachineHealthTest/
├── app.py
├── README.md
├── requirements.txt
├── data/
│   └── simulated_tool_data.csv
├── outputs/
│   ├── alarm_log.csv
│   └── maintenance_report.csv
└── src/
    ├── anomaly_detection.py
    ├── metrics.py
    ├── root_cause_engine.py
    ├── run_analysis.py
    ├── simulate_data.py
    └── utils.py
```

