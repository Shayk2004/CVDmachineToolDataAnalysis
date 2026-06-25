import time

import pandas as pd
import plotly.express as px
import streamlit as st

from src.anomaly_detection import detect_anomalies
from src.metrics import calculate_equipment_metrics
from src.root_cause_engine import add_root_cause_analysis
from src.run_analysis import DEPOSITION_SETPOINTS, analyze_completed_run
from src.simulate_data import generate_cvd_row, save_tool_data
from src.utils import DATA_PATH, RAW_MACHINE_LOG_COLUMNS, has_cvd_schema


st.set_page_config(page_title="CVD Chamber Monitoring", layout="wide")

FAULT_OPTIONS = [
    "Normal",
    "Susceptor Temperature Drift",
    "Pressure Control Fault",
    "MFC / Precursor Flow Drift",
    "Dry Pump Degradation",
]
SPEED_SECONDS = {"Slow": 3.0, "Normal": 1.5, "Fast": 0.5}
LIVE_BUFFER_LIMIT = 450
LIVE_SCHEMA_VERSION = "equipment_logs_v1"
TRACE_SIGNALS = [
    ("susceptor_temp", "Susceptor Temperature (C)"),
    ("chamber_pressure", "Chamber Pressure (Torr)"),
    ("precursor_flow", "Precursor Flow (sccm)"),
    ("carrier_flow", "Carrier Flow (sccm)"),
    ("throttle_valve_position", "Throttle Valve Position (%)"),
    ("pump_vibration", "Pump Vibration (g)"),
    ("pump_motor_current", "Pump Motor Current (A)"),
]

REFINED_ANALYSIS_COLUMNS = [
    "timestamp",
    "recipe_step",
    "temperature_error",
    "pressure_error",
    "precursor_flow_error",
    "carrier_flow_error",
    "temperature_alarm",
    "pressure_alarm",
    "precursor_flow_alarm",
    "carrier_flow_alarm",
    "throttle_valve_alarm",
    "pump_alarm",
    "overall_status",
    "likely_root_cause",
    "recommended_action",
]


@st.cache_data
def load_historical_data(cache_version: str = "equipment_logs_v1") -> pd.DataFrame:
    if not DATA_PATH.exists():
        save_tool_data()

    raw = pd.read_csv(DATA_PATH)
    if not has_cvd_schema(raw):
        raw = save_tool_data()

    detected = detect_anomalies(raw, save=True)
    return add_root_cause_analysis(detected)


def reset_live_state() -> None:
    st.session_state.live_buffer = []
    st.session_state.live_index = 0
    st.session_state.live_fault_age = 0
    st.session_state.live_fault_signature = None
    st.session_state.live_schema_version = LIVE_SCHEMA_VERSION


def append_live_row(fault_type: str, severity: str) -> pd.DataFrame:
    if "live_buffer" not in st.session_state or st.session_state.get("live_schema_version") != LIVE_SCHEMA_VERSION:
        reset_live_state()

    signature = (fault_type, severity)
    if st.session_state.live_fault_signature != signature:
        st.session_state.live_fault_signature = signature
        st.session_state.live_fault_age = 0

    row = generate_cvd_row(
        index=st.session_state.live_index,
        timestamp=pd.Timestamp.now().floor("s"),
        fault_type=fault_type,
        severity=severity,
        seed=1000,
        fault_age=st.session_state.live_fault_age,
    )
    st.session_state.live_buffer.append(row)
    st.session_state.live_buffer = st.session_state.live_buffer[-LIVE_BUFFER_LIMIT:]
    st.session_state.live_index += 1
    if fault_type != "Normal":
        st.session_state.live_fault_age += 1

    raw = pd.DataFrame(st.session_state.live_buffer)
    detected = detect_anomalies(raw, save=False)
    return add_root_cause_analysis(detected)


def evidence_for(row: pd.Series) -> str:
    return (
        f"step {row['recipe_step']}; "
        f"susceptor {row['susceptor_temp']:.1f} C; "
        f"pressure {row['chamber_pressure']:.3f} Torr; "
        f"precursor {row['precursor_flow']:.1f} sccm; "
        f"carrier {row['carrier_flow']:.1f} sccm; "
        f"throttle {row['throttle_valve_position']:.1f}%; "
        f"pump vibration {row['pump_vibration']:.3f} g; "
        f"pump current {row['pump_motor_current']:.1f} A; "
        f"alarm code {row.get('alarm_code', 'NONE')}; "
        f"alarms: {row.get('alarm_type', 'None')}"
    )


def maintenance_recommendation(status: str, root_cause: str, risk_class: str, pm: str) -> str:
    if status == "Critical" or risk_class == "Critical":
        return f"Tool is Critical. Prioritize response for {root_cause.lower()}. {pm}"
    if status == "Warning" or risk_class in {"Warning", "High Risk"}:
        return f"Tool is in Warning status. Schedule CVD chamber inspection for {root_cause.lower()} within 24 hours. {pm}"
    return "CVD chamber is operating normally. Continue routine monitoring and preventive maintenance."


def render_line_chart(df: pd.DataFrame, column: str, label: str, color: str = "overall_status") -> None:
    fig = px.line(df, x="timestamp", y=column, color=color, labels={column: label})
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)


def summarize_runs(df: pd.DataFrame) -> pd.DataFrame:
    if "run_id" not in df.columns:
        raise ValueError("Historical CVD data is missing run_id. Regenerate the completed-run CSV.")

    rows = []
    for run_id, run in df.groupby("run_id", sort=True):
        abnormal = run[run["overall_status"] != "Normal"]
        fault_values = [value for value in run["fault_type"].unique() if value != "Normal"]
        rows.append(
            {
                "run_id": run_id,
                "start_time": run["timestamp"].min(),
                "end_time": run["timestamp"].max(),
                "duration_minutes": round(
                    (pd.to_datetime(run["timestamp"]).max() - pd.to_datetime(run["timestamp"]).min()).total_seconds() / 60,
                    2,
                ),
                "fault_type": fault_values[0] if fault_values else "Normal",
                "final_status": run["overall_status"].iloc[-1],
                "max_severity": "Critical" if (run["overall_status"] == "Critical").any() else ("Warning" if (run["overall_status"] == "Warning").any() else "Normal"),
                "alarm_count": len(abnormal),
            }
        )
    return pd.DataFrame(rows)


def render_current_run_page() -> None:
    st.title("Current Run Monitoring")
    st.caption("Live Simulation Mode")

    with st.sidebar:
        st.header("Live CVD Controls")
        fault_injection = st.selectbox("Fault Injection", FAULT_OPTIONS)
        fault_severity = st.select_slider("Fault Severity", options=["Low", "Medium", "High"], value="Medium")
        stream_speed = st.select_slider("Stream Speed", options=["Slow", "Normal", "Fast"], value="Normal")
        if st.button("Reset Simulation", use_container_width=True):
            reset_live_state()
            st.rerun()

    df = append_live_row(fault_injection, fault_severity)
    metrics = calculate_equipment_metrics(df, save=False)
    current = df.iloc[-1]
    abnormal = df[df["overall_status"] != "Normal"]
    latest_abnormal = abnormal.iloc[-1] if not abnormal.empty else current

    summary = st.columns(6)
    summary[0].metric("Current recipe step", current["recipe_step"])
    summary[1].metric("Current tool status", current["overall_status"])
    summary[2].metric("Downtime risk", f"{metrics['downtime_risk_score']:.1f}")
    summary[3].metric("Susceptor temp", f"{current['susceptor_temp']:.1f} C")
    summary[4].metric("Chamber pressure", f"{current['chamber_pressure']:.3f} Torr")
    summary[5].metric("Precursor flow", f"{current['precursor_flow']:.1f} sccm")

    st.subheader("Live CVD Sensor Trends")
    tabs = st.tabs(["Thermal", "Pressure", "Gas Delivery", "Pump"])
    with tabs[0]:
        render_line_chart(df, "susceptor_temp", "Susceptor Temperature (C)")
    with tabs[1]:
        render_line_chart(df, "chamber_pressure", "Chamber Pressure (Torr)")
        render_line_chart(df, "throttle_valve_position", "Throttle Valve Position (%)")
    with tabs[2]:
        render_line_chart(df, "precursor_flow", "Precursor Flow (sccm)")
        render_line_chart(df, "carrier_flow", "Carrier Flow (sccm)")
    with tabs[3]:
        render_line_chart(df, "pump_vibration", "Pump Vibration (g)")
        render_line_chart(df, "pump_motor_current", "Pump Motor Current (A)")

    st.subheader("Current Alarms")
    alarm_columns = ["timestamp", "recipe_step", "alarm_type", "severity", "likely_root_cause", "recommended_action", "process_impact"]
    st.dataframe(df.loc[df["overall_status"] != "Normal", alarm_columns].tail(120), use_container_width=True, hide_index=True)

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Root-Cause Panel")
        st.write(f"**Fault evidence:** {evidence_for(latest_abnormal)}")
        st.write(f"**Likely subsystem:** {latest_abnormal['likely_subsystem']}")
        st.write(f"**Likely root cause:** {latest_abnormal['likely_root_cause']}")
        st.write(f"**Process impact:** {latest_abnormal['process_impact']}")
        st.write(f"**Recommended troubleshooting action:** {latest_abnormal['recommended_action']}")
    with right:
        st.subheader("Maintenance Recommendation")
        st.info(
            maintenance_recommendation(
                current["overall_status"],
                latest_abnormal["likely_root_cause"],
                metrics["downtime_risk_class"],
                latest_abnormal["preventive_maintenance"],
            )
        )
        st.write(f"**Tool availability:** {metrics['tool_availability']:.2f}%")
        st.write(f"**Most common alarm type:** {metrics['most_common_alarm_type']}")
        st.write(f"**Live buffer rows:** {len(df)} / {LIVE_BUFFER_LIMIT}")

    time.sleep(SPEED_SECONDS[stream_speed])
    st.rerun()


def render_setpoint_band_chart(run_df: pd.DataFrame, signal: str) -> None:
    deposition = run_df[run_df["recipe_step"].eq("Deposition")].copy()
    if deposition.empty:
        st.info("No deposition rows available for setpoint chart.")
        return

    config = DEPOSITION_SETPOINTS[signal]
    setpoint_column = f"{signal}_setpoint"
    setpoint = deposition[setpoint_column] if setpoint_column in deposition.columns else config["setpoint"]
    tolerance = config["tolerance"]
    chart = deposition[["timestamp", signal]].copy()
    chart["setpoint"] = setpoint
    chart["upper_limit"] = chart["setpoint"] + tolerance
    chart["lower_limit"] = chart["setpoint"] - tolerance
    melted = chart.melt("timestamp", var_name="trace", value_name="value")
    fig = px.line(melted, x="timestamp", y="value", color="trace")
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)


def render_previous_runs_page() -> None:
    st.title("Previous Run Analysis")
    df = load_historical_data()
    if "run_id" not in df.columns:
        load_historical_data.clear()
        save_tool_data()
        df = load_historical_data()

    run_summary = summarize_runs(df)

    st.subheader("Run Selection")
    st.dataframe(run_summary, use_container_width=True, hide_index=True)

    selected_run_id = st.selectbox("Select Run ID", run_summary["run_id"].tolist())
    selected_run = df[df["run_id"].eq(selected_run_id)].copy()

    st.subheader("Raw Machine Log")
    raw_columns = [column for column in RAW_MACHINE_LOG_COLUMNS if column in selected_run.columns]
    st.dataframe(selected_run.loc[:, raw_columns].head(120), use_container_width=True, hide_index=True)

    st.subheader("Refined Analysis Data")
    refined_columns = [column for column in REFINED_ANALYSIS_COLUMNS if column in selected_run.columns]
    st.dataframe(selected_run.loc[:, refined_columns].head(120), use_container_width=True, hide_index=True)

    st.subheader("Sensor Traces For Selected Run")
    trace_view = st.radio("Trace View", ["Full Run", "Deposition Only"], horizontal=True)
    trace_df = selected_run if trace_view == "Full Run" else selected_run[selected_run["recipe_step"].eq("Deposition")]
    trace_tabs = st.tabs(["Temperature", "Pressure", "Gas", "Pump"])
    with trace_tabs[0]:
        render_line_chart(trace_df, "susceptor_temp", "Susceptor Temperature (C)", color="recipe_step")
    with trace_tabs[1]:
        render_line_chart(trace_df, "chamber_pressure", "Chamber Pressure (Torr)", color="recipe_step")
        render_line_chart(trace_df, "throttle_valve_position", "Throttle Valve Position (%)", color="recipe_step")
    with trace_tabs[2]:
        render_line_chart(trace_df, "precursor_flow", "Precursor Flow (sccm)", color="recipe_step")
        render_line_chart(trace_df, "carrier_flow", "Carrier Flow (sccm)", color="recipe_step")
    with trace_tabs[3]:
        render_line_chart(trace_df, "pump_vibration", "Pump Vibration (g)", color="recipe_step")
        render_line_chart(trace_df, "pump_motor_current", "Pump Motor Current (A)", color="recipe_step")

    if st.button("Analyze Run", type="primary"):
        st.session_state.analysis_run_id = selected_run_id
        st.session_state.analysis_result = analyze_completed_run(selected_run)

    if st.session_state.get("analysis_run_id") == selected_run_id and "analysis_result" in st.session_state:
        analysis = st.session_state.analysis_result
        diagnosis = analysis["diagnosis"]

        st.subheader("Run Analysis Summary")
        cards = st.columns(5)
        cards[0].metric("Run Status", diagnosis["run_status"])
        cards[1].metric("Main Issue", diagnosis["main_issue"])
        cards[2].metric("Alarm Count", int(run_summary.loc[run_summary["run_id"].eq(selected_run_id), "alarm_count"].iloc[0]))
        cards[3].metric("Fault Type", selected_run["fault_type"].replace("Normal", pd.NA).dropna().iloc[0] if (selected_run["fault_type"] != "Normal").any() else "Normal")
        cards[4].metric("Max Severity", run_summary.loc[run_summary["run_id"].eq(selected_run_id), "max_severity"].iloc[0])
        st.write(f"**Likely Root Cause:** {diagnosis['likely_root_cause']}")
        st.write(f"**Process Impact:** {diagnosis['process_impact']}")
        st.write(f"**Recommended Action:** {diagnosis['recommended_action']}")
        st.write(f"**Evidence:** {diagnosis['evidence']}")

        st.subheader("Recipe Step Segmentation")
        st.dataframe(analysis["step_segments"], use_container_width=True, hide_index=True)
        timeline = px.timeline(
            analysis["step_segments"],
            x_start="start_time",
            x_end="end_time",
            y="recipe_step",
            color="recipe_step",
        )
        timeline.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(timeline, use_container_width=True)

        st.subheader("Deposition Window Stability")
        st.dataframe(analysis["deposition_stability"], use_container_width=True, hide_index=True)
        deposition_only = selected_run[selected_run["recipe_step"].eq("Deposition")]
        dep_tabs = st.tabs(["Temp", "Pressure", "Precursor", "Carrier", "Throttle"])
        for tab, (column, label) in zip(dep_tabs, TRACE_SIGNALS[:5]):
            with tab:
                render_line_chart(deposition_only, column, label, color="fault_type")

        st.subheader("Setpoint Tracking")
        st.dataframe(analysis["setpoint_tracking"], use_container_width=True, hide_index=True)
        signal = st.selectbox("Setpoint Chart Signal", list(DEPOSITION_SETPOINTS.keys()))
        render_setpoint_band_chart(selected_run, signal)

        st.subheader("Abnormal Run Diagnosis")
        st.info(
            f"{diagnosis['run_status']}: {diagnosis['main_issue']}. "
            f"{diagnosis['recommended_action']}"
        )


with st.sidebar:
    st.header("Navigation")
    page = st.radio("Page", ["Current Run", "Previous Runs"])

if page == "Current Run":
    render_current_run_page()
else:
    render_previous_runs_page()
