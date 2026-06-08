from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.exceptions import InconsistentVersionWarning

from utils.prediction import predict_patient
from utils.preprocessing import MODEL_FILENAME, feature_means, load_model_bundle
from utils.ui_components import (
    FEATURE_METADATA,
    feature_information_table,
    feature_label,
    feature_unit,
    format_percent,
    inject_css,
)


warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / MODEL_FILENAME

st.set_page_config(
    page_title="POPE Risk Calculator",
    page_icon="PE",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner=False)
def get_bundle() -> dict:
    return load_model_bundle(MODEL_PATH)


CLINICAL_RECOMMENDATIONS = {
    "low": "The predicted risk of postoperative pericardial effusion is low. Routine postoperative observation and protocol-based follow-up are appropriate. Continue standard monitoring for symptoms, drainage trends, inflammatory status, and hemodynamic stability.",
    "moderate": "The predicted risk of postoperative pericardial effusion is moderate. Enhanced surveillance is recommended, especially during the early postoperative period. Consider targeted echocardiographic assessment when symptoms, drainage changes, inflammation, anticoagulation status, or hemodynamic changes raise concern.",
    "high": "The predicted risk of postoperative pericardial effusion is high. Close postoperative surveillance and early echocardiographic assessment are recommended. Clinicians should actively evaluate hemodynamics, drainage, anticoagulation or bleeding risk, inflammatory status, and signs of tamponade according to local protocols.",
}

CONTINUOUS_ORDER = [
    "aortic_root_diameter_echo_mm",
    "left_atrial_diameter",
    "PAR",
    "GFR",
    "tyg_bmi",
]

PROCEDURE_ORDER = [
    "second_aortic_cross_clamp",
    "median_sternotomy",
    "intraoperative_allogeneic_transfusion",
    "aortic_surgery",
    "valve_replacement",
]


def default_patient_inputs(bundle: dict) -> dict[str, float]:
    means = feature_means(bundle)
    patient: dict[str, float] = {}
    for feature in bundle["selected_features"]:
        if feature_unit(feature) == "No / Yes":
            patient[feature] = 0.0
        else:
            patient[feature] = float(means.get(feature, 0.0))
    return patient


def risk_meter(probability: float, threshold: float) -> go.Figure:
    probability_pct = probability * 100
    threshold_pct = threshold * 100
    fig = go.Figure()
    zones = [
        (0, 10, "#dff4e9", "Low"),
        (10, threshold_pct, "#fff1cf", "Moderate"),
        (threshold_pct, 100, "#f8d8d2", "High"),
    ]
    for x0, x1, color, label in zones:
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=0.25, y1=0.75, line_width=0, fillcolor=color)
        fig.add_annotation(x=(x0 + x1) / 2, y=0.9, text=label, showarrow=False, font={"size": 12, "color": "#536171"})

    fig.add_shape(
        type="line",
        x0=threshold_pct,
        x1=threshold_pct,
        y0=0.15,
        y1=0.85,
        line={"color": "#182033", "width": 3},
    )
    fig.add_trace(
        go.Scatter(
            x=[probability_pct],
            y=[0.5],
            mode="markers+text",
            marker={"size": 19, "color": "#4f46e5", "line": {"width": 4, "color": "#ffffff"}},
            text=[f"{probability_pct:.1f}%"],
            textposition="bottom center",
            textfont={"size": 15, "color": "#182033"},
            hoverinfo="skip",
        )
    )
    fig.update_xaxes(range=[0, 100], tickvals=[0, 10, round(threshold_pct, 1), 50, 100], ticksuffix="%", showgrid=False)
    fig.update_yaxes(range=[0, 1], visible=False)
    fig.update_layout(
        height=145,
        margin={"l": 4, "r": 4, "t": 24, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        font={"family": "Inter, Arial"},
    )
    return fig


def render_feature_control(feature: str, means: dict[str, float]) -> float:
    meta = FEATURE_METADATA.get(feature, {})
    label = meta.get("label", feature.replace("_", " "))
    help_text = meta.get("help", "")
    unit = meta.get("unit", "")

    if unit == "No / Yes":
        value = st.selectbox(
            label,
            options=[0, 1],
            index=0,
            format_func=lambda item: "No" if item == 0 else "Yes",
            help=help_text,
            key=f"input_{feature}",
        )
        return float(value)

    default = float(means.get(feature, 0.0))
    min_value = float(meta.get("min", 0.0))
    max_value = float(meta.get("max", max(default * 2, 1.0)))
    default = min(max(default, min_value), max_value)
    field_label = f"{label} ({unit})" if unit else label
    return float(
        st.number_input(
            field_label,
            min_value=min_value,
            max_value=max_value,
            value=default,
            step=float(meta.get("step", 1.0)),
            help=help_text,
            key=f"input_{feature}",
        )
    )


def render_inputs(bundle: dict) -> tuple[bool, dict[str, float]]:
    means = feature_means(bundle)
    selected = set(bundle["selected_features"])
    patient_inputs: dict[str, float] = {}

    st.markdown('<div class="layout-marker input-panel-marker"></div>', unsafe_allow_html=True)
    st.markdown('<div class="panel-kicker">Patient signal entry</div>', unsafe_allow_html=True)
    st.markdown("#### Echo, renal, and laboratory profile")
    with st.form("pope_input_form", border=False):
        continuous_features = [feature for feature in CONTINUOUS_ORDER if feature in selected]
        for idx in range(0, len(continuous_features), 2):
            cols = st.columns(2, gap="medium")
            for column, feature in zip(cols, continuous_features[idx : idx + 2]):
                with column:
                    patient_inputs[feature] = render_feature_control(feature, means)

        st.markdown("#### Operative signals")
        procedure_features = [feature for feature in PROCEDURE_ORDER if feature in selected]
        for idx in range(0, len(procedure_features), 2):
            cols = st.columns(2, gap="medium")
            for column, feature in zip(cols, procedure_features[idx : idx + 2]):
                with column:
                    patient_inputs[feature] = render_feature_control(feature, means)

        submitted = st.form_submit_button("Calculate POPE Risk", type="primary", use_container_width=True)
    return submitted, patient_inputs


def render_result_panel(result: dict, model_name: str) -> None:
    probability = float(result["probability"])
    threshold = float(result["threshold"])
    category = result["category"]
    key = str(category["key"])
    color = str(category["color"])

    st.markdown('<div class="layout-marker result-panel-marker"></div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="result-head">
            <div>
                <div class="panel-kicker">Postoperative pericardial effusion</div>
                <div class="risk-value" style="color:{color};">{probability * 100:.2f}<span>%</span></div>
            </div>
            <div class="risk-pill" style="background:{color};">{category["label"]}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.plotly_chart(risk_meter(probability, threshold), use_container_width=True, config={"displayModeBar": False})
    st.markdown(
        f"""
        <div class="interpretation">
            <div class="interpretation-title">Clinical interpretation</div>
            <p>{CLINICAL_RECOMMENDATIONS.get(key, "")}</p>
            <div class="model-line">Model: {model_name}. High-risk threshold: {format_percent(threshold)}.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_input_snapshot(patient_inputs: dict[str, float]) -> None:
    rows = []
    for feature, value in patient_inputs.items():
        unit = feature_unit(feature)
        if unit == "No / Yes":
            display = "Yes" if float(value) == 1.0 else "No"
        else:
            display = f"{float(value):.2f}"
        rows.append({"Predictor": feature_label(feature), "Input": display})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def render_global_signal() -> None:
    st.markdown('<div class="layout-marker global-panel-marker"></div>', unsafe_allow_html=True)
    st.markdown('<div id="global-model-signal" class="section-anchor"></div>', unsafe_allow_html=True)
    st.markdown('<div class="global-title">Global model signal</div>', unsafe_allow_html=True)
    image_path = BASE_DIR / "assets" / "global_contribution.png"
    if image_path.exists():
        st.image(str(image_path), use_container_width=True)
    else:
        st.caption("Global contribution image is not available.")


def render_contributor_table(df: pd.DataFrame) -> None:
    if df.empty:
        st.caption("No contributors in this direction for the current patient.")
        return
    table = df[["Feature", "Input value", "SHAP value"]].copy()
    table["Feature"] = table["Feature"].map(feature_label)
    table["SHAP value"] = table["SHAP value"].map(lambda value: f"{value:+.4f}")
    st.dataframe(table, hide_index=True, use_container_width=True)


def render_shap_section(bundle: dict, result: dict, patient_inputs: dict[str, float]) -> None:
    from utils.shap_utils import compute_individual_shap, contribution_bar_figure, top_contributors, waterfall_figure

    st.markdown('<div id="individual-explanation" class="section-anchor"></div>', unsafe_allow_html=True)
    st.markdown("### Individual model explanation")
    st.markdown(
        """
        <div class="note-strip">
            SHAP values explain the locked SVM base score before logistic probability calibration.
        </div>
        """,
        unsafe_allow_html=True,
    )
    try:
        shap_result = compute_individual_shap(bundle, result["selected_scaled_df"], patient_inputs)
        contribution_table = shap_result["table"]
        positive, negative = top_contributors(contribution_table)

        left, right = st.columns([1.1, 0.9], gap="large")
        with left:
            with st.container(border=True):
                st.markdown("#### Waterfall explanation")
                st.pyplot(waterfall_figure(shap_result["explanation"]), clear_figure=True)
        with right:
            with st.container(border=True):
                st.markdown("#### Ranked contributors")
                st.pyplot(contribution_bar_figure(contribution_table), clear_figure=True)

        pos_col, neg_col = st.columns(2, gap="large")
        with pos_col:
            with st.container(border=True):
                st.markdown("#### Risk-increasing factors")
                render_contributor_table(positive)
        with neg_col:
            with st.container(border=True):
                st.markdown("#### Risk-decreasing factors")
                render_contributor_table(negative)
    except Exception as exc:
        st.warning(f"Prediction was completed, but SHAP visualization failed: {exc}")


def main() -> None:
    inject_css(BASE_DIR / "assets" / "style.css")

    try:
        bundle = get_bundle()
    except Exception as exc:
        st.error("The POPE model could not be loaded.")
        st.info(str(exc))
        st.stop()

    model_name = bundle.get("best_model_name", "SVM")
    selected = list(bundle["selected_features"])

    if "pope_inputs" not in st.session_state:
        st.session_state["pope_inputs"] = default_patient_inputs(bundle)
    if "pope_result" not in st.session_state:
        st.session_state["pope_result"] = predict_patient(st.session_state["pope_inputs"], bundle)
    if "pope_show_shap" not in st.session_state:
        st.session_state["pope_show_shap"] = False

    st.markdown(
        """
        <section class="topbar">
            <div class="brand-block">
                <div class="brand-tag">CARDIAC SURGERY RECOVERY MODEL</div>
                <h1>POPE Risk Navigator</h1>
                <p>Interpretable SVM-based prediction for postoperative pericardial effusion after cardiac surgery.</p>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    input_col, result_col = st.columns([0.46, 0.54], gap="medium")
    with input_col:
        with st.container(border=True):
            submitted, patient_inputs = render_inputs(bundle)
            if submitted:
                try:
                    result = predict_patient(patient_inputs, bundle)
                    st.session_state["pope_inputs"] = patient_inputs
                    st.session_state["pope_result"] = result
                    st.session_state["pope_show_shap"] = True
                except Exception as exc:
                    st.error(str(exc))

    with result_col:
        with st.container(border=True):
            render_result_panel(st.session_state["pope_result"], model_name)

    with st.container(border=True):
        render_global_signal()

    if st.session_state["pope_show_shap"]:
        render_shap_section(bundle, st.session_state["pope_result"], st.session_state["pope_inputs"])
    else:
        with st.container(border=True):
            st.markdown("### Individual model explanation")
            st.caption("Click Calculate POPE Risk to generate patient-specific SHAP plots.")

    with st.expander("Model notes, variable explanation, and disclaimer", expanded=False):
        st.markdown(
            f"""
            **Final algorithm:** `{model_name}`  
            **Selected feature count:** `{len(selected)}`  
            **Model-derived high-risk threshold:** `{format_percent(float(bundle.get("final_threshold", 0.30)))}`  

            This calculator is intended for research use only and should not replace clinical judgement.
            Do not enter identifiable patient information into public deployments.
            """
        )
        st.dataframe(feature_information_table(selected), hide_index=True, use_container_width=True)

    st.markdown(
        """
        <footer>
            Research-use web calculator. Not intended as a standalone clinical decision-making tool.
        </footer>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
