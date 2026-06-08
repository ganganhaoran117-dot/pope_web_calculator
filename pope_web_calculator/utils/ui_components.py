from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st


FEATURE_METADATA = {
    "aortic_root_diameter_echo_mm": {
        "label": "Aortic root diameter",
        "unit": "mm",
        "group": "Echocardiography",
        "min": 15.0,
        "max": 60.0,
        "step": 0.5,
        "help": "Preoperative echocardiographic aortic root diameter.",
    },
    "left_atrial_diameter": {
        "label": "Left atrial diameter",
        "unit": "mm",
        "group": "Echocardiography",
        "min": 20.0,
        "max": 90.0,
        "step": 0.5,
        "help": "Preoperative left atrial diameter.",
    },
    "PAR": {
        "label": "PAR",
        "unit": "index",
        "group": "Laboratory",
        "min": 0.0,
        "max": 15.0,
        "step": 0.1,
        "help": "Project-defined PAR index used in the training workflow.",
    },
    "GFR": {
        "label": "GFR",
        "unit": "mL/min/1.73 m^2",
        "group": "Renal function",
        "min": 0.0,
        "max": 180.0,
        "step": 1.0,
        "help": "Estimated glomerular filtration rate.",
    },
    "tyg_bmi": {
        "label": "TyG-BMI",
        "unit": "index",
        "group": "Metabolic profile",
        "min": 80.0,
        "max": 420.0,
        "step": 1.0,
        "help": "Triglyceride-glucose body mass index.",
    },
    "second_aortic_cross_clamp": {
        "label": "Second aortic cross-clamp",
        "unit": "No / Yes",
        "group": "Procedure",
        "help": "Whether a second aortic cross-clamp was used.",
    },
    "median_sternotomy": {
        "label": "Median sternotomy",
        "unit": "No / Yes",
        "group": "Procedure",
        "help": "Whether median sternotomy was performed.",
    },
    "intraoperative_allogeneic_transfusion": {
        "label": "Allogeneic transfusion",
        "unit": "No / Yes",
        "group": "Procedure",
        "help": "Whether intraoperative allogeneic transfusion occurred.",
    },
    "aortic_surgery": {
        "label": "Aortic surgery",
        "unit": "No / Yes",
        "group": "Procedure",
        "help": "Whether concomitant aortic surgery was performed.",
    },
    "valve_replacement": {
        "label": "Valve replacement",
        "unit": "No / Yes",
        "group": "Procedure",
        "help": "Whether valve replacement was performed.",
    },
}


def inject_css(path: Path) -> None:
    if path.exists():
        st.markdown(f"<style>{path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def feature_label(feature: str) -> str:
    return FEATURE_METADATA.get(feature, {}).get("label", feature.replace("_", " "))


def feature_unit(feature: str) -> str:
    return FEATURE_METADATA.get(feature, {}).get("unit", "")


def format_percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def feature_information_table(features: list[str]) -> pd.DataFrame:
    rows = []
    for feature in features:
        meta = FEATURE_METADATA.get(feature, {})
        rows.append(
            {
                "Model feature": feature,
                "Display label": feature_label(feature),
                "Type / unit": meta.get("unit", ""),
                "Group": meta.get("group", ""),
            }
        )
    return pd.DataFrame(rows)
