from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .preprocessing import selected_features, transform_patient


def choose_model_score_method(estimator: Any) -> str:
    try:
        proba = getattr(estimator, "predict_proba")
    except AttributeError:
        proba = None
    if callable(proba):
        return "predict_proba"
    if hasattr(estimator, "decision_function"):
        return "decision_function"
    raise ValueError(f"{type(estimator).__name__} does not expose predict_proba or decision_function.")


def extract_positive_score(prediction_output: Any) -> np.ndarray:
    values = np.asarray(prediction_output)
    if values.ndim == 2:
        if values.shape[1] == 1:
            return values[:, 0]
        return values[:, 1]
    return values


def model_score(estimator: Any, x_selected: pd.DataFrame) -> np.ndarray:
    method = choose_model_score_method(estimator)
    raw = getattr(estimator, method)(x_selected)
    return extract_positive_score(raw)


def calibrated_probability(bundle: dict[str, Any], x_selected: pd.DataFrame) -> tuple[float, float]:
    model_name = bundle.get("best_model_name", "Model")
    raw_score = model_score(bundle["base_model"], x_selected)
    calibrator = bundle.get("probability_calibrator")
    if calibrator is None:
        clipped = np.clip(raw_score, 0.0, 1.0)
        return float(clipped[0]), float(raw_score[0])

    score_df = pd.DataFrame({model_name: raw_score}, index=x_selected.index)
    probability = calibrator.predict_proba(score_df)[:, 1]
    return float(probability[0]), float(raw_score[0])


def risk_category(probability: float, final_threshold: float | None = None) -> dict[str, str | float]:
    low_cutoff = 0.10
    high_cutoff = final_threshold if final_threshold and final_threshold > low_cutoff else 0.30

    if probability < low_cutoff:
        return {
            "key": "low",
            "label": "Low risk",
            "color": "#0f9f6e",
            "low_cutoff": low_cutoff,
            "high_cutoff": high_cutoff,
        }
    if probability < high_cutoff:
        return {
            "key": "moderate",
            "label": "Moderate risk",
            "color": "#d97706",
            "low_cutoff": low_cutoff,
            "high_cutoff": high_cutoff,
        }
    return {
        "key": "high",
        "label": "High risk",
        "color": "#b42318",
        "low_cutoff": low_cutoff,
        "high_cutoff": high_cutoff,
    }


def predict_patient(patient_inputs: dict[str, Any], bundle: dict[str, Any]) -> dict[str, Any]:
    raw_df, encoded_df, scaled_df, selected_df = transform_patient(patient_inputs, bundle)
    probability, raw_score = calibrated_probability(bundle, selected_df)
    threshold = float(bundle.get("final_threshold", 0.30))

    return {
        "probability": probability,
        "raw_score": raw_score,
        "threshold": threshold,
        "category": risk_category(probability, threshold),
        "selected_features": selected_features(bundle),
        "raw_df": raw_df,
        "encoded_df": encoded_df,
        "scaled_df": scaled_df,
        "selected_scaled_df": selected_df,
    }
