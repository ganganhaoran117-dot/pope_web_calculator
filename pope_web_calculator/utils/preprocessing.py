from __future__ import annotations

from pathlib import Path
from typing import Any
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning


MODEL_FILENAME = "best_model.pkl"


class ModelBundleError(RuntimeError):
    """Raised when the exported model bundle is incomplete."""


def load_model_bundle(model_path: Path) -> dict[str, Any]:
    """Load and validate the exported POPE model bundle."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file was not found at {model_path}. Run export_model_for_web.py first."
        )

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
        bundle = joblib.load(model_path)

    if not isinstance(bundle, dict):
        raise ModelBundleError("The model artifact must be a dictionary-style bundle.")

    # Older sklearn LogisticRegression artifacts may miss attributes expected
    # by newer sklearn versions during predict_proba.
    calibrator = bundle.get("probability_calibrator")
    if calibrator is not None and type(calibrator).__name__ == "LogisticRegression":
        if not hasattr(calibrator, "multi_class"):
            calibrator.multi_class = "auto"

    required_keys = {
        "selected_features",
        "feature_engineering_rules",
        "scaler",
        "final_threshold",
        "base_model",
    }
    missing = sorted(required_keys - set(bundle))
    if missing:
        raise ModelBundleError(f"The model bundle is missing required keys: {missing}")

    return bundle


def selected_features(bundle: dict[str, Any]) -> list[str]:
    return list(bundle["selected_features"])


def feature_engineering_rules(bundle: dict[str, Any]) -> dict[str, Any]:
    rules = dict(bundle["feature_engineering_rules"])
    if "final_encoded_columns" not in rules:
        raise ModelBundleError("feature_engineering_rules is missing final_encoded_columns.")
    return rules


def feature_means(bundle: dict[str, Any]) -> dict[str, float]:
    """Return training means in original units for encoded columns."""
    rules = feature_engineering_rules(bundle)
    columns = list(rules["final_encoded_columns"])
    scaler = bundle["scaler"]
    if not hasattr(scaler, "mean_"):
        raise ModelBundleError("The scaler is missing mean_.")
    return {column: float(mean) for column, mean in zip(columns, scaler.mean_)}


def build_default_raw_row(bundle: dict[str, Any]) -> dict[str, float]:
    """Create a complete raw-input row using training defaults."""
    rules = feature_engineering_rules(bundle)
    means = feature_means(bundle)
    training_columns = list(bundle.get("training_columns_raw") or rules["final_encoded_columns"])

    row: dict[str, float] = {column: np.nan for column in training_columns}
    for column in rules.get("continuous_cols", []):
        if column in row:
            row[column] = means.get(column, np.nan)
    for column in rules.get("binary_cols", []):
        if column in row:
            row[column] = 0.0
    return row


def build_patient_dataframe(patient_inputs: dict[str, Any], bundle: dict[str, Any]) -> pd.DataFrame:
    row = build_default_raw_row(bundle)
    for key, value in patient_inputs.items():
        if key in row:
            row[key] = value

    training_columns = list(bundle.get("training_columns_raw") or row.keys())
    return pd.DataFrame([[row[column] for column in training_columns]], columns=training_columns)


def validate_required_inputs(patient_inputs: dict[str, Any], bundle: dict[str, Any]) -> None:
    missing = []
    for feature in selected_features(bundle):
        value = patient_inputs.get(feature)
        if value is None or (isinstance(value, float) and np.isnan(value)):
            missing.append(feature)
    if missing:
        raise ValueError(f"Missing required model inputs: {', '.join(missing)}")


def _candidate_mapping_keys(value: Any) -> list[Any]:
    if pd.isna(value):
        return []

    candidates: list[Any] = [value, str(value)]
    try:
        candidates.append(int(value))
        candidates.append(str(int(value)))
    except (TypeError, ValueError):
        pass

    unique: list[Any] = []
    for item in candidates:
        if item not in unique:
            unique.append(item)
    return unique


def _map_binary_value(value: Any, mapping: dict[Any, Any]) -> float:
    for key in _candidate_mapping_keys(value):
        if key in mapping:
            return float(mapping[key])
    values = pd.Series(list(mapping.values()), dtype=float)
    return float(values.mode().iloc[0])


def apply_feature_engineering(
    features: pd.DataFrame,
    rules: dict[str, Any],
    expected_columns: list[str],
) -> pd.DataFrame:
    features = features.copy()
    engineered_parts: list[pd.DataFrame] = []

    continuous = pd.DataFrame(index=features.index)
    for column in rules.get("continuous_cols", []):
        continuous[column] = pd.to_numeric(features.get(column, np.nan), errors="coerce")
    engineered_parts.append(continuous)

    binary = pd.DataFrame(index=features.index)
    for column in rules.get("binary_cols", []):
        mapping = rules.get("binary_maps", {}).get(column, {})
        source = features[column] if column in features.columns else pd.Series([np.nan] * len(features), index=features.index)
        binary[column] = source.apply(lambda value: _map_binary_value(value, mapping))
    engineered_parts.append(binary)

    engineered = pd.concat(engineered_parts, axis=1).apply(pd.to_numeric, errors="coerce")
    return engineered.reindex(columns=expected_columns, fill_value=0.0)


def transform_patient(
    patient_inputs: dict[str, Any],
    bundle: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return raw, encoded, all-scaled, and selected-scaled patient matrices."""
    validate_required_inputs(patient_inputs, bundle)
    rules = feature_engineering_rules(bundle)
    expected_columns = list(rules["final_encoded_columns"])

    raw_df = build_patient_dataframe(patient_inputs, bundle)
    encoded_df = apply_feature_engineering(raw_df, rules, expected_columns)

    means = feature_means(bundle)
    for column in expected_columns:
        if encoded_df[column].isna().any():
            encoded_df[column] = encoded_df[column].fillna(means.get(column, 0.0))

    scaler = bundle["scaler"]
    scaled_values = scaler.transform(encoded_df[expected_columns])
    scaled_df = pd.DataFrame(scaled_values, columns=expected_columns, index=encoded_df.index)
    selected_df = scaled_df[selected_features(bundle)]
    return raw_df, encoded_df, scaled_df, selected_df
