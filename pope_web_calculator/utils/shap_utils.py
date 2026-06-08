from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from .prediction import extract_positive_score


TREE_CLASS_NAMES = {
    "XGBClassifier",
    "LGBMClassifier",
    "CatBoostClassifier",
    "RandomForestClassifier",
    "ExtraTreesClassifier",
    "GradientBoostingClassifier",
    "DecisionTreeClassifier",
}


def _positive_class_values(values: Any) -> np.ndarray:
    if isinstance(values, list):
        return np.asarray(values[1] if len(values) > 1 else values[0])
    array = np.asarray(values)
    if array.ndim == 3:
        return array[:, :, 1]
    return array


def _base_value(base_values: Any) -> float:
    array = np.asarray(base_values)
    if array.ndim == 0:
        return float(array)
    if array.ndim == 1 and array.shape[0] == 2:
        return float(array[1])
    return float(array.ravel()[0])


def _is_tree_model(model: Any) -> bool:
    if type(model).__name__ in TREE_CLASS_NAMES:
        return True
    return isinstance(model, (RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier))


def _is_linear_model(model: Any) -> bool:
    return isinstance(model, LogisticRegression)


def _score_function(model: Any, feature_names: list[str]):
    def score(matrix: Any) -> np.ndarray:
        matrix_df = pd.DataFrame(matrix, columns=feature_names)
        try:
            proba = getattr(model, "predict_proba")
        except AttributeError:
            proba = None
        if callable(proba):
            raw = proba(matrix_df)
        else:
            raw = model.decision_function(matrix_df)
        return extract_positive_score(raw)

    return score


def compute_individual_shap(
    bundle: dict[str, Any],
    x_selected: pd.DataFrame,
    raw_feature_values: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute patient-level SHAP values for the locked base model score."""
    model = bundle.get("base_model")
    if model is None:
        raise ValueError("SHAP is available only when base_model is present in the bundle.")

    feature_names = list(x_selected.columns)
    display_values = [
        raw_feature_values.get(name, x_selected.iloc[0][name]) if raw_feature_values else x_selected.iloc[0][name]
        for name in feature_names
    ]

    if _is_tree_model(model):
        explainer = shap.TreeExplainer(model)
        values = _positive_class_values(explainer.shap_values(x_selected))
        base_value = _base_value(explainer.expected_value)
    elif _is_linear_model(model):
        background = pd.DataFrame(np.zeros((1, len(feature_names))), columns=feature_names)
        explainer = shap.LinearExplainer(model, background)
        explanation = explainer(x_selected)
        values = _positive_class_values(explanation.values)
        base_value = _base_value(explanation.base_values)
    else:
        background = pd.DataFrame(np.zeros((1, len(feature_names))), columns=feature_names)
        explainer = shap.KernelExplainer(_score_function(model, feature_names), background)
        values = _positive_class_values(
            explainer.shap_values(
                x_selected,
                nsamples=max(50, 2 * len(feature_names) + 1),
                silent=True,
            )
        )
        base_value = _base_value(explainer.expected_value)

    values_1d = np.asarray(values).reshape(len(x_selected), len(feature_names))[0]
    explanation = shap.Explanation(
        values=values_1d,
        base_values=base_value,
        data=np.asarray(display_values, dtype=object),
        feature_names=feature_names,
    )
    table = (
        pd.DataFrame(
            {
                "Feature": feature_names,
                "SHAP value": values_1d,
                "Absolute SHAP": np.abs(values_1d),
                "Input value": display_values,
            }
        )
        .sort_values("Absolute SHAP", ascending=False)
        .reset_index(drop=True)
    )
    return {"explanation": explanation, "table": table}


def waterfall_figure(explanation: shap.Explanation, max_display: int = 10):
    plt.close("all")
    shap.plots.waterfall(explanation, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8.2, 5.4)
    fig.tight_layout()
    return fig


def contribution_bar_figure(contribution_table: pd.DataFrame, max_display: int = 10):
    data = contribution_table.head(max_display).iloc[::-1]
    colors = ["#b42318" if value > 0 else "#2563eb" for value in data["SHAP value"]]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.barh(data["Feature"], data["SHAP value"], color=colors, alpha=0.9)
    ax.axvline(0, color="#182033", linewidth=1)
    ax.set_xlabel("SHAP value on SVM score")
    ax.set_ylabel("")
    ax.set_title("Top individual contributors")
    ax.grid(axis="x", alpha=0.16)
    fig.tight_layout()
    return fig


def top_contributors(contribution_table: pd.DataFrame, n: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    positive = (
        contribution_table[contribution_table["SHAP value"] > 0]
        .sort_values("SHAP value", ascending=False)
        .head(n)
        .reset_index(drop=True)
    )
    negative = (
        contribution_table[contribution_table["SHAP value"] < 0]
        .sort_values("SHAP value", ascending=True)
        .head(n)
        .reset_index(drop=True)
    )
    return positive, negative
