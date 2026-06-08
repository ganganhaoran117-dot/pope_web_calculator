from __future__ import annotations

import argparse
import json
import shutil
import warnings
from pathlib import Path

import joblib
from sklearn.exceptions import InconsistentVersionWarning


DEFAULT_SOURCE = Path(r"C:/Users/ganhaoran/Desktop/POPE_model_current_svm_shap/models/final_selected_calibrated_model_bundle.joblib")
DEFAULT_MANIFEST = Path(r"C:/Users/ganhaoran/Desktop/POPE_model_current_svm_shap/manifest.json")
DEFAULT_RULES = Path(r"C:/Users/ganhaoran/Desktop/POPE_model_current_svm_shap/tables/feature_engineering_rules.json")
WEB_ROOT = Path(__file__).resolve().parent
MODEL_DIR = WEB_ROOT / "models"


def export_model(source: Path, manifest: Path | None, rules: Path | None) -> None:
    if not source.exists():
        raise FileNotFoundError(f"Source model bundle not found: {source}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
        bundle = joblib.load(source)

    required = {"selected_features", "feature_engineering_rules", "scaler", "final_threshold", "base_model"}
    missing = sorted(required - set(bundle))
    if missing:
        raise RuntimeError(f"Source bundle is missing required keys: {missing}")

    shutil.copy2(source, MODEL_DIR / "best_model.pkl")
    shutil.copy2(source, MODEL_DIR / "final_selected_calibrated_model_bundle.joblib")

    selected = list(bundle["selected_features"])
    (MODEL_DIR / "selected_features.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")

    metadata = {
        "model_source": str(source).replace("\\", "/"),
        "web_model_file": "models/best_model.pkl",
        "target": "POPE",
        "final_algorithm": bundle.get("best_model_name"),
        "base_estimator": type(bundle.get("base_model")).__name__,
        "svm_kernel": getattr(bundle.get("base_model"), "kernel", None),
        "svm_probability": getattr(bundle.get("base_model"), "probability", None),
        "probability_calibration": bundle.get("calibration_strategy"),
        "final_threshold": bundle.get("final_threshold"),
        "selected_features": selected,
    }
    (MODEL_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if manifest and manifest.exists():
        shutil.copy2(manifest, MODEL_DIR / "model_manifest.json")
    if rules and rules.exists():
        shutil.copy2(rules, MODEL_DIR / "feature_engineering_rules.json")

    print(f"Exported POPE web model to {MODEL_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the POPE SVM model bundle for the Streamlit web calculator.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    args = parser.parse_args()
    export_model(args.source, args.manifest, args.rules)


if __name__ == "__main__":
    main()
