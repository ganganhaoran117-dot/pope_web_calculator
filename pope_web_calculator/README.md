---
title: POPE Risk Navigator
emoji: 🫀
colorFrom: blue
colorTo: green
sdk: streamlit
sdk_version: 1.36.0
app_file: app.py
pinned: false
---

# POPE Risk Navigator

Streamlit web calculator for predicting postoperative pericardial effusion after cardiac surgery.

This version loads the locked SVM model bundle from:

```text
models/best_model.pkl
```

The app is self-contained for deployment. It does not require the original training data.

## Local Run

```bash
cd pope_web_calculator
pip install -r requirements.txt
streamlit run app.py
```

On Windows, you can also double-click:

```text
run_local.bat
```

## Streamlit Community Cloud

1. Upload the complete `pope_web_calculator` folder to GitHub.
2. Open Streamlit Community Cloud.
3. Click **Create app** / **New app**.
4. Select the GitHub repository and branch.
5. If this folder is the repository root, set **Main file path** to:

```text
app.py
```

6. If this folder is inside a larger repository, set **Main file path** to:

```text
pope_web_calculator/app.py
```

7. Deploy and copy the public Streamlit URL.

## Hugging Face Spaces

1. Create a new Hugging Face Space.
2. Choose **Streamlit** as the SDK.
3. Upload all files inside `pope_web_calculator`.
4. Confirm these files are present:
   - `app.py`
   - `requirements.txt`
   - `packages.txt`
   - `.streamlit/config.toml`
   - `models/best_model.pkl`
   - `utils/`
   - `assets/`
5. Wait for the Space to build.
6. Copy the public Space URL.

## Notes

This calculator is intended for research use only and should not replace clinical judgement. Do not enter identifiable patient information into public deployments.
