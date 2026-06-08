# Streamlit Community Cloud Deployment

1. Upload `pope_web_calculator` to a GitHub repository.
2. Confirm these files are included: `app.py`, `requirements.txt`, `.streamlit/config.toml`, `utils/`, `assets/`, and `models/best_model.pkl`.
3. Open Streamlit Community Cloud and create a new app.
4. Select the GitHub repository and branch.
5. Set **Main file path** to `app.py` if this folder is the repository root, or `pope_web_calculator/app.py` if it is inside a larger repository.
6. Click Deploy.
7. Copy the public app URL from the Streamlit dashboard after deployment succeeds.

For large model artifacts, use Git LFS before pushing to GitHub.
