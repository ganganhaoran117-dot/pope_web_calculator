# Local Deployment

## Option 1: Double-click

Double-click:

```text
run_local.bat
```

Then open:

```text
http://127.0.0.1:8513
```

## Option 2: PowerShell

```powershell
cd C:\Users\ganhaoran\Desktop\瓣膜术后新发房颤\pope_web_calculator
pip install -r requirements.txt
.\start_local.ps1
```

## Option 3: Command Line

```bash
cd C:\Users\ganhaoran\Desktop\瓣膜术后新发房颤\pope_web_calculator
pip install -r requirements.txt
streamlit run app.py --server.address 127.0.0.1 --server.port 8513
```

The local version uses `models/best_model.pkl` and does not require access to the original training data.
