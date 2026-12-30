# ML Multi-Model Dashboard

## Run on Windows
1. Install Python 3.10+.
2. Extract this ZIP and open PowerShell in the folder.
3. Run:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   streamlit run app.py
   ```
4. Open the local URL shown in the terminal (normally http://localhost:8501).

## Run on macOS/Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Included algorithms
- Linear Regression: numeric target; MAE, MSE, RMSE, R².
- Logistic Regression: categorical target; accuracy, precision, recall, F1, confusion matrix.
- KNN: categorical target; adjustable K.
- SVM: choose classification (SVC) or regression (SVR), kernel and C.

Upload a CSV with at least two columns. Select the target column and input features.
The app handles missing feature values and categorical feature encoding.
