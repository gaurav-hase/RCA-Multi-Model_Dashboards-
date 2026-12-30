import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, SVR
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, mean_absolute_error, mean_squared_error, r2_score)

st.set_page_config(page_title="ML Model Dashboard", page_icon="🤖", layout="wide")
st.title("🤖 Machine Learning Multi-Model Dashboard")
st.caption("Linear Regression • Logistic Regression • KNN • SVM")
st.sidebar.header("Dataset")
file = st.sidebar.file_uploader("Upload CSV", type="csv")
if file is None:
    st.info("Upload a CSV dataset to start. A sample dataset is included in this project ZIP.")
    st.stop()
try:
    df = pd.read_csv(file)
except Exception as e:
    st.error(f"Unable to read CSV: {e}")
    st.stop()
if df.shape[1] < 2:
    st.error("CSV must have at least two columns.")
    st.stop()

a,b,c = st.columns(3)
a.metric("Rows", len(df)); b.metric("Columns", len(df.columns)); c.metric("Missing cells", int(df.isna().sum().sum()))
with st.expander("Preview dataset", expanded=True):
    st.dataframe(df.head(25), use_container_width=True)

st.header("1. Configure model")
target = st.selectbox("Target column (Y)", df.columns, index=len(df.columns)-1)
features = st.multiselect("Input features (X)", [x for x in df.columns if x != target],
                          default=[x for x in df.columns if x != target])
algorithm = st.selectbox("Algorithm", ["Linear Regression", "Logistic Regression", "KNN", "SVM"])
test_pct = st.slider("Test set (%)", 10, 40, 20, 5)
seed = st.number_input("Random state", 0, 9999, 42)

task = "regression" if algorithm == "Linear Regression" else "classification"
if algorithm == "SVM":
    task = st.radio("SVM mode", ["classification", "regression"], horizontal=True)
if algorithm == "KNN":
    k = st.slider("K neighbours", 1, 25, 5)
else:
    k = 5
if algorithm == "SVM":
    svm_kernel = st.selectbox("SVM kernel", ["rbf", "linear", "poly", "sigmoid"])
    svm_c = st.select_slider("SVM C", [0.1, 0.5, 1.0, 2.0, 5.0, 10.0], value=1.0)
    epsilon = st.slider("SVR epsilon", 0.01, 1.0, 0.1) if task == "regression" else 0.1
else:
    svm_kernel, svm_c, epsilon = "rbf", 1.0, 0.1

if not features:
    st.warning("Choose at least one feature.")
    st.stop()

if st.button("🚀 Train model", type="primary"):
    data = df[features + [target]].dropna(subset=[target]).copy()
    X = data[features]
    y = data[target]
    if task == "regression":
        y = pd.to_numeric(y, errors="coerce")
        valid = y.notna()
        X, y = X.loc[valid], y.loc[valid]
        if len(y) < 5:
            st.error("Regression needs at least five valid numeric target rows."); st.stop()
    else:
        y = y.astype(str)
        if y.nunique() < 2 or y.value_counts().min() < 2:
            st.error("Classification needs at least two classes and two rows per class."); st.stop()

    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [col for col in X.columns if col not in numeric]
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler())]), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical))
    prep = ColumnTransformer(transformers)

    try:
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=test_pct/100, random_state=int(seed),
            stratify=y if task == "classification" else None)
        if algorithm == "Linear Regression":
            estimator = LinearRegression()
        elif algorithm == "Logistic Regression":
            estimator = LogisticRegression(max_iter=2000)
        elif algorithm == "KNN":
            estimator = KNeighborsClassifier(n_neighbors=min(k, len(Xtr)))
        elif task == "classification":
            estimator = SVC(kernel=svm_kernel, C=svm_c)
        else:
            estimator = SVR(kernel=svm_kernel, C=svm_c, epsilon=epsilon)
        model = Pipeline([("preprocessing", prep), ("estimator", estimator)])
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        st.session_state["result"] = (algorithm, task, model, Xte, yte, pred, features, target)
    except Exception as e:
        st.error(f"Training error: {e}")

if "result" in st.session_state:
    algorithm, task, model, Xte, yte, pred, features, target = st.session_state["result"]
    st.header("2. Evaluation results")
    if task == "classification":
        vals = [
            accuracy_score(yte,pred),
            precision_score(yte,pred,average="weighted",zero_division=0),
            recall_score(yte,pred,average="weighted",zero_division=0),
            f1_score(yte,pred,average="weighted",zero_division=0)]
        cols = st.columns(4)
        for col, label, val in zip(cols, ["Accuracy","Precision","Recall","F1-score"], vals):
            col.metric(label, f"{val:.3f}")
        fig, ax = plt.subplots()
        sns.heatmap(confusion_matrix(yte,pred), annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion Matrix")
        st.pyplot(fig)
        with st.expander("Classification report"):
            st.text(classification_report(yte,pred,zero_division=0))
    else:
        mse = mean_squared_error(yte,pred)
        vals = [mean_absolute_error(yte,pred), mse, np.sqrt(mse), r2_score(yte,pred)]
        cols = st.columns(4)
        for col, label, val in zip(cols, ["MAE","MSE","RMSE","R² score"], vals):
            col.metric(label, f"{val:.3f}")
        fig, ax = plt.subplots()
        ax.scatter(yte,pred,alpha=.75)
        lo=min(float(np.min(yte)),float(np.min(pred))); hi=max(float(np.max(yte)),float(np.max(pred)))
        ax.plot([lo,hi],[lo,hi],"r--")
        ax.set_xlabel("Actual"); ax.set_ylabel("Predicted"); ax.set_title("Actual vs Predicted")
        st.pyplot(fig)

    st.header("3. Predictions")
    output = pd.DataFrame({"Actual": yte.to_numpy(), "Predicted": pred})
    st.dataframe(output, use_container_width=True)
    st.download_button("Download predictions CSV", output.to_csv(index=False), "predictions.csv", "text/csv")

    st.header("4. Predict a new record")
    new = {}
    cols = st.columns(min(3,len(features)))
    for i, colname in enumerate(features):
        with cols[i % len(cols)]:
            s = df[colname]
            if pd.api.types.is_numeric_dtype(s):
                new[colname] = st.number_input(colname, value=float(s.median()) if s.notna().any() else 0.0)
            else:
                opts = s.dropna().astype(str).unique().tolist()
                new[colname] = st.selectbox(colname, opts) if opts else ""
    if st.button("Predict new record"):
        value = model.predict(pd.DataFrame([new]))[0]
        st.success(f"Predicted {target}: {value}")
st.caption("Educational use: results depend on dataset quality, target selection and feature selection.")
