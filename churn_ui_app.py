import streamlit as st
from login import authentication_page

if not authentication_page():
    st.stop()
# Sidebar welcome message
st.sidebar.success(
    f"Welcome, {st.session_state.username}"
)  
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)

st.set_page_config(
    page_title="ChurnSense | Customer Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- Styling ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
html, body, [class*="css"] {font-family: 'DM Sans', sans-serif;}
.stApp {background: #f5f7fb;}
.block-container {padding-top: 1.8rem; padding-bottom: 2rem; max-width: 1450px;}
[data-testid="stSidebar"] {background: #111c35;}
[data-testid="stSidebar"] * {color: #eef3ff !important;}
.hero {background: linear-gradient(120deg,#14213d,#244a78); padding: 28px 32px; border-radius: 18px; color: white; margin-bottom: 22px;}
.hero h1 {font-family: Manrope,sans-serif; font-size: 32px; margin: 0 0 7px 0;}
.hero p {color:#d9e6f7; margin:0; font-size:15px;}
.section-title {font-family:Manrope,sans-serif; color:#17243b; font-size:21px; font-weight:800; margin: 10px 0 14px;}
.metric-card {background:white; border:1px solid #e7ebf2; border-radius:14px; padding:17px 19px; box-shadow:0 3px 12px rgba(20,35,60,.04);}
.metric-label {font-size:13px; color:#66758b; margin-bottom:8px;}
.metric-value {font-family:Manrope,sans-serif; font-size:27px; font-weight:800; color:#17243b;}
.metric-note {font-size:12px; color:#8793a5; margin-top:4px;}
.info-card {background:white; border:1px solid #e7ebf2; border-radius:14px; padding:20px;}
.result-risk {background:#fff1f0; border:1px solid #ffd1cc; border-radius:14px; padding:20px;}
.result-safe {background:#edfaf3; border:1px solid #c8eed8; border-radius:14px; padding:20px;}
div.stButton > button, div.stFormSubmitButton > button {background:#2463a6; color:white; border:0; border-radius:9px; font-weight:700; min-height:44px;}
div.stButton > button:hover, div.stFormSubmitButton > button:hover {background:#174c87; color:white;}
</style>
""", unsafe_allow_html=True)

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 📊 ChurnSense")
    st.caption("CUSTOMER RETENTION ANALYTICS")
    st.markdown("---")
    st.markdown("### Dataset")
    uploaded_file = st.file_uploader("Upload customer CSV", type=["csv"])
    st.markdown("---")
    st.caption("Model: Logistic Regression")
    st.caption("Problem: Binary classification")
    st.caption("Target column: Churn")

st.markdown("""
<div class="hero">
  <h1>Customer Churn Prediction</h1>
  <p>Understand customer behaviour, monitor churn patterns and identify customers who may leave your service.</p>
</div>
""", unsafe_allow_html=True)

if uploaded_file is None:
    st.markdown("""
    <div class="info-card">
      <h3 style="color:#17243b;margin-top:0">Welcome to your churn analytics dashboard</h3>
      <p style="color:#66758b">Upload your <b>Churn.csv</b> dataset from the sidebar to view customer insights,
      model performance and individual customer predictions.</p>
      <p style="color:#66758b;margin-bottom:0">Your CSV must contain a target column named <b>Churn</b> with Yes/No values (or 1/0).</p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

try:
    df = pd.read_csv(uploaded_file)
except Exception as e:
    st.error(f"Could not read the CSV file: {e}")
    st.stop()

if "Churn" not in df.columns:
    st.error("The uploaded dataset must contain a column named 'Churn'.")
    st.stop()

# ---------- Data preparation ----------
if "customerID" in df.columns:
    df = df.drop(columns=["customerID"])
if "TotalCharges" in df.columns:
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

target = df["Churn"].astype(str).str.strip().replace({"Yes": 1, "No": 0})
target = pd.to_numeric(target, errors="coerce")
valid = target.notna()
df = df.loc[valid].copy()
y = target.loc[valid].astype(int)
X = df.drop(columns=["Churn"])

if y.nunique() != 2:
    st.error("Churn must contain exactly two classes (Yes/No or 1/0).")
    st.stop()
if y.value_counts().min() < 2:
    st.error("There are not enough rows in one of the churn classes.")
    st.stop()

cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
num_cols = X.select_dtypes(include=["number"]).columns.tolist()

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])
preprocessor = ColumnTransformer([
    ("num", numeric_pipe, num_cols),
    ("cat", categorical_pipe, cat_cols)
])
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced"))
])

try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=16729, stratify=y
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
except Exception as e:
    st.error(f"Unable to train the model. Please check your dataset: {e}")
    st.stop()

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, zero_division=0)
recall = recall_score(y_test, predictions, zero_division=0)
f1 = f1_score(y_test, predictions, zero_division=0)
auc = roc_auc_score(y_test, probabilities)

# ---------- Dashboard ----------
overview_tab, prediction_tab, evaluation_tab = st.tabs(
    ["  📈  Dashboard Overview  ", "  🔍  Predict a Customer  ", "  🧪  Model Evaluation  "]
)

with overview_tab:
    st.markdown('<div class="section-title">Business Overview</div>', unsafe_allow_html=True)
    total = len(df)
    churned = int(y.sum())
    churn_rate = y.mean() * 100
    retained = total - churned

    cards = st.columns(4)
    metrics = [
        ("Total customers", f"{total:,}", "Records in uploaded dataset"),
        ("Churned customers", f"{churned:,}", "Customers marked as churned"),
        ("Retained customers", f"{retained:,}", "Customers marked as retained"),
        ("Overall churn rate", f"{churn_rate:.1f}%", "Share of customers who churned")
    ]
    for col, (label, value, note) in zip(cards, metrics):
        with col:
            st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title" style="margin-top:28px">Customer Churn Distribution</div>', unsafe_allow_html=True)
    left, right = st.columns([1.25, 1])
    with left:
        distribution = pd.DataFrame({
            "Customer status": ["Retained", "Churned"],
            "Customers": [retained, churned]
        }).set_index("Customer status")
        st.bar_chart(distribution, use_container_width=True)
    with right:
        st.markdown('<div class="info-card"><h4 style="color:#17243b;margin-top:0">Dataset snapshot</h4>', unsafe_allow_html=True)
        st.write(f"**Rows:** {df.shape[0]:,}")
        st.write(f"**Input features:** {X.shape[1]}")
        st.write(f"**Categorical features:** {len(cat_cols)}")
        st.write(f"**Numerical features:** {len(num_cols)}")
        st.write(f"**Missing values:** {int(X.isna().sum().sum()):,}")
        st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("Preview uploaded dataset"):
        st.dataframe(df.head(25), use_container_width=True)

with prediction_tab:
    st.markdown('<div class="section-title">Individual Customer Prediction</div>', unsafe_allow_html=True)
    st.write("Enter the customer's details. The model will estimate the probability of churn.")
    with st.form("customer_prediction_form"):
        input_values = {}
        columns = st.columns(2)
        for i, feature in enumerate(X.columns):
            with columns[i % 2]:
                if feature in cat_cols:
                    options = sorted(X[feature].dropna().unique().tolist(), key=lambda v: str(v))
                    if options:
                        input_values[feature] = st.selectbox(feature, options, key=f"cat_{feature}")
                    else:
                        input_values[feature] = st.text_input(feature, key=f"text_{feature}")
                else:
                    series = pd.to_numeric(X[feature], errors="coerce").dropna()
                    if series.empty:
                        input_values[feature] = st.number_input(feature, value=0.0, key=f"num_{feature}")
                    else:
                        minimum, maximum = float(series.min()), float(series.max())
                        default = float(series.median())
                        if minimum < maximum:
                            input_values[feature] = st.number_input(
                                feature, min_value=minimum, max_value=maximum,
                                value=min(max(default, minimum), maximum), key=f"num_{feature}"
                            )
                        else:
                            input_values[feature] = st.number_input(feature, value=minimum, key=f"num_{feature}")
        submitted = st.form_submit_button("Predict Customer Churn", use_container_width=True)

    if submitted:
        customer = pd.DataFrame([input_values], columns=X.columns)
        prediction = int(model.predict(customer)[0])
        probability = float(model.predict_proba(customer)[0][1])
        result_col, probability_col = st.columns([1.2, 1])
        with result_col:
            if prediction == 1:
                st.markdown(f'<div class="result-risk"><h3 style="color:#a52b25;margin-top:0">⚠️ High churn risk</h3><p style="color:#71312e;margin-bottom:0">The model predicts that this customer is likely to leave.</p></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="result-safe"><h3 style="color:#187343;margin-top:0">✓ Customer likely to stay</h3><p style="color:#285b42;margin-bottom:0">The model predicts that this customer is likely to remain.</p></div>', unsafe_allow_html=True)
        with probability_col:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Churn probability", f"{probability * 100:.2f}%")
            st.progress(probability)
            st.markdown("</div>", unsafe_allow_html=True)
        if prediction == 1:
            st.warning("Suggested action: Contact the customer, understand their concerns and consider a suitable retention offer.")
        else:
            st.success("Suggested action: Continue regular engagement and monitor customer satisfaction.")

with evaluation_tab:
    st.markdown('<div class="section-title">Model Performance</div>', unsafe_allow_html=True)
    st.caption("Evaluation uses a stratified 80/20 train-test split.")
    cols = st.columns(5)
    for col, label, value in zip(
        cols,
        ["Accuracy", "Precision", "Recall", "F1 score", "ROC-AUC"],
        [accuracy, precision, recall, f1, auc]
    ):
        with col:
            st.metric(label, f"{value * 100:.2f}%" if label != "ROC-AUC" else f"{value:.3f}")

    st.markdown('<div class="section-title" style="margin-top:25px">Confusion Matrix</div>', unsafe_allow_html=True)
    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
    cm_df = pd.DataFrame(cm, index=["Actual: No churn", "Actual: Churn"], columns=["Predicted: No churn", "Predicted: Churn"])
    st.dataframe(cm_df, use_container_width=True)

st.markdown("---")
st.caption("ChurnSense | Customer Churn Prediction | Logistic Regression | Machine Learning Project")
