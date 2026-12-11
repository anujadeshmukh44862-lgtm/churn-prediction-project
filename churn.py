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
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# -------------------------------------------------
# PAGE CONFIGURATION
# -------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Churn Prediction")
st.markdown(
    "### Predict whether a customer is likely to leave the service."
)

st.write(
    "This application uses Machine Learning and Logistic Regression "
    "to predict customer churn."
)

st.divider()

# -------------------------------------------------
# DATASET UPLOAD
# -------------------------------------------------

st.sidebar.header("Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload Churn Dataset (CSV)",
    type=["csv"]
)

if uploaded_file is None:
    st.info("Please upload your Churn.csv dataset from the sidebar.")
    st.stop()

df = pd.read_csv(uploaded_file)

# -------------------------------------------------
# DATA PREPROCESSING
# -------------------------------------------------

if "Churn" not in df.columns:
    st.error("The dataset must contain a 'Churn' column.")
    st.stop()

# Remove customer ID because it is not a useful
# generalizable prediction feature.
if "customerID" in df.columns:
    df = df.drop(columns=["customerID"])

# Convert TotalCharges to numeric if present.
if "TotalCharges" in df.columns:
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

# Convert target variable
df["Churn"] = df["Churn"].astype(str).str.strip()

df["Churn"] = df["Churn"].replace({
    "Yes": 1,
    "No": 0
})

df["Churn"] = pd.to_numeric(
    df["Churn"], errors="coerce"
)

df = df.dropna(subset=["Churn"])

# Separate input and target
X = df.drop(columns=["Churn"])
y = df["Churn"].astype(int)

if y.nunique() != 2:
    st.error("The Churn target must contain two classes: Yes and No.")
    st.stop()

if y.value_counts().min() < 2:
    st.error("Not enough records in one of the churn classes.")
    st.stop()

# Identify categorical and numerical columns
categorical_features = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

numerical_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

# -------------------------------------------------
# PREPROCESSING PIPELINE
# -------------------------------------------------

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# -------------------------------------------------
# TRAIN LOGISTIC REGRESSION MODEL
# -------------------------------------------------

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced"
    ))
])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=16729,
    stratify=y
)

model.fit(X_train, y_train)

# Predictions
pred = model.predict(X_test)
pred_prob = model.predict_proba(X_test)[:, 1]

# -------------------------------------------------
# DASHBOARD METRICS
# -------------------------------------------------

st.subheader("📈 Model Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Accuracy",
    f"{accuracy_score(y_test, pred) * 100:.2f}%"
)

col2.metric(
    "Precision",
    f"{precision_score(y_test, pred, zero_division=0) * 100:.2f}%"
)

col3.metric(
    "Recall",
    f"{recall_score(y_test, pred, zero_division=0) * 100:.2f}%"
)

col4.metric(
    "F1 Score",
    f"{f1_score(y_test, pred, zero_division=0) * 100:.2f}%"
)

st.divider()

# -------------------------------------------------
# DATASET INFORMATION
# -------------------------------------------------

st.subheader("📁 Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Customers", f"{len(df):,}")
col2.metric("Churned Customers", f"{int(y.sum()):,}")
col3.metric(
    "Churn Rate",
    f"{y.mean() * 100:.2f}%"
)

with st.expander("View Dataset"):
    st.dataframe(df.head(20), use_container_width=True)

# -------------------------------------------------
# CHURN DISTRIBUTION
# -------------------------------------------------

st.subheader("Customer Churn Distribution")

churn_counts = y.value_counts().reindex(
    [0, 1], fill_value=0
)

chart_df = pd.DataFrame({
    "Customer Status": ["Not Churned", "Churned"],
    "Customers": churn_counts.values
})

st.bar_chart(
    chart_df.set_index("Customer Status")
)

# -------------------------------------------------
# CONFUSION MATRIX AND ROC AUC
# -------------------------------------------------

st.subheader("Model Evaluation")

col1, col2 = st.columns(2)

with col1:
    st.write("Confusion Matrix")
    cm = confusion_matrix(y_test, pred)
    st.dataframe(
        pd.DataFrame(
            cm,
            index=["Actual No", "Actual Yes"],
            columns=["Predicted No", "Predicted Yes"]
        )
    )

with col2:
    auc = roc_auc_score(y_test, pred_prob)
    st.metric("ROC-AUC Score", f"{auc:.4f}")

st.divider()

# -------------------------------------------------
# CUSTOMER CHURN PREDICTION
# -------------------------------------------------

st.header("🔍 Predict Customer Churn")

st.write(
    "Enter the customer details below to predict "
    "whether the customer is likely to leave."
)

with st.form("customer_form"):

    input_values = {}

    cols = st.columns(2)

    for i, feature in enumerate(X.columns):

        with cols[i % 2]:

            if feature in categorical_features:

                options = sorted(
                    X[feature].dropna().unique().tolist(),
                    key=lambda value: str(value)
                )

                if len(options) == 0:
                    st.warning(f"No values available for {feature}")
                    continue

                input_values[feature] = st.selectbox(
                    feature,
                    options
                )

            else:

                series = pd.to_numeric(
                    X[feature], errors="coerce"
                ).dropna()

                if len(series) == 0:
                    input_values[feature] = st.number_input(
                        feature,
                        value=0.0
                    )
                else:
                    minimum = float(series.min())
                    maximum = float(series.max())
                    default = float(series.median())

                    if minimum == maximum:
                        input_values[feature] = st.number_input(
                            feature,
                            value=minimum
                        )
                    else:
                        input_values[feature] = st.number_input(
                            feature,
                            min_value=minimum,
                            max_value=maximum,
                            value=default
                        )

    submitted = st.form_submit_button(
        "Predict Customer Churn",
        use_container_width=True
    )

# -------------------------------------------------
# DISPLAY PREDICTION
# -------------------------------------------------

if submitted:

    input_df = pd.DataFrame(
        [input_values],
        columns=X.columns
    )

    prediction = model.predict(input_df)[0]

    probability = model.predict_proba(input_df)[0][1]

    st.divider()
    st.subheader("Prediction Result")

    col1, col2 = st.columns(2)

    with col1:
        if prediction == 1:
            st.error("⚠️ Customer is likely to CHURN")
        else:
            st.success("✅ Customer is likely to STAY")

    with col2:
        st.metric(
            "Churn Probability",
            f"{probability * 100:.2f}%"
        )

    st.progress(float(probability))

    if prediction == 1:
        st.warning(
            "Recommended Action: Consider customer retention "
            "strategies, personalized offers and service improvements."
        )
    else:
        st.success(
            "The customer is predicted to remain with the service."
        )

st.divider()

st.caption(
    "Customer Churn Prediction | Logistic Regression | "
    "Machine Learning Project"
)