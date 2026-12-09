
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

# =========================
# 1. Page Configuration
# =========================

st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🎗️",
    layout="wide"
)

# =========================
# 2. Custom Styling
# =========================

st.markdown("""
<style>
.stApp {
    background-color: #F7F8FC;
}

[data-testid="stSidebar"] {
    background-color: #17243A;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.metric-card {
    background-color: white;
    padding: 22px;
    border-radius: 12px;
    border: 1px solid #E8EAF0;
    text-align: center;
}

.metric-value {
    font-size: 30px;
    font-weight: bold;
    color: #17243A;
}

.metric-label {
    color: #687386;
    font-size: 14px;
}

div.stButton > button {
    background-color: #D95D83;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 25px;
    font-weight: bold;
}

div.stButton > button:hover {
    background-color: #BC456B;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# =========================
# 3. Load Saved Model
# =========================

@st.cache_resource
def load_objects():
    model = joblib.load("breast_cancer_model.pkl")
    scaler = joblib.load("scaler.pkl")
    features = joblib.load("features.pkl")
    return model, scaler, features

try:
    model, scaler, features = load_objects()
except Exception as e:
    st.error(f"Error loading model files: {e}")
    st.stop()

# =========================
# 4. Sidebar Navigation
# =========================

st.sidebar.title("🎗️ Breast Cancer AI")
st.sidebar.caption("Machine Learning Dashboard")

page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Prediction", "Model Performance", "Feature Insights"]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "Educational machine learning project. "
    "Not intended for medical diagnosis."
)

# =========================
# 5. Overview Page
# =========================

if page == "Overview":

    st.title("Breast Cancer Prediction Dashboard")
    st.write(
        "An interactive machine learning system "
        "for predicting breast tumor classification."
    )

    st.markdown("### Model Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">96.49%</div>
            <div class="metric-label">Accuracy</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">92.86%</div>
            <div class="metric-label">Recall</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">95.12%</div>
            <div class="metric-label">F1 Score</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.subheader("Project Information")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Dataset**")
        st.write("Wisconsin Diagnostic Breast Cancer Dataset")
        st.markdown("**Algorithm**")
        st.write("Logistic Regression")

    with col2:
        st.markdown("**Selected Features**")
        st.write("10 Important Features")
        st.markdown("**Task**")
        st.write("Binary Classification")

    st.info(
        "This project is designed for educational purposes "
        "and does not replace professional medical evaluation."
    )

# =========================
# 6. Prediction Page
# =========================

elif page == "Prediction":

    st.title("🔬 Breast Cancer Prediction")
    st.write("Enter the 10 selected tumor measurements below.")

    feature_labels = {
        "radius_mean": "Mean Radius",
        "perimeter_mean": "Mean Perimeter",
        "area_mean": "Mean Area",
        "concavity_mean": "Mean Concavity",
        "concave points_mean": "Mean Concave Points",
        "area_se": "Area Standard Error",
        "radius_worst": "Worst Radius",
        "perimeter_worst": "Worst Perimeter",
        "area_worst": "Worst Area",
        "concave points_worst": "Worst Concave Points"
    }

    with st.form("prediction_form"):

        st.subheader("Tumor Measurements")

        input_values = {}

        col1, col2 = st.columns(2)

        for i, feature in enumerate(features):

            column = col1 if i % 2 == 0 else col2

            with column:
                input_values[feature] = st.number_input(
                    feature_labels.get(feature, feature),
                    min_value=0.0,
                    value=0.0,
                    format="%.6f",
                    key=feature
                )

        submitted = st.form_submit_button(
            "Predict Tumor Classification",
            use_container_width=True
        )

    if submitted:

        input_df = pd.DataFrame(
            [[input_values[f] for f in features]],
            columns=features
        )

        scaled_input = scaler.transform(input_df)

        prediction = model.predict(scaled_input)[0]

        probability = None
        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(scaled_input)[0]

        st.markdown("---")
        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("Prediction: Malignant")
        else:
            st.success("Prediction: Benign")

        if probability is not None:
            st.write("Model Probability Estimates")

            probability_df = pd.DataFrame({
                "Class": ["Benign", "Malignant"],
                "Probability": probability
            })

            fig = px.bar(
                probability_df,
                x="Class",
                y="Probability",
                color="Class",
                color_discrete_map={
                    "Benign": "#2A9D8F",
                    "Malignant": "#D95D83"
                },
                range_y=[0, 1],
                text_auto=".2%"
            )

            st.plotly_chart(fig, use_container_width=True)

        st.warning(
            "This is an educational model prediction, "
            "not a medical diagnosis."
        )

# =========================
# 7. Model Performance Page
# =========================

elif page == "Model Performance":

    st.title("📊 Model Performance")
    st.write("Evaluation results on the held-out test set.")

    performance = pd.DataFrame({
        "Metric": ["Accuracy", "Recall", "F1 Score"],
        "Score": [0.964912, 0.928571, 0.951220]
    })

    fig = px.bar(
        performance,
        x="Metric",
        y="Score",
        color="Metric",
        text=performance["Score"].apply(lambda x: f"{x:.2%}"),
        range_y=[0, 1],
        title="Final Logistic Regression Performance"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Evaluation Summary")

    st.write("""
    - Accuracy: 96.49%
    - Recall: 92.86%
    - F1 Score: 95.12%

    The model was evaluated using a separate test set.
    """)

# =========================
# 8. Feature Insights Page
# =========================

elif page == "Feature Insights":

    st.title("🎯 Selected Features")
    st.write(
        "The following 10 features were selected "
        "using SelectKBest with Mutual Information."
    )

    feature_df = pd.DataFrame({
        "Feature": features
    })

    fig = px.bar(
        feature_df,
        x="Feature",
        y=[1] * len(features),
        title="Selected Features",
        labels={"y": "Selected"},
        color_discrete_sequence=["#D95D83"]
    )

    fig.update_layout(
        showlegend=False,
        yaxis_visible=False,
        xaxis_tickangle=-45
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        feature_df,
        use_container_width=True,
        hide_index=True
    )

