
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🎗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# 2. CUSTOM CSS - LIGHT & DARK MODE
# ==================================================

st.markdown("""
<style>
/* Main Layout */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    border-right: 1px solid rgba(128,128,128,0.2);
}

/* Metric Cards */
div[data-testid="stMetric"] {
    background-color: var(--secondary-background-color);
    border: 1px solid rgba(128,128,128,0.2);
    padding: 18px;
    border-radius: 12px;
}

/* Metric Labels */
div[data-testid="stMetricLabel"] {
    font-weight: 600;
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button {
    background-color: #D95D83;
    color: white !important;
    border: none;
    border-radius: 9px;
    font-weight: 600;
    padding: 0.55rem 1rem;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #BC456B;
    color: white !important;
    border: none;
}

/* Input Fields */
.stNumberInput input {
    border-radius: 8px;
}

/* Section Divider */
hr {
    margin-top: 1.5rem;
    margin-bottom: 1.5rem;
    opacity: 0.25;
}

/* Custom Header */
.dashboard-subtitle {
    opacity: 0.75;
    font-size: 15px;
}

/* Footer */
.footer {
    text-align: center;
    opacity: 0.65;
    padding: 20px;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. LOAD MODEL AND PREPROCESSING FILES
# ==================================================

@st.cache_resource
def load_model_files():

    model = joblib.load("breast_cancer_model.pkl")
    scaler = joblib.load("scaler.pkl")
    features = joblib.load("features.pkl")

    return model, scaler, features


try:
    model, scaler, features = load_model_files()

except Exception as e:
    st.error(f"Unable to load model files: {e}")
    st.stop()


# ==================================================
# 4. PROJECT CONSTANTS
# ==================================================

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

cv_results = pd.DataFrame({
    "Model": [
        "KNN",
        "SVM",
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting"
    ],
    "Accuracy": [
        0.9648, 0.9714, 0.9736,
        0.9231, 0.9648, 0.9670
    ],
    "Precision": [
        0.9875, 0.9769, 0.9771,
        0.8996, 0.9641, 0.9646
    ],
    "Recall": [
        0.9176, 0.9471, 0.9529,
        0.8941, 0.9412, 0.9471
    ],
    "F1 Score": [
        0.9510, 0.9610, 0.9640,
        0.8962, 0.9519, 0.9553
    ]
})


# ==================================================
# 5. SIDEBAR NAVIGATION
# ==================================================

st.sidebar.title("🎗️ Breast Cancer AI")

st.sidebar.caption(
    "Machine Learning Prediction System"
)

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Prediction",
        "Model Performance",
        "Feature Insights"
    ]
)

st.sidebar.markdown("---")

st.sidebar.markdown("### Project Details")

st.sidebar.write("🧠 Logistic Regression")
st.sidebar.write("📊 10 Selected Features")
st.sidebar.write("🔬 Binary Classification")

st.sidebar.markdown("---")

st.sidebar.caption(
    "Educational and research project only."
)


# ==================================================
# 6. OVERVIEW PAGE
# ==================================================

if page == "Overview":

    st.title("🎗️ Breast Cancer Prediction Dashboard")

    st.markdown(
        '<p class="dashboard-subtitle">'
        'An interactive Machine Learning system for breast tumor '
        'classification using the Wisconsin Diagnostic Dataset.'
        '</p>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    # Dataset Statistics

    st.subheader("📊 Dataset Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Samples", "569")
    c2.metric("Original Features", "30")
    c3.metric("Selected Features", "10")
    c4.metric("Target Classes", "2")

    st.markdown("---")

    # Final Model Performance

    st.subheader("🏆 Final Model Performance")

    c1, c2, c3 = st.columns(3)

    c1.metric("Accuracy", "96.49%")
    c2.metric("Recall", "92.86%")
    c3.metric("F1 Score", "95.12%")

    st.caption(
        "Results calculated on the held-out test set "
        "using the final 10-feature Logistic Regression model."
    )

    st.markdown("---")

    # Dataset Information

    st.subheader("🧬 Dataset Information")

    left, right = st.columns(2)

    with left:

        st.markdown("### Dataset Details")

        st.write("**Dataset:** Wisconsin Diagnostic Breast Cancer")
        st.write("**Source:** UCI Machine Learning Repository")
        st.write("**Samples:** 569")
        st.write("**Original Features:** 30")

    with right:

        st.markdown("### Classification Details")

        st.write("**Target:** Diagnosis")
        st.write("**Benign Samples:** 357")
        st.write("**Malignant Samples:** 212")
        st.write("**Task:** Binary Classification")

    # Diagnosis Distribution

    target_data = pd.DataFrame({
        "Diagnosis": ["Benign", "Malignant"],
        "Samples": [357, 212]
    })

    fig = px.pie(
        target_data,
        names="Diagnosis",
        values="Samples",
        title="Diagnosis Distribution",
        hole=0.5,
        color="Diagnosis",
        color_discrete_map={
            "Benign": "#2A9D8F",
            "Malignant": "#D95D83"
        }
    )

    fig.update_layout(
        legend_title_text="Diagnosis"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown("---")

    # Project Workflow

    st.subheader("⚙️ Machine Learning Workflow")

    workflow = [
        "Data Collection and Loading",
        "Exploratory Data Analysis",
        "Data Cleaning and Preprocessing",
        "Feature Scaling using StandardScaler",
        "Feature Selection using Mutual Information",
        "Training Six Machine Learning Models",
        "Model Evaluation using Cross Validation",
        "Final Logistic Regression Model",
        "Model Saving and Deployment"
    ]

    for i, step in enumerate(workflow, 1):
        st.write(f"**{i}.** {step}")

    st.markdown("---")

    st.subheader("🎯 Selected Features")

    st.write(
        "The feature selection process reduced the original "
        "30 variables to 10 important features."
    )

    st.dataframe(
        pd.DataFrame({
            "Feature": features,
            "Description": [
                feature_labels.get(f, f) for f in features
            ]
        }),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    st.info(
        "This project is intended for educational and research "
        "purposes only. It is not a medical diagnostic tool."
    )


# ==================================================
# 7. PREDICTION PAGE
# ==================================================

elif page == "Prediction":

    st.title("🔬 Breast Cancer Prediction")

    st.write(
        "Enter the 10 selected tumor measurements "
        "to generate a model prediction."
    )

    st.markdown("---")

    st.subheader("Tumor Measurements")

    st.caption(
        "Enter numerical measurements using the same units "
        "and definitions as the original dataset."
    )

    with st.form("prediction_form"):

        input_values = {}

        col1, col2 = st.columns(2)

        for i, feature in enumerate(features):

            current_col = col1 if i % 2 == 0 else col2

            with current_col:

                input_values[feature] = st.number_input(
                    label=feature_labels.get(feature, feature),
                    min_value=0.0,
                    value=0.0,
                    format="%.6f",
                    help=f"Dataset feature: {feature}"
                )

        submitted = st.form_submit_button(
            "🔍 Predict Classification",
            use_container_width=True
        )

    if submitted:

        input_df = pd.DataFrame(
            [[input_values[f] for f in features]],
            columns=features
        )

        try:

            scaled_input = scaler.transform(input_df)

            prediction = model.predict(scaled_input)[0]

            st.markdown("---")

            st.subheader("Prediction Result")

            if prediction == 1:

                st.error(
                    "Model Prediction: Malignant"
                )

            else:

                st.success(
                    "Model Prediction: Benign"
                )

            # Probability estimates

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(
                    scaled_input
                )[0]

                probability_df = pd.DataFrame({
                    "Diagnosis": ["Benign", "Malignant"],
                    "Probability": probabilities
                })

                fig = px.bar(
                    probability_df,
                    x="Diagnosis",
                    y="Probability",
                    color="Diagnosis",
                    text=probability_df["Probability"].apply(
                        lambda x: f"{x:.2%}"
                    ),
                    color_discrete_map={
                        "Benign": "#2A9D8F",
                        "Malignant": "#D95D83"
                    },
                    title="Model Probability Estimates",
                    range_y=[0, 1]
                )

                fig.update_layout(
                    yaxis_tickformat=".0%"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

        except Exception as e:

            st.error(
                f"Prediction failed: {e}"
            )

        st.warning(
            "This prediction is generated by an educational "
            "machine learning model and must not be used "
            "for medical diagnosis or treatment decisions."
        )


# ==================================================
# 8. MODEL PERFORMANCE PAGE
# ==================================================

elif page == "Model Performance":

    st.title("📈 Model Performance Analysis")

    st.write(
        "Comparison of six Machine Learning algorithms "
        "using 5-Fold Stratified Cross Validation."
    )

    st.markdown("---")

    # Cross Validation Table

    st.subheader("Cross Validation Results")

    st.dataframe(
        cv_results.style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1 Score": "{:.2%}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    # Recall Comparison

    st.subheader("Recall Comparison")

    recall_fig = px.bar(
        cv_results.sort_values(
            "Recall", ascending=False
        ),
        x="Model",
        y="Recall",
        color="Model",
        text=cv_results.sort_values(
            "Recall", ascending=False
        )["Recall"].apply(
            lambda x: f"{x:.2%}"
        ),
        title="Average Recall Across 5 Folds"
    )

    recall_fig.update_layout(
        yaxis_tickformat=".0%",
        showlegend=False
    )

    st.plotly_chart(
        recall_fig,
        use_container_width=True
    )

    # Metrics Comparison

    st.subheader("All Metrics Comparison")

    selected_metric = st.selectbox(
        "Select Evaluation Metric",
        ["Accuracy", "Precision", "Recall", "F1 Score"]
    )

    metric_fig = px.bar(
        cv_results.sort_values(
            selected_metric, ascending=False
        ),
        x="Model",
        y=selected_metric,
        color="Model",
        text=cv_results.sort_values(
            selected_metric, ascending=False
        )[selected_metric].apply(
            lambda x: f"{x:.2%}"
        ),
        title=f"{selected_metric} Comparison"
    )

    metric_fig.update_layout(
        yaxis_tickformat=".0%",
        showlegend=False
    )

    st.plotly_chart(
        metric_fig,
        use_container_width=True
    )

    st.markdown("---")

    # Final Model

    st.subheader("🏆 Selected Model")

    st.success(
        "Logistic Regression was selected as the final model."
    )

    st.write(
        "It achieved the highest average Accuracy, Recall, "
        "and F1 Score among the six models in the recorded "
        "Cross Validation experiments."
    )

    st.markdown("### Final Test Set Results")

    c1, c2, c3 = st.columns(3)

    c1.metric("Accuracy", "96.49%")
    c2.metric("Recall", "92.86%")
    c3.metric("F1 Score", "95.12%")

    st.caption(
        "Note: The Cross Validation comparison above used the "
        "30 original features, while the final saved model "
        "was trained using the selected 10 features. "
        "These are separate experimental evaluations."
    )


# ==================================================
# 9. FEATURE INSIGHTS PAGE
# ==================================================

elif page == "Feature Insights":

    st.title("🎯 Feature Selection Insights")

    st.write(
        "The project used SelectKBest with Mutual Information "
        "to select the 10 most informative features."
    )

    st.markdown("---")

    st.subheader("Feature Selection Summary")

    c1, c2, c3 = st.columns(3)

    c1.metric("Original Features", "30")
    c2.metric("Selected Features", "10")
    c3.metric("Reduction", "66.67%")

    st.markdown("---")

    st.subheader("Selected Features")

    feature_df = pd.DataFrame({
        "Feature": features,
        "Description": [
            feature_labels.get(f, f) for f in features
        ]
    })

    st.dataframe(
        feature_df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    st.subheader("Feature Categories")

    category_data = pd.DataFrame({
        "Category": [
            "Mean Measurements",
            "Standard Error",
            "Worst Measurements"
        ],
        "Features": [5, 1, 4]
    })

    fig = px.bar(
        category_data,
        x="Category",
        y="Features",
        color="Category",
        text="Features",
        title="Selected Features by Measurement Category"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.info(
        "Mutual Information measures the dependency between "
        "each feature and the target variable. It was used "
        "to rank features during the selection process."
    )


# ==================================================
# 10. FOOTER
# ==================================================

st.markdown("---")

st.markdown(
    """
    <div class="footer">
        Breast Cancer Prediction | Machine Learning Project
        <br>
        Educational and Research Purposes Only
    </div>
    """,
    unsafe_allow_html=True
)
