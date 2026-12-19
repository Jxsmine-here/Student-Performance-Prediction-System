"""
app.py
------
Streamlit dashboard for the Student Performance Predictor System.

Run:
    streamlit run app.py
"""

import json
import os

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

# ----------------------------------------------------------------------------
# Configuration (feature names must match model_training.py exactly)
# ----------------------------------------------------------------------------
DATA_FILE = "student_performance.csv"
MODEL_FILE = "best_model.pkl"
METRICS_FILE = "model_metrics.json"

FEATURE_COLUMNS = [
    "age", "study_hours", "attendance", "previous_score", "assignments_completed",
    "sleep_hours", "class_participation",
    "gender", "extracurricular", "internet_access", "parental_support", "tutoring",
]

CATEGORY_ORDER = ["Poor", "Average", "Good", "Excellent"]
CATEGORY_COLORS = {
    "Poor": "#dc2626",
    "Average": "#f59e0b",
    "Good": "#2563eb",
    "Excellent": "#16a34a",
}

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="wide")

# ----------------------------------------------------------------------------
# Custom CSS
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 2rem;}
    .main-title {font-size: 2.2rem; font-weight: 800; color: #1e3a8a; margin-bottom: 0;}
    .sub-title {color: #64748b; font-size: 1.05rem; margin-bottom: 1.2rem;}
    .metric-card {
        background: #ffffff; border-radius: 14px; padding: 18px 20px;
        border: 1px solid #e2e8f0; box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
        text-align: center; margin-bottom: 10px;
    }
    .metric-label {color: #64748b; font-size: 0.85rem; text-transform: uppercase; letter-spacing: .05em;}
    .metric-value {color: #1e3a8a; font-size: 1.9rem; font-weight: 800;}
    .result-card {
        border-radius: 16px; padding: 28px; text-align: center; color: white;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.18); margin-bottom: 12px;
    }
    .result-score {font-size: 3.4rem; font-weight: 800; line-height: 1.1;}
    .result-category {font-size: 1.5rem; font-weight: 600;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Cached loaders (not re-run on every Streamlit rerun)
# ----------------------------------------------------------------------------
@st.cache_data
def load_dataset(path: str):
    """Load the dataset, or return None if it does not exist."""
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


@st.cache_resource
def load_model(path: str):
    """Load the saved pipeline (preprocessing + model), or return None."""
    if not os.path.exists(path):
        return None
    return joblib.load(path)


@st.cache_data
def load_metrics(path: str):
    """Load model evaluation info, or return None if missing."""
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------------
def categorize_score(score: float) -> str:
    if score < 40:
        return "Poor"
    elif score < 60:
        return "Average"
    elif score < 80:
        return "Good"
    return "Excellent"


def metric_card(label: str, value: str) -> None:
    st.markdown(
        f"""<div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
            </div>""",
        unsafe_allow_html=True,
    )


def show_missing_dataset_message() -> None:
    st.error("Dataset not found.")
    st.info("Generate it first by running:  `python data_generation.py`")


def show_missing_model_message() -> None:
    st.error("Trained model not found.")
    st.info(
        "Train it first by running `python data_generation.py` "
        "and then `python model_training.py`."
    )


def interpretation_text(category: str) -> str:
    texts = {
        "Poor": "The model estimates a score in the Poor range. This student may benefit from additional academic support.",
        "Average": "The model estimates an Average score. There seems to be room for improvement in some areas.",
        "Good": "The model estimates a Good score. The entered habits look generally positive.",
        "Excellent": "The model estimates an Excellent score, which suggests strong academic habits overall.",
    }
    return texts[category]


def build_recommendations(row: dict) -> list:
    """General, non-guaranteed suggestions based on the entered values."""
    tips = []
    if row["study_hours"] < 3:
        tips.append("Building a more consistent daily study routine may help.")
    if row["attendance"] < 75:
        tips.append("Attending classes more regularly may support better understanding of the material.")
    if row["assignments_completed"] < 70:
        tips.append("Completing pending assignments may support learning and revision.")
    if row["sleep_hours"] < 6 or row["sleep_hours"] > 9:
        tips.append("A healthy and regular sleep schedule (roughly 7-8 hours) is generally recommended.")
    if row["class_participation"] < 5:
        tips.append("Participating more actively in class discussions may be beneficial.")
    if row["previous_score"] < 50:
        tips.append("Reviewing fundamentals from earlier topics may help close knowledge gaps.")
    if row["tutoring"] == "No" and row["previous_score"] < 60:
        tips.append("Extra tutoring or study groups could be worth considering.")
    if not tips:
        tips.append("The entered habits look healthy. Staying consistent is generally a good approach.")
    return tips


# ----------------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------------
def page_home(df: pd.DataFrame) -> None:
    st.markdown('<div class="main-title">🎓 Student Performance Predictor</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">A machine learning dashboard that predicts a student\'s final score '
        "from academic history, attendance, study habits and other factors.</div>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Total Students", f"{len(df):,}")
    with c2:
        metric_card("Average Score", f"{df['final_score'].mean():.1f}")
    with c3:
        metric_card("Highest Score", f"{df['final_score'].max():.1f}")
    with c4:
        metric_card("Average Attendance", f"{df['attendance'].mean():.1f}%")

    left, right = st.columns(2)
    with left:
        counts = df["performance_category"].value_counts().reindex(CATEGORY_ORDER).fillna(0)
        counts = counts.reset_index()
        counts.columns = ["Category", "Students"]
        fig = px.pie(
            counts, names="Category", values="Students", hole=0.45,
            color="Category", color_discrete_map=CATEGORY_COLORS,
            title="Performance Category Distribution",
        )
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = px.histogram(
            df, x="final_score", nbins=30, title="Final Score Distribution",
            color_discrete_sequence=["#2563eb"],
        )
        fig.update_layout(xaxis_title="Final Score", yaxis_title="Number of Students")
        st.plotly_chart(fig, width="stretch")

    left, right = st.columns(2)
    with left:
        fig = px.scatter(
            df, x="attendance", y="final_score", color="performance_category",
            color_discrete_map=CATEGORY_COLORS,
            category_orders={"performance_category": CATEGORY_ORDER},
            opacity=0.6, title="Attendance vs Final Score",
        )
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = px.scatter(
            df, x="study_hours", y="final_score", color="performance_category",
            color_discrete_map=CATEGORY_COLORS,
            category_orders={"performance_category": CATEGORY_ORDER},
            opacity=0.6, title="Study Hours vs Final Score",
        )
        st.plotly_chart(fig, width="stretch")


def page_prediction() -> None:
    st.markdown('<div class="main-title">🔮 Student Prediction</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Enter student details to get a prediction from the trained model.</div>',
        unsafe_allow_html=True,
    )

    model = load_model(MODEL_FILE)
    if model is None:
        show_missing_model_message()
        return

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.number_input("Age", min_value=15, max_value=35, value=20, step=1)
            gender = st.selectbox("Gender", ["Male", "Female", "Other"])
            study_hours = st.slider("Daily study hours", 0.0, 12.0, 4.0, 0.5)
            attendance = st.slider("Attendance (%)", 0.0, 100.0, 80.0, 1.0)
        with col2:
            previous_score = st.slider("Previous examination score", 0.0, 100.0, 62.0, 1.0)
            assignments_completed = st.slider("Assignments completed (%)", 0.0, 100.0, 75.0, 1.0)
            sleep_hours = st.slider("Daily sleep hours", 3.0, 12.0, 7.0, 0.5)
            class_participation = st.slider("Class participation score (1-10)", 1, 10, 5)
        with col3:
            extracurricular = st.selectbox("Extracurricular participation", ["Yes", "No"])
            internet_access = st.selectbox("Internet access", ["Yes", "No"])
            parental_support = st.selectbox("Parental support level", ["Low", "Medium", "High"], index=1)
            tutoring = st.selectbox("Receives additional tutoring", ["Yes", "No"], index=1)

        submitted = st.form_submit_button("Predict Student Performance", type="primary")

    if not submitted:
        return

    # Build a one-row DataFrame whose columns match the training data
    user_input = {
        "age": int(age),
        "study_hours": float(study_hours),
        "attendance": float(attendance),
        "previous_score": float(previous_score),
        "assignments_completed": float(assignments_completed),
        "sleep_hours": float(sleep_hours),
        "class_participation": int(class_participation),
        "gender": gender,
        "extracurricular": extracurricular,
        "internet_access": internet_access,
        "parental_support": parental_support,
        "tutoring": tutoring,
    }
    input_df = pd.DataFrame([user_input])[FEATURE_COLUMNS]

    # Safety check: the saved model must expect the same columns
    expected = list(getattr(model, "feature_names_in_", FEATURE_COLUMNS))
    if set(expected) != set(FEATURE_COLUMNS):
        st.error(
            "Feature mismatch between app.py and the trained model. "
            "Please re-run `python model_training.py`."
        )
        return
    input_df = input_df[expected]

    try:
        raw_prediction = float(model.predict(input_df)[0])
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        return

    score = min(max(raw_prediction, 0.0), 100.0)  # restrict to 0-100
    category = categorize_score(score)
    color = CATEGORY_COLORS[category]

    st.markdown("---")
    res_col, info_col = st.columns([1, 1.4])
    with res_col:
        st.markdown(
            f"""<div class="result-card" style="background:{color};">
                    <div>Predicted Final Score</div>
                    <div class="result-score">{score:.1f}</div>
                    <div class="result-category">{category}</div>
                </div>""",
            unsafe_allow_html=True,
        )
        st.progress(int(round(score)) / 100)
    with info_col:
        st.subheader("Interpretation")
        st.write(interpretation_text(category))
        st.subheader("Suggestions")
        st.caption("General suggestions only. They are not guaranteed to improve scores.")
        for tip in build_recommendations(user_input):
            st.markdown(f"- {tip}")

    with st.expander("View the input sent to the model"):
        st.dataframe(input_df, width="stretch")


def page_explorer(df: pd.DataFrame) -> None:
    st.markdown('<div class="main-title">🗂️ Dataset Explorer</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Browse, filter and download the student dataset.</div>',
        unsafe_allow_html=True,
    )

    f1, f2, f3 = st.columns(3)
    with f1:
        search = st.text_input("Search by Student ID (e.g. STU0012)")
    with f2:
        categories = st.multiselect("Performance category", CATEGORY_ORDER, default=CATEGORY_ORDER)
    with f3:
        genders = st.multiselect("Gender", sorted(df["gender"].unique()), default=sorted(df["gender"].unique()))
    score_range = st.slider("Final score range", 0.0, 100.0, (0.0, 100.0))

    filtered = df[
        df["performance_category"].isin(categories)
        & df["gender"].isin(genders)
        & df["final_score"].between(score_range[0], score_range[1])
    ]
    if search.strip():
        filtered = filtered[filtered["student_id"].str.contains(search.strip(), case=False, na=False)]

    st.write(f"**Full dataset dimensions:** {df.shape[0]} rows x {df.shape[1]} columns "
             f"| **Showing:** {len(filtered)} records")
    st.dataframe(filtered, width="stretch", height=380)

    st.download_button(
        "Download dataset as CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="student_performance.csv",
        mime="text/csv",
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Statistical summary")
        st.dataframe(df.describe().round(2), width="stretch")
    with right:
        st.subheader("Missing values")
        missing = df.isnull().sum().reset_index()
        missing.columns = ["Column", "Missing Values"]
        st.dataframe(missing, width="stretch", height=350)


def page_model_performance() -> None:
    st.markdown('<div class="main-title">📈 Model Performance</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Evaluation results of the best model on the held-out test set.</div>',
        unsafe_allow_html=True,
    )

    metrics = load_metrics(METRICS_FILE)
    if metrics is None:
        show_missing_model_message()
        return

    best = metrics["best_model_metrics"]
    st.success(f"Best model: **{metrics['best_model']}**")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("MAE", f"{best['MAE']:.3f}")
    with c2:
        metric_card("MSE", f"{best['MSE']:.3f}")
    with c3:
        metric_card("RMSE", f"{best['RMSE']:.3f}")
    with c4:
        metric_card("R² Score", f"{best['R2']:.3f}")

    st.subheader("All models compared")
    st.dataframe(pd.DataFrame(metrics["all_models"]).round(4), width="stretch")

    with st.expander("What do these metrics mean?", expanded=True):
        st.markdown(
            """
- **MAE** (Mean Absolute Error): the average size of the prediction error, in score points.
- **MSE** (Mean Squared Error): the average of squared errors. It penalises large mistakes more.
- **RMSE** (Root Mean Squared Error): the square root of MSE, in score points. Easier to interpret.
- **R² Score**: the share of score variation explained by the model. Closer to 1 is better.
            """
        )

    st.subheader("Visualizations")
    plots = [
        ("actual_vs_predicted.png", "Actual vs Predicted"),
        ("model_comparison.png", "Model Comparison"),
        ("feature_importance.png", "Feature Importance"),
    ]
    for filename, caption in plots:
        if os.path.exists(filename):
            st.image(filename, caption=caption)
        else:
            st.warning(f"`{filename}` not found. Re-run `python model_training.py`.")


# ----------------------------------------------------------------------------
# Main: sidebar navigation
# ----------------------------------------------------------------------------
def main() -> None:
    st.sidebar.title("🎓 Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["Home Dashboard", "Student Prediction", "Dataset Explorer", "Model Performance"],
    )
    st.sidebar.markdown("---")
    st.sidebar.caption("Student Performance Predictor\nBuilt with scikit-learn and Streamlit")

    df = load_dataset(DATA_FILE)

    if page == "Home Dashboard":
        if df is None:
            show_missing_dataset_message()
        else:
            page_home(df)
    elif page == "Student Prediction":
        page_prediction()
    elif page == "Dataset Explorer":
        if df is None:
            show_missing_dataset_message()
        else:
            page_explorer(df)
    else:
        page_model_performance()


if __name__ == "__main__":
    main()
