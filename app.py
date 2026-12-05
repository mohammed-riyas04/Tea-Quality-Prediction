import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import os

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Tea Quality Predictor",
    page_icon="🍵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@500;700&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Main background */
.stApp {
    background-color: #0e1a12;
    color: #e8ede4;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #152019 !important;
    border-right: 1px solid #2a3d2e;
}

/* Title */
.main-title {
    font-family: 'Playfair Display', serif;
    font-size: 2.8rem;
    font-weight: 700;
    color: #c8e6c0;
    letter-spacing: -0.5px;
    margin-bottom: 0;
}
.main-subtitle {
    font-family: 'DM Sans', sans-serif;
    font-size: 1rem;
    color: #7a9e80;
    margin-top: 4px;
    margin-bottom: 2rem;
}

/* Cards */
.card {
    background: #152019;
    border: 1px solid #2a3d2e;
    border-radius: 14px;
    padding: 1.5rem;
    margin-bottom: 1rem;
}

/* Grade badges */
.grade-a {
    background: linear-gradient(135deg, #1a4a2e, #2d7a4a);
    border: 1px solid #3daa60;
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
}
.grade-b {
    background: linear-gradient(135deg, #3d3010, #7a5c10);
    border: 1px solid #c49a20;
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
}
.grade-c {
    background: linear-gradient(135deg, #3d1010, #7a2020);
    border: 1px solid #c43030;
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
}
.grade-title {
    font-family: 'Playfair Display', serif;
    font-size: 3.5rem;
    font-weight: 700;
    margin: 0;
}
.grade-label {
    font-size: 1rem;
    font-weight: 500;
    margin-top: 0.5rem;
    opacity: 0.85;
}

/* Metric boxes */
.metric-box {
    background: #1a2d1e;
    border: 1px solid #2a3d2e;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    text-align: center;
}
.metric-value {
    font-family: 'Playfair Display', serif;
    font-size: 2rem;
    font-weight: 700;
    color: #c8e6c0;
}
.metric-label {
    font-size: 0.75rem;
    color: #7a9e80;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 2px;
}

/* Slider labels */
.feature-label {
    font-size: 0.8rem;
    color: #7a9e80;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    margin-bottom: 2px;
}

/* Section headers */
.section-header {
    font-family: 'Playfair Display', serif;
    font-size: 1.3rem;
    color: #c8e6c0;
    margin-bottom: 1rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid #2a3d2e;
}

/* Button */
.stButton > button {
    background: linear-gradient(135deg, #2d7a4a, #3daa60) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    font-size: 1rem !important;
    padding: 0.7rem 2rem !important;
    width: 100% !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #3daa60, #50c878) !important;
    transform: translateY(-1px) !important;
}

/* Streamlit default overrides */
[data-testid="stMetricValue"] { color: #c8e6c0 !important; }
.stSlider [data-baseweb="slider"] { color: #3daa60 !important; }
div[data-testid="stSlider"] > div > div > div > div {
    background: #3daa60 !important;
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    background: #152019 !important;
    border-radius: 10px;
    padding: 4px;
}
.stTabs [data-baseweb="tab"] {
    color: #7a9e80 !important;
    font-family: 'DM Sans', sans-serif !important;
}
.stTabs [aria-selected="true"] {
    background: #2a3d2e !important;
    color: #c8e6c0 !important;
    border-radius: 8px !important;
}

/* Divider */
hr { border-color: #2a3d2e !important; }

/* DataFrame */
[data-testid="stDataFrame"] { background: #152019 !important; }
</style>
""", unsafe_allow_html=True)


# ── Load model artifacts ────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    try:
        model    = joblib.load("models/xgboost_model.pkl")
        scaler   = joblib.load("models/scaler.pkl")
        le       = joblib.load("models/label_encoder.pkl")
        features = joblib.load("models/feature_names.pkl")
        return model, scaler, le, features, True
    except FileNotFoundError:
        return None, None, None, None, False

model, scaler, le, feature_names, model_loaded = load_artifacts()


# ── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<p class="section-header">🍵 Tea Quality System</p>', unsafe_allow_html=True)
    st.markdown('<p style="color:#7a9e80;font-size:0.85rem;">Adjust parameters to predict the quality grade of tea based on agri-climatic and processing conditions.</p>', unsafe_allow_html=True)
    st.markdown("---")

    st.markdown('<p class="section-header">🌱 Agri-Climatic</p>', unsafe_allow_html=True)

    soil_ph       = st.slider("Soil pH",              4.5,  6.5,  5.5,  step=0.01)
    temperature   = st.slider("Temperature (°C)",     18.0, 35.0, 25.9, step=0.1)
    rainfall      = st.slider("Rainfall (mm)",        81.0, 300.0,191.0,step=1.0)
    humidity      = st.slider("Humidity (%)",         50.0, 95.0, 71.0, step=0.5)
    leaf_age      = st.slider("Leaf Age (days)",      5,    29,   15)
    pluck_interval= st.slider("Plucking Interval (days)", 7, 19,  12)

    st.markdown("---")
    st.markdown('<p class="section-header">⚙️ Processing</p>', unsafe_allow_html=True)

    ferment_time  = st.slider("Fermentation Time (min)", 45, 119, 79)
    drying_temp   = st.slider("Drying Temperature (°C)", 70, 109, 89)

    st.markdown("---")
    predict_btn = st.button("🔍 Predict Quality", type="primary")


# ── Main content ────────────────────────────────────────────────────────────────
st.markdown('<h1 class="main-title">Tea Quality Predictor</h1>', unsafe_allow_html=True)
st.markdown('<p class="main-subtitle">Feature-Based Tea Quality Prediction Using Machine Learning · XGBoost Model</p>', unsafe_allow_html=True)

# Tabs
tab1, tab2, tab3 = st.tabs(["🎯 Prediction", "📊 Model Insights", "📋 About"])

# ── TAB 1: Prediction ───────────────────────────────────────────────────────────
with tab1:
    if not model_loaded:
        st.warning("⚠️ Model files not found. Please run the notebook first to train and save the model, then relaunch this app.")
        st.code("""
# Run all cells in notebooks/tea_mode.ipynb first.
# Then restart Streamlit:
streamlit run app.py
        """)
    else:
        if predict_btn:
            # Build input array in correct feature order
            input_values = [soil_ph, temperature, rainfall, humidity,
                            leaf_age, pluck_interval, ferment_time, drying_temp]
            input_array  = np.array([input_values])
            input_scaled = scaler.transform(input_array)

            pred       = model.predict(input_scaled)[0]
            proba      = model.predict_proba(input_scaled)[0]
            grade      = le.inverse_transform([pred])[0]
            confidence = proba[pred] * 100

            # Grade config
            grade_info = {
                "A": {
                    "css": "grade-a",
                    "emoji": "🥇",
                    "color": "#3daa60",
                    "label": "Premium Quality",
                    "desc": "Highest grade tea. Commands the best market price. Ideal agri-climatic and processing conditions were met.",
                    "muted": "#7ecf9a"
                },
                "B": {
                    "css": "grade-b",
                    "emoji": "🥈",
                    "color": "#c49a20",
                    "label": "Good Quality",
                    "desc": "Good commercial grade. Sold at standard market price. Minor deviations from optimal conditions.",
                    "muted": "#d4ba60"
                },
                "C": {
                    "css": "grade-c",
                    "emoji": "🥉",
                    "color": "#c43030",
                    "label": "Acceptable Quality",
                    "desc": "Acceptable grade. Often used in blends or bulk purchasing. Processing conditions need improvement.",
                    "muted": "#d47070"
                }
            }
            g = grade_info[grade]

            col_result, col_metrics = st.columns([1, 1])

            with col_result:
                st.markdown(f"""
                <div class="{g['css']}">
                    <p class="grade-title" style="color:{g['color']}">{g['emoji']} Grade {grade}</p>
                    <p class="grade-label" style="color:{g['muted']}">{g['label']}</p>
                    <p style="font-size:0.85rem;color:{g['muted']};margin-top:0.8rem;opacity:0.8">{g['desc']}</p>
                </div>
                """, unsafe_allow_html=True)

            with col_metrics:
                st.markdown(f"""
                <div class="metric-box" style="margin-bottom:0.8rem">
                    <div class="metric-value">{confidence:.1f}%</div>
                    <div class="metric-label">Confidence Score</div>
                </div>
                """, unsafe_allow_html=True)

                # Probability chart
                fig, ax = plt.subplots(figsize=(5, 2.8))
                fig.patch.set_facecolor('#152019')
                ax.set_facecolor('#152019')

                grades_list = le.classes_
                colors_list = ['#3daa60', '#c49a20', '#c43030']
                bars = ax.barh(grades_list, proba,
                               color=colors_list, height=0.5,
                               edgecolor='none')
                for bar, p in zip(bars, proba):
                    ax.text(bar.get_width() + 0.015,
                            bar.get_y() + bar.get_height() / 2,
                            f'{p:.1%}', va='center',
                            color='#c8e6c0', fontsize=11, fontweight='500')

                ax.set_xlim(0, 1.25)
                ax.set_xlabel("Probability", color='#7a9e80', fontsize=9)
                ax.set_title("Grade Probabilities", color='#c8e6c0',
                             fontsize=11, pad=10)
                ax.tick_params(colors='#7a9e80')
                for spine in ax.spines.values():
                    spine.set_edgecolor('#2a3d2e')
                ax.xaxis.label.set_color('#7a9e80')
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

            # Input summary table
            st.markdown("---")
            st.markdown('<p class="section-header">📝 Input Summary</p>', unsafe_allow_html=True)
            summary_df = pd.DataFrame({
                "Parameter": ["Soil pH", "Temperature (°C)", "Rainfall (mm)",
                               "Humidity (%)", "Leaf Age (days)",
                               "Plucking Interval (days)",
                               "Fermentation Time (min)", "Drying Temp (°C)"],
                "Value": input_values
            })
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

        else:
            # Default state — show instructions
            st.markdown("""
            <div class="card" style="text-align:center;padding:3rem;">
                <p style="font-size:3rem;margin:0">🍵</p>
                <p style="font-family:'Playfair Display',serif;font-size:1.5rem;color:#c8e6c0;margin:0.5rem 0">
                    Adjust the parameters in the sidebar
                </p>
                <p style="color:#7a9e80;font-size:0.95rem">
                    Set your agri-climatic and processing values on the left,<br>
                    then click <strong style="color:#3daa60">Predict Quality</strong> to get the grade.
                </p>
            </div>
            """, unsafe_allow_html=True)

            # Show feature overview
            st.markdown('<p class="section-header">📌 Features Used</p>', unsafe_allow_html=True)
            feat_data = {
                "Feature": ["Soil pH", "Temperature", "Rainfall", "Humidity",
                            "Leaf Age", "Plucking Interval", "Fermentation Time", "Drying Temp"],
                "Range": ["4.5 – 6.5", "18 – 35°C", "81 – 300mm", "50 – 95%",
                          "5 – 29 days", "7 – 19 days", "45 – 119 min", "70 – 109°C"],
                "Type": ["Soil", "Climate", "Climate", "Climate",
                         "Agricultural", "Agricultural", "Processing", "Processing"]
            }
            st.dataframe(pd.DataFrame(feat_data), use_container_width=True, hide_index=True)


# ── TAB 2: Model Insights ────────────────────────────────────────────────────────
with tab2:
    st.markdown('<p class="section-header">Model Performance Comparison</p>', unsafe_allow_html=True)

    # Static results from the paper / training
    model_results = {
        "Logistic Regression": 0.78,
        "Decision Tree":       0.81,
        "Random Forest":       0.87,
        "XGBoost":             0.89
    }

    col_chart, col_table = st.columns([3, 2])

    with col_chart:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        fig.patch.set_facecolor('#152019')
        ax.set_facecolor('#152019')

        bar_colors = ['#3d5a40', '#4d7a50', '#6aaa6a', '#3daa60']
        bars = ax.bar(model_results.keys(), model_results.values(),
                      color=bar_colors, edgecolor='none', width=0.5)
        for bar, val in zip(bars, model_results.values()):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f'{val:.0%}', ha='center',
                    color='#c8e6c0', fontsize=10, fontweight='500')

        ax.set_ylim(0.70, 0.95)
        ax.set_ylabel("Accuracy", color='#7a9e80', fontsize=9)
        ax.set_title("Accuracy Comparison", color='#c8e6c0', fontsize=11, pad=10)
        ax.tick_params(colors='#7a9e80', labelsize=8)
        plt.xticks(rotation=12)
        for spine in ax.spines.values():
            spine.set_edgecolor('#2a3d2e')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col_table:
        perf_df = pd.DataFrame({
            "Model": list(model_results.keys()),
            "Accuracy": [f"{v:.0%}" for v in model_results.values()],
            "Status": ["Baseline", "Improved", "Good", "✅ Best"]
        })
        st.dataframe(perf_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # Show charts if they exist
    col_cm, col_fi = st.columns(2)
    with col_cm:
        st.markdown('<p class="section-header">Confusion Matrix</p>', unsafe_allow_html=True)
        if os.path.exists("outputs/confusion_matrix.png"):
            st.image("outputs/confusion_matrix.png", use_column_width=True)
        else:
            st.info("Run the notebook first to generate this chart.")

    with col_fi:
        st.markdown('<p class="section-header">Feature Importance</p>', unsafe_allow_html=True)
        if os.path.exists("outputs/feature_importance.png"):
            st.image("outputs/feature_importance.png", use_column_width=True)
        else:
            st.info("Run the notebook first to generate this chart.")


# ── TAB 3: About ────────────────────────────────────────────────────────────────
with tab3:
    st.markdown('<p class="section-header">About This Project</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div class="card">
            <p style="font-family:'Playfair Display',serif;font-size:1.1rem;color:#c8e6c0">
                Feature-Based Tea Quality Prediction Using Machine Learning
            </p>
            <p style="color:#7a9e80;font-size:0.875rem;line-height:1.7">
                This project predicts the quality grade of tea (A, B, or C)
                using supervised machine learning models trained on agri-climatic
                and processing parameters. Four algorithms were evaluated:
                Logistic Regression, Decision Tree, Random Forest, and XGBoost.
                XGBoost achieved the best accuracy of 89%.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="card">
            <p style="font-family:'Playfair Display',serif;font-size:1.1rem;color:#c8e6c0">
                Dataset
            </p>
            <p style="color:#7a9e80;font-size:0.875rem;line-height:1.7">
                • 778 tea samples from multiple estates<br>
                • 8 features: soil, climate & processing<br>
                • 3 quality grades: A (Premium), B (Good), C (Acceptable)<br>
                • No missing values<br>
                • Balanced class distribution
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
        <p style="font-family:'Playfair Display',serif;font-size:1.1rem;color:#c8e6c0">
            Tech Stack
        </p>
        <p style="color:#7a9e80;font-size:0.875rem">
            Python · Scikit-learn · XGBoost · Pandas · NumPy · Matplotlib · Seaborn · Streamlit
        </p>
    </div>
    """, unsafe_allow_html=True)
