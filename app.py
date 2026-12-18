from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "risk_model.joblib"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"

st.set_page_config(page_title="Student Academic Risk Predictor", page_icon="🎓", layout="centered")


@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists():
        return None, None
    model = joblib.load(MODEL_PATH)
    metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
    return model, metrics


model, metrics = load_artifacts()
st.title("🎓 Student Academic Risk Predictor")
st.write(
    "A machine-learning proof of concept that estimates whether a student "
    "may receive a final mathematics grade below 10/20."
)
st.info(
    "Educational demonstration only. This is not a validated dropout detector "
    "and must not be used to make decisions about real students."
)

if model is None:
    st.warning("The trained model is not available yet.")
    st.code("python train.py\nstreamlit run app.py", language="bash")
    st.stop()

with st.expander("About this model"):
    st.write(
        "The model uses the UCI Student Performance mathematics dataset. "
        "The target is G3 < 10. G1, G2 and G3 are excluded from input features."
    )
    if metrics:
        c1, c2, c3 = st.columns(3)
        c1.metric("Test accuracy", f"{metrics.get('accuracy', 0):.2%}")
        c2.metric("At-risk precision", f"{metrics.get('precision_at_risk', 0):.2%}")
        c3.metric("At-risk recall", f"{metrics.get('recall_at_risk', 0):.2%}")

st.header("Student details")
with st.form("student_form"):
    col1, col2 = st.columns(2)
    with col1:
        age = st.slider("Age", 15, 22, 17)
        studytime = st.selectbox(
            "Weekly study time", [1, 2, 3, 4],
            format_func=lambda x: {1: "< 2 hours", 2: "2–5 hours", 3: "5–10 hours", 4: "> 10 hours"}[x],
        )
        failures = st.selectbox("Past class failures", [0, 1, 2, 3])
        absences = st.slider("Number of absences", 0, 40, 2)
    with col2:
        medu = st.selectbox("Mother's education", [0, 1, 2, 3, 4])
        fedu = st.selectbox("Father's education", [0, 1, 2, 3, 4])
        higher = st.selectbox("Wants to pursue higher education", ["yes", "no"])
        internet = st.selectbox("Internet access at home", ["yes", "no"])
        address = st.selectbox("Home address", ["Urban", "Rural"])
    submitted = st.form_submit_button("Estimate academic risk", type="primary")

if submitted:
    row = pd.DataFrame([{
        "age": age, "studytime": studytime, "failures": failures,
        "absences": absences, "Medu": medu, "Fedu": fedu,
        "higher": int(higher == "yes"),
        "internet": int(internet == "yes"),
        "address": int(address == "Urban"),
    }])
    score = float(model.predict_proba(row)[0, 1])
    st.subheader("Model estimate")
    st.metric("Model score for final grade below 10/20", f"{score:.1%}")
    if score >= 0.5:
        st.warning("The model classifies this example as higher academic risk.")
    else:
        st.success("The model classifies this example as lower academic risk.")
    st.caption(
        "This is an uncalibrated model score from a small historical dataset, "
        "not a reliable individual probability or a guarantee of an outcome."
    )

    scaler = model.named_steps["scaler"]
    classifier = model.named_steps["classifier"]
    contributions = scaler.transform(row)[0] * classifier.coef_[0]
    explanation = pd.DataFrame({
        "Feature": row.columns,
        "Contribution": contributions,
    })
    explanation["Effect"] = explanation["Contribution"].apply(
        lambda value: "Pushes estimate higher" if value > 0 else "Pushes estimate lower"
    )
    explanation["Absolute contribution"] = explanation["Contribution"].abs()
    explanation = explanation.sort_values("Absolute contribution", ascending=False).head(5)
    st.subheader("What influenced this estimate?")
    st.write(
        "These are the largest contributions from the Logistic Regression calculation, "
        "not causes of academic outcomes."
    )
    st.dataframe(
        explanation[["Feature", "Effect", "Contribution"]].round(3),
        use_container_width=True,
        hide_index=True,
    )
