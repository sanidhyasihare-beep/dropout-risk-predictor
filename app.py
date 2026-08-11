import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# Load the trained model and column structure
model = joblib.load('risk_model.pkl')
model_columns = joblib.load('model_columns.pkl')

st.title("Student Dropout Risk Predictor")
st.write("Enter a student's details to assess their dropout/performance risk.")

# --- Input form ---
st.header("Student Details")

age = st.slider("Age", 15, 22, 17)
studytime = st.selectbox("Weekly study time", [1, 2, 3, 4], 
                          format_func=lambda x: {1: "<2 hours", 2: "2-5 hours", 3: "5-10 hours", 4: ">10 hours"}[x])
failures = st.selectbox("Past class failures", [0, 1, 2, 3])
absences = st.slider("Number of absences", 0, 40, 2)
Medu = st.selectbox("Mother's education", [0, 1, 2, 3, 4],
                     format_func=lambda x: {0: "None", 1: "Primary", 2: "5th-9th grade", 3: "Secondary", 4: "Higher"}[x])
Fedu = st.selectbox("Father's education", [0, 1, 2, 3, 4],
                     format_func=lambda x: {0: "None", 1: "Primary", 2: "5th-9th grade", 3: "Secondary", 4: "Higher"}[x])
higher_yes = st.checkbox("Wants to pursue higher education", value=True)
internet_yes = st.checkbox("Has internet access at home", value=True)
address_U = st.checkbox("Lives in urban area (unchecked = rural)", value=True)

if st.button("Predict Risk"):
    # Build input row matching training columns
    input_dict = dict.fromkeys(model_columns, 0)
    input_dict['age'] = age
    input_dict['studytime'] = studytime
    input_dict['failures'] = failures
    input_dict['absences'] = absences
    input_dict['Medu'] = Medu
    input_dict['Fedu'] = Fedu
    if 'higher_yes' in input_dict:
        input_dict['higher_yes'] = int(higher_yes)
    if 'internet_yes' in input_dict:
        input_dict['internet_yes'] = int(internet_yes)
    if 'address_U' in input_dict:
        input_dict['address_U'] = int(address_U)

    input_df = pd.DataFrame([input_dict])[model_columns]

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    st.subheader("Result")
    if prediction == 1:
        st.error(f"⚠️ At Risk — Risk Score: {probability:.2f}")
    else:
        st.success(f"✅ Not At Risk — Risk Score: {probability:.2f}")

    # SHAP explanation
    st.subheader("Why this prediction?")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_df)

    fig, ax = plt.subplots()
    shap.force_plot(
        explainer.expected_value[1],
        shap_values[0, :, 1],
        input_df.iloc[0, :],
        matplotlib=True,
        show=False
    )
    st.pyplot(fig)