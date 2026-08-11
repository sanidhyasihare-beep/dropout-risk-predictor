# Student Dropout Risk Predictor

## Motivation
During my Societal Internship Program (SIP), I taught Math and Science to Class 9-10 students 
at a government school in Dihuta, Mandla district, Madhya Pradesh. I observed firsthand how 
factors like distance from school, parental education, and family circumstances affected 
students' engagement and academic performance — yet there was no systematic way for teachers 
to identify at-risk students early.

This project is a proof-of-concept machine learning tool that flags students at risk of 
academic failure/dropout, with explainable predictions a teacher could actually understand and act on.

## Dataset
UCI "Student Performance" dataset (secondary education, Portugal) — chosen because it closely 
mirrors the age group and feature types (parental education, travel time, family support, 
absences) relevant to my SIP experience, despite being from a different country.

## Approach
1. **Target engineering**: Since the dataset has no "dropout" label, I created an `at_risk` 
   target combining failing grade (G3 < 10), past failures, and high absenteeism (>=15).
2. **Feature engineering**: Added `low_parental_edu`, inspired by patterns I observed in Dihuta. 
   Validated it shows a real signal — 41% at-risk rate vs 22% for other students.
3. **Modeling**: Compared Logistic Regression and Random Forest. Logistic Regression was 
   chosen as the primary model despite lower accuracy, because it achieves higher recall on 
   the at-risk class (0.85 vs 0.76) — missing an at-risk student is a costlier error than a 
   false alarm.
4. **Explainability**: Used SHAP to show which factors drive each prediction, so results are 
   interpretable, not a black box.
5. **Interface**: Built a Streamlit app where a teacher can input student details and get a 
   risk score with a plain explanation.

## Limitations & Ethical Considerations
- This is a proof-of-concept, not deployment-ready. It uses a Portuguese dataset, not real 
  data from Dihuta or any Indian school.
- Deploying this on real students would require informed consent, data privacy safeguards 
  (especially since subjects are minors), and validation on actual local data.
- Care must be taken to avoid using proxy features that could encode bias (e.g., caste, 
  religion) even indirectly.
- False positives (flagging a student unnecessarily) are a lower-cost error than false 
  negatives (missing an at-risk student) — this shaped model selection.

## How to run
\`\`\`
pip install -r requirements.txt
streamlit run app.py
\`\`\`

## Tech stack
Python, scikit-learn, SHAP, Streamlit, pandas