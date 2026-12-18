# Student Academic Risk Predictor

A small, reproducible machine-learning project that estimates whether a student may receive a final mathematics grade below 10/20, using selected student and family-context features from the UCI Student Performance dataset.

> **Important:** The dataset does not contain a dropout label. This project predicts an academic-risk proxy (G3 < 10), not actual dropout. It is an educational proof of concept and must not be used to make decisions about real students.

## Features

- Logistic Regression classification model.
- Reproducible training script with a stratified train/test split.
- StandardScaler and a scikit-learn Pipeline.
- Streamlit interface for entering student details.
- Model score and simple linear feature-contribution explanation.
- Automated unit tests.
- Docker image and GitHub Actions test/build workflow.

## Technology

Python, pandas, scikit-learn, joblib, Streamlit and Docker. SHAP, databases, APIs, cloud services and deep learning are intentionally excluded to keep the project small and teachable.

## Dataset and target

Dataset: [UCI Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance), mathematics file (student-mat.csv).

- at_risk = 1 when final grade G3 < 10
- at_risk = 0 otherwise

Inputs: age, weekly study time, past failures, absences, mother's education, father's education, higher-education intention, home internet access and urban/rural address. G1, G2 and G3 are not input features.

The dataset contains 395 mathematics students from Portugal. Results may not generalize to other schools, regions or populations. The displayed score is not probability-calibrated.

## Run locally (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python train.py
streamlit run app.py
```

Open http://localhost:8501.

Run tests:

```powershell
python -m unittest discover -s tests -v
```

The first training run downloads the UCI dataset and saves the model and metrics under models/.

## Run with Docker

Install and start Docker Desktop, then:

```powershell
docker build -t student-academic-risk .
docker run --name student-risk-app -p 8501:8501 student-academic-risk
```

Open http://localhost:8501. The first Docker build downloads the UCI dataset and trains the model, so internet access is required.

## Project structure

```text
.
├── app.py
├── train.py
├── requirements.txt
├── Dockerfile
├── README.md
├── .dockerignore
├── .gitignore
├── .github/workflows/ci.yml
├── data/raw/.gitkeep
├── models/.gitkeep
└── tests/test_model.py
```

## Evaluation and limitations

Training reports accuracy, precision, recall, F1-score and a confusion matrix on a held-out test set. A single split on a small dataset can vary; these metrics are not evidence of real-world effectiveness.

- Do not enter identifiable information about real students.
- Do not use predictions to punish, exclude or label students.
- The dataset is from Portugal and is not representative evidence for schools in India.
- The model may reflect historical patterns and biases.
- Real-world use would require consent, privacy safeguards, local validation, human oversight and a careful assessment of harm.

## Attribution

Dataset: UCI Machine Learning Repository, Student Performance dataset, by Paulo Cortez and Alice Silva. Review the dataset's current terms before redistributing raw data.

Project code: add a license before accepting outside contributions.
