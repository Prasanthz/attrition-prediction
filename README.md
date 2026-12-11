# Employee Attrition Prediction

Predicts whether an employee is likely to leave (`Attrition = Yes/No`) using
scikit-learn, with a Streamlit web app.

## Structure
```
attrition-prediction/
├── data/                      # put the CSV here
├── src/train.py               # trains 3 models, saves the best
├── app.py                     # Streamlit app
├── generate_sample_data.py    # fake data, only to test the project
├── models/                    # saved model (created by train.py)
├── reports/                   # charts (created by train.py)
└── requirements.txt
```

## Setup
```bash
python -m venv venv
venv\Scripts\activate        # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

## Data
Download **IBM HR Analytics Employee Attrition & Performance** from Kaggle and
save it as `data/HR-Employee-Attrition.csv`
(original name: `WA_Fn-UseC_-HR-Employee-Attrition.csv`).

No Kaggle account? Run `python generate_sample_data.py` to create a synthetic
file so you can test the pipeline (results will not be real).

## Run
```bash
python src/train.py        # trains, prints metrics, saves model + charts
streamlit run app.py       # opens the web app
```

## What it does
1. Converts Attrition Yes/No to 1/0 and drops useless columns
2. Scales numbers, one-hot encodes text columns
3. Trains Logistic Regression, Random Forest, Gradient Boosting
4. Picks the best by ROC-AUC, saves it
5. Creates a confusion matrix and feature importance chart

## Ideas to extend
- Add XGBoost, tune with GridSearchCV
- Use SMOTE for class imbalance
- Deploy the app on Streamlit Community Cloud
