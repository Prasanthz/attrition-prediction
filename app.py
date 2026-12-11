import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Employee Attrition Predictor", page_icon="👥", layout="centered")

model_path = ROOT / "models" / "attrition_model.joblib"
if not model_path.exists():
    st.error("Model not found. Please run `python src/train.py` first.")
    st.stop()


@st.cache_resource
def load():
    m = joblib.load(model_path)
    meta = json.loads((ROOT / "models" / "meta.json").read_text())
    return m, meta


model, meta = load()
ND, CD = meta["num_defaults"], meta["cat_defaults"]
FEATURES = meta["num_cols"] + meta["cat_cols"]

# ---------- labels, hints and word-scales for every field ----------
LABEL = {
    "Age": "Age (years)", "Gender": "Gender", "MaritalStatus": "Marital status",
    "DistanceFromHome": "Distance from home to office", "Education": "Education level",
    "EducationField": "Field of education", "Department": "Department", "JobRole": "Job role",
    "JobLevel": "Job level (1 = junior, 5 = senior)", "BusinessTravel": "Business travel",
    "OverTime": "Works overtime?", "YearsAtCompany": "Years at this company",
    "YearsInCurrentRole": "Years in current role",
    "YearsSinceLastPromotion": "Years since last promotion",
    "YearsWithCurrManager": "Years with current manager",
    "TotalWorkingYears": "Total working experience (years)",
    "NumCompaniesWorked": "Number of companies worked before",
    "MonthlyIncome": "Monthly salary", "DailyRate": "Daily rate", "HourlyRate": "Hourly rate",
    "MonthlyRate": "Monthly rate", "PercentSalaryHike": "Last salary hike (%)",
    "StockOptionLevel": "Stock option level (0 = none, 3 = highest)",
    "JobSatisfaction": "Job satisfaction", "EnvironmentSatisfaction": "Satisfaction with work environment",
    "RelationshipSatisfaction": "Satisfaction with colleagues", "WorkLifeBalance": "Work-life balance",
    "JobInvolvement": "Job involvement", "PerformanceRating": "Performance rating",
    "TrainingTimesLastYear": "Trainings attended last year",
}
HELP = {
    "BusinessTravel": "Non-Travel = never, Travel_Rarely = sometimes, Travel_Frequently = often",
    "DistanceFromHome": "Longer commutes can make employees unhappy.",
    "MonthlyIncome": "Use the same currency/scale as your dataset.",
    "JobInvolvement": "How involved the employee is in their work.",
}
# column -> (word labels, number of the first label)
LEVELS = {
    "Education": (["Below College", "College", "Bachelor", "Master", "Doctor"], 1),
    "JobSatisfaction": (["Low", "Medium", "High", "Very High"], 1),
    "EnvironmentSatisfaction": (["Low", "Medium", "High", "Very High"], 1),
    "RelationshipSatisfaction": (["Low", "Medium", "High", "Very High"], 1),
    "JobInvolvement": (["Low", "Medium", "High", "Very High"], 1),
    "WorkLifeBalance": (["Bad", "Good", "Better", "Best"], 1),
    "PerformanceRating": (["Low", "Good", "Excellent", "Outstanding"], 1),
}
GROUPS = [
    ("1. Personal details", ["Age", "Gender", "MaritalStatus", "DistanceFromHome", "Education", "EducationField"]),
    ("2. Job details", ["Department", "JobRole", "JobLevel", "BusinessTravel", "OverTime",
                        "TotalWorkingYears", "NumCompaniesWorked", "YearsAtCompany",
                        "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager"]),
    ("3. Salary and benefits", ["MonthlyIncome", "DailyRate", "HourlyRate", "MonthlyRate",
                                "PercentSalaryHike", "StockOptionLevel"]),
    ("4. Satisfaction and performance", ["JobSatisfaction", "EnvironmentSatisfaction",
                                         "RelationshipSatisfaction", "WorkLifeBalance",
                                         "JobInvolvement", "PerformanceRating", "TrainingTimesLastYear"]),
]
# any column from a different dataset still gets a field
known = {c for _, cols in GROUPS for c in cols}
extra = [c for c in FEATURES if c not in known]
if extra:
    GROUPS.append(("5. Other details", extra))


def field(col, box):
    label, hint = LABEL.get(col, col), HELP.get(col)
    if col in LEVELS:
        words, first = LEVELS[col]
        i = min(max(int(round(ND[col])) - first, 0), len(words) - 1)
        choice = box.select_slider(label, options=words, value=words[i], help=hint, key=col)
        return words.index(choice) + first
    if col in meta["cat_options"]:
        opts = meta["cat_options"][col]
        d = opts.index(CD[col])
        if len(opts) == 2:
            return box.radio(label, opts, index=d, horizontal=True, help=hint, key=col)
        return box.selectbox(label, opts, index=d, help=hint, key=col)
    lo, hi = meta["num_ranges"][col]
    d = int(round(ND[col]))
    if hi - lo <= 50 and hi > lo:
        return box.slider(label, int(lo), int(hi), min(max(d, int(lo)), int(hi)), help=hint, key=col)
    return box.number_input(label, 0, None, d, step=500 if hi > 5000 else 1, help=hint, key=col)


def show(col, val):
    if col in LEVELS:
        words, first = LEVELS[col]
        return words[min(max(int(val) - first, 0), len(words) - 1)]
    return val


def risk_level(p):
    return "High" if p >= 0.5 else "Medium" if p >= 0.25 else "Low"


# ---------- header ----------
st.title("👥 Employee Attrition Predictor")
st.write("This app estimates **how likely an employee is to leave the company**, "
         "based on patterns learned from past employee data.")

with st.expander("ℹ️ How does it work? (click to read)"):
    st.markdown(
        "1. You enter details about an employee.\n"
        "2. The model compares them with thousands of past employees.\n"
        "3. It gives a **percentage chance of leaving** and a risk level:\n"
        "   - 🟢 **Low** – below 25%\n"
        "   - 🟡 **Medium** – 25% to 50%\n"
        "   - 🔴 **High** – above 50%\n\n"
        "It is a prediction, not a certainty. Use it to start a conversation, not to make decisions alone."
    )

tab1, tab2 = st.tabs(["🧍 Check one employee", "📄 Check many (upload file)"])

# ---------- tab 1: one employee, every detail ----------
with tab1:
    st.write("Fill in the details below, then press **Predict** at the bottom.")
    row = {**ND, **CD}
    with st.form("employee_form"):
        name = st.text_input("Employee name", placeholder="e.g. Priya Kumar")
        for title, cols in GROUPS:
            st.subheader(title)
            c1, c2 = st.columns(2)
            for i, col in enumerate(c for c in cols if c in FEATURES):
                row[col] = field(col, c1 if i % 2 == 0 else c2)
        go = st.form_submit_button("🔮 Predict", type="primary", use_container_width=True)

    if go:
        base = model.predict_proba(pd.DataFrame([row]))[0, 1]
        level = risk_level(base)

        st.divider()
        st.subheader(f"Result for {name.strip()}" if name.strip() else "Result")
        st.metric("Chance of leaving", f"{base:.0%}")
        st.progress(float(base))

        if level == "High":
            st.error("🔴 **High risk** – this employee may leave soon.")
            st.write("**What HR can do:** talk to the employee, review salary, overtime and workload.")
        elif level == "Medium":
            st.warning("🟡 **Medium risk** – worth keeping an eye on.")
            st.write("**What HR can do:** check in regularly and ask about job satisfaction.")
        else:
            st.success("🟢 **Low risk** – this employee is likely to stay.")
            st.write("**What HR can do:** no action needed. Keep the good work environment.")

        # "Why?" - swap each answer for a typical value and see how the chance changes
        alts = []
        for k in FEATURES:
            alt = dict(row)
            alt[k] = ND[k] if k in ND else CD[k]
            alts.append(alt)
        diffs = base - model.predict_proba(pd.DataFrame(alts))[:, 1]
        effects = sorted(zip(FEATURES, diffs), key=lambda x: x[1], reverse=True)
        up = [(k, d) for k, d in effects if d > 0.005][:4]
        down = [(k, d) for k, d in effects[::-1] if d < -0.005][:4]

        st.subheader("Why this result?")
        st.caption("Compared with a typical employee:")
        a, b = st.columns(2)
        with a:
            st.markdown("**⬆️ Increasing the risk**")
            for k, d in up:
                st.write(f"• {LABEL.get(k, k).split(' (')[0]}: {show(k, row[k])} (+{d*100:.0f}%)")
            if not up:
                st.write("Nothing stands out.")
        with b:
            st.markdown("**⬇️ Reducing the risk**")
            for k, d in down:
                st.write(f"• {LABEL.get(k, k).split(' (')[0]}: {show(k, row[k])} ({d*100:.0f}%)")
            if not down:
                st.write("Nothing stands out.")

# ---------- tab 2: CSV (ID, name and actual attrition are shown only here) ----------
ID_KEYS = {"employeenumber", "employeeid", "empid", "id"}
NAME_KEYS = {"name", "employeename", "fullname"}


def find(df, keys):
    for c in df.columns:
        if c.lower().replace("_", "").replace(" ", "") in keys:
            return c
    return None


with tab2:
    st.write("Upload a CSV file with many employees. The app adds a risk score for each one "
             "and puts the highest-risk employees first.")
    st.info("The file needs the same columns as the training data. "
            "If it has Employee ID, Name or Attrition columns, they are shown in the results.")
    up = st.file_uploader("Choose a CSV file", type="csv")
    if up:
        df = pd.read_csv(up)
        missing = [c for c in FEATURES if c not in df.columns]
        if missing:
            st.error("These columns are missing from your file: " + ", ".join(missing))
            st.stop()
        try:
            probs = model.predict_proba(df[FEATURES])[:, 1]
        except Exception as e:
            st.error(f"Could not read this file. Details: {e}")
            st.stop()

        id_col, name_col = find(df, ID_KEYS), find(df, NAME_KEYS)
        out = pd.DataFrame(index=df.index)
        if id_col:
            out["Employee ID"] = df[id_col]
        if name_col:
            out["Name"] = df[name_col]
        out["Chance of leaving (%)"] = (probs * 100).round(1)
        out["Risk level"] = [risk_level(p) for p in probs]
        if "Attrition" in df.columns:
            out["Actually left?"] = df["Attrition"].replace({1: "Yes", 0: "No"})
        out = out.sort_values("Chance of leaving (%)", ascending=False)

        counts = out["Risk level"].value_counts()
        m1, m2, m3 = st.columns(3)
        m1.metric("🔴 High risk", int(counts.get("High", 0)))
        m2.metric("🟡 Medium risk", int(counts.get("Medium", 0)))
        m3.metric("🟢 Low risk", int(counts.get("Low", 0)))

        st.dataframe(out, use_container_width=True, hide_index=True)
        st.download_button("⬇️ Download results", out.to_csv(index=False), "predictions.csv")
        with st.expander("See all columns of the uploaded file"):
            st.dataframe(df.assign(**{"Chance of leaving (%)": (probs * 100).round(1)}),
                         use_container_width=True)