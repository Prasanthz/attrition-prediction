"""Creates a SYNTHETIC dataset with the same columns as the IBM HR Attrition data.
Use it only to test that the project runs. For real results, download the real
CSV from Kaggle and place it in data/ (see README)."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 1470

age = rng.integers(18, 60, n)
income = rng.integers(1000, 20000, n)
overtime = rng.choice(["Yes", "No"], n, p=[0.28, 0.72])
years = np.clip(rng.normal(7, 6, n), 0, 40).astype(int)
sat = rng.integers(1, 5, n)

logit = (-2.2 + 1.3 * (overtime == "Yes") - 0.00012 * (income - 6500)
         - 0.03 * (age - 36) - 0.35 * (sat - 2.5) - 0.04 * (years - 7))
p = 1 / (1 + np.exp(-logit))
attr = np.where(rng.random(n) < p, "Yes", "No")

df = pd.DataFrame({
    "Age": age,
    "Attrition": attr,
    "BusinessTravel": rng.choice(["Travel_Rarely", "Travel_Frequently", "Non-Travel"], n, p=[0.7, 0.19, 0.11]),
    "DailyRate": rng.integers(100, 1500, n),
    "Department": rng.choice(["Sales", "Research & Development", "Human Resources"], n, p=[0.3, 0.65, 0.05]),
    "DistanceFromHome": rng.integers(1, 30, n),
    "Education": rng.integers(1, 6, n),
    "EducationField": rng.choice(["Life Sciences", "Medical", "Marketing", "Technical Degree", "Other", "Human Resources"], n),
    "EmployeeCount": 1,
    "EmployeeNumber": np.arange(1, n + 1),
    "EnvironmentSatisfaction": rng.integers(1, 5, n),
    "Gender": rng.choice(["Male", "Female"], n),
    "HourlyRate": rng.integers(30, 100, n),
    "JobInvolvement": rng.integers(1, 5, n),
    "JobLevel": rng.integers(1, 6, n),
    "JobRole": rng.choice(["Sales Executive", "Research Scientist", "Laboratory Technician", "Manager", "Human Resources"], n),
    "JobSatisfaction": sat,
    "MaritalStatus": rng.choice(["Single", "Married", "Divorced"], n, p=[0.32, 0.46, 0.22]),
    "MonthlyIncome": income,
    "MonthlyRate": rng.integers(2000, 27000, n),
    "NumCompaniesWorked": rng.integers(0, 10, n),
    "Over18": "Y",
    "OverTime": overtime,
    "PercentSalaryHike": rng.integers(11, 26, n),
    "PerformanceRating": rng.choice([3, 4], n, p=[0.85, 0.15]),
    "RelationshipSatisfaction": rng.integers(1, 5, n),
    "StandardHours": 80,
    "StockOptionLevel": rng.integers(0, 4, n),
    "TotalWorkingYears": np.clip(years + rng.integers(0, 10, n), 0, 40),
    "TrainingTimesLastYear": rng.integers(0, 7, n),
    "WorkLifeBalance": rng.integers(1, 5, n),
    "YearsAtCompany": years,
    "YearsInCurrentRole": np.clip(years - rng.integers(0, 4, n), 0, 20),
    "YearsSinceLastPromotion": np.clip(years - rng.integers(0, 6, n), 0, 15),
    "YearsWithCurrManager": np.clip(years - rng.integers(0, 5, n), 0, 17),
})
df.to_csv("data/HR-Employee-Attrition.csv", index=False)
print("Saved data/HR-Employee-Attrition.csv", df.shape, "| attrition rate:", (df.Attrition == "Yes").mean().round(3))
