# Phase 3: Exploratory Data Analysis Report

## 1. Dataset Overview
- Rows: 400
- Columns: 22
- Target column: Attrition

## 2. Missing Value Analysis
Missing values were checked after loading the dataset. The most important findings are:

```text
Age                         0
Gender                      0
Department                  0
BusinessTravel              0
Education                   0
EducationField              0
JobRole                     0
JobSatisfaction             0
WorkLifeBalance             0
MonthlyIncome               0
OverTime                    0
YearsAtCompany              0
TotalWorkingYears           0
YearsInCurrentRole          0
DistanceFromHome            0
EnvironmentSatisfaction     0
JobInvolvement              0
PerformanceRating           0
RelationshipSatisfaction    0
StockOptionLevel            0
TrainingTimesLastYear       0
Attrition                   0
```

## 3. Duplicate Check
- Duplicate rows found: 0

## 4. Data Types
```text
Age                          int64
Gender                      object
Department                  object
BusinessTravel              object
Education                    int64
EducationField              object
JobRole                     object
JobSatisfaction              int64
WorkLifeBalance              int64
MonthlyIncome                int32
OverTime                    object
YearsAtCompany               int32
TotalWorkingYears            int32
YearsInCurrentRole           int32
DistanceFromHome             int64
EnvironmentSatisfaction      int64
JobInvolvement               int64
PerformanceRating            int64
RelationshipSatisfaction     int64
StockOptionLevel             int64
TrainingTimesLastYear        int64
Attrition                   object
```

## 5. Statistical Summary
The summary statistics show the spread of numerical values such as age, salary, tenure, and satisfaction scores.

## 6. Graphs and Their Meaning
- Histogram plots show how features like age and salary are distributed.
- Boxplots compare salary and years at company between employees who stayed and those who left.
- Count plots show how department, overtime, and travel behavior relate to attrition.
- The correlation heatmap shows which variables move together.
- The class balance chart shows whether the target is balanced or imbalanced.

## 7. Interpretation
- Attrition is more likely when overtime is frequent and job satisfaction is low.
- Employees with lower salary or shorter tenure may be at higher risk.
- The dataset shows a mild class imbalance, so evaluation metrics should be interpreted carefully.
