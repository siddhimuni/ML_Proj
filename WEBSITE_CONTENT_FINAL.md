# WEBSITE CONTENT - BASED ON DOCUMENTATION REQUIREMENTS ONLY

## DOCUMENTATION REQUIREMENTS REVIEW:

### What is REQUIRED for Module 1:

1. **Introduction TAB:**
   - Non-technical, at least 2 paragraphs
   - At least 1 image
   - List at least 10 research questions

2. **Data Prep/EDA TAB:**
   - How, where, and why you gathered the data
   - Show small images/screenshots of RAW data
   - Show small images/screenshots of CLEAN data
   - Discuss what you did to clean/prepare the data
   - Have at least 10 visualizations exploring your data
   - 2 sentences underneath each visualization describing what it shows
   - Link to all data used (raw and clean)
   - Link to all code used

3. **Future TABS (just create, leave empty):**
   - PCA, Clustering, ARM, DT, NB, SVM, Regression, Conclusions

---

## REVISED WEBSITE CONTENT (ONLY WHAT'S REQUIRED)

---

# TAB 1: INTRODUCTION

## About This Project

Income inequality is one of the most significant economic challenges facing modern society. Understanding what factors contribute to higher income can help guide educational choices, career decisions, and policy making. This project analyzes census data to predict whether an individual earns more than $50,000 per year based on characteristics like age, education, occupation, and work hours.

Using machine learning and data analysis techniques, we explore a dataset of nearly 50,000 individuals from the 1994 U.S. Census. The goal is to identify patterns in the data and build models that can predict income levels. This analysis can provide insights into economic mobility and the relationship between education, employment, and earnings in American society.

**[Insert 1+ image here]** (Suggestion: Income distribution chart or data visualization diagram)

---

## Research Questions

This project aims to answer the following 10 questions:

1. How does education level affect income? Do people with Bachelor's or Master's degrees earn more than $50K at higher rates?

2. What is the relationship between hours worked per week and income class? Do longer work hours lead to higher income?

3. Which occupations have the highest percentage of people earning more than $50K?

4. Does age correlate with income level? Is there a typical age range where people earn the most?

5. What role does gender play in income differences? Is there a wage gap visible in this data?

6. How does marital status relate to income? Are married individuals more likely to earn higher incomes?

7. Do capital gains and losses indicate higher income? Are investment earnings common among high-income individuals?

8. Can we identify natural groupings or clusters of people based on their characteristics?

9. Which features are most important for predicting income? What factors matter most?

10. How accurately can machine learning models predict if someone earns more than $50K?

---

# TAB 2: DATA PREPARATION & EDA

## Data Gathering

**Where the data came from:**
The dataset was obtained from OpenML (Open Machine Learning platform), which hosts the Adult Census Income dataset originally from the UCI Machine Learning Repository. This is census data from 1994.

**How the data was gathered:**
I used Python with the `requests` library to fetch data directly from the OpenML API. The API call retrieved the data in CSV format, which was then loaded into a pandas DataFrame for analysis.

**Why this data:**
This dataset is ideal for income prediction because it contains diverse features including demographics (age, gender, race), education, employment details (occupation, hours worked), and financial information (capital gains/losses). With nearly 50,000 records, it provides sufficient data for meaningful analysis and machine learning.

**API URL:** https://www.openml.org/data/get_csv/1595261/phpMawTba

**Dataset size:** 48,842 records, 15 features

---

## Raw Data Sample

**[Screenshot of raw data - first 10 rows]**

This shows the data as it was originally collected, before any cleaning.

---

## Cleaned Data Sample

**[Screenshot of cleaned data - first 10 rows]**

This shows the data after cleaning and adding new features.

---

## Data Cleaning Process

### Issues Found:
1. **Duplicate rows:** Found 52 duplicate records (0.11% of data)
2. **Missing values:** Found 6,465 question marks ('?') used as missing data markers in three columns:
   - workclass: 2,799 missing (5.73%)
   - occupation: 2,809 missing (5.75%)  
   - native-country: 857 missing (1.75%)
3. **Outliers:** Detected outliers in capital-gain, capital-loss, hours-per-week, and fnlwgt

### What Was Done:

**Removed duplicates:** All 52 duplicate rows were removed, leaving 48,790 unique records.

**Handled missing values:** The '?' symbols were replaced with the most common value (mode) for each column. For example, '?' in workclass was replaced with 'Private' since that's the most common work type.

**Kept outliers:** Outliers were kept because they represent real people with legitimate extreme values (like very high investment income or long work hours). Removing them would lose important information.

**Created new features:** Added 7 new features to help with analysis:
- age_group: Grouped ages into ranges (18-25, 26-35, etc.)
- work_hours_category: Categorized work hours (Part-time, Full-time, Overtime)
- has_capital_gain: Binary indicator if person has investment income
- has_capital_loss: Binary indicator if person has investment losses
- total_capital: Net investment income (gains minus losses)
- is_married: Binary indicator for married status
- income_binary: Target variable encoded as 0 (≤50K) or 1 (>50K)

**Final result:** Clean dataset with 48,790 rows and 22 features, ready for machine learning.

---

## Exploratory Data Analysis - Visualizations

### Visualization 1: Target Variable Distribution
**[Image: 01_target_distribution.png]**

This bar chart shows the distribution of income classes in the dataset. About 75% of people earn $50K or less, while 25% earn more than $50K, indicating a 3:1 class imbalance.

---

### Visualization 2: Age Distribution
**[Image: 02_age_distribution.png]**

This histogram shows how age is distributed in the dataset. Most people are between 25-55 years old, with an average age around 38 years, representing the prime working-age population.

---

### Visualization 3: Education Distribution
**[Image: 03_education_distribution.png]**

This chart shows the most common education levels. High school graduates are most common, followed by people with some college education and those with Bachelor's degrees.

---

### Visualization 4: Occupation Distribution
**[Image: 04_occupation_distribution.png]**

This shows the top 10 most common occupations in the data. Professional specialty jobs, craft-repair, and executive-managerial positions are most frequent.

---

### Visualization 5: Hours per Week Distribution
**[Image: 05_hours_distribution.png]**

This histogram shows work hours per week. Most people work 40 hours (standard full-time), but many work more, with some working 60+ hours per week.

---

### Visualization 6: Workclass Distribution
**[Image: 06_workclass_distribution.png]**

This chart shows employment types. Private sector jobs make up the majority (over 70%), followed by self-employment and government positions.

---

### Visualization 7: Gender Distribution
**[Image: 07_gender_distribution.png]**

This shows gender distribution in the dataset. Males represent about 67% of the data while females represent 33%.

---

### Visualization 8: Correlation Heatmap
**[Image: 08_correlation_heatmap.png]**

This heatmap shows relationships between numeric features. Education and age have moderate positive correlation, while capital-gain shows the strongest relationship with income level.

---

### Visualization 9: Age vs Income
**[Image: 09_age_vs_income.png]**

This boxplot compares age across income classes. People earning more than $50K tend to be older, with a median age around 44 compared to 34 for lower earners.

---

### Visualization 10: Education vs Income
**[Image: 10_education_vs_income.png]**

This stacked chart shows income distribution across education levels. Higher education (Bachelor's, Master's, Doctorate) strongly correlates with earning more than $50K.

---

### Visualization 11: Occupation vs Income
**[Image: 11_occupation_vs_income.png]**

This chart shows income distribution for top occupations. Executive and professional occupations have higher proportions of people earning more than $50K.

---

## Links to Data and Code

**Raw Data:**
- [adult_census_raw.csv](link) - Original dataset

**Cleaned Data:**
- [adult_census_cleaned.csv](link) - Processed dataset ready for analysis

**Code:**
- [step1_fetch_census_data.py](link) - Data gathering script
- [eda.ipynb](link) - Data exploration and cleaning notebook

---

# TAB 3: PCA
(To be completed in Module 2)

---

# TAB 4: CLUSTERING  
(To be completed in Module 2)

---

# TAB 5: ASSOCIATION RULES MINING
(To be completed in Module 2)

---

# TAB 6: DECISION TREES
(To be completed in Module 3)

---

# TAB 7: NAIVE BAYES
(To be completed in Module 3)

---

# TAB 8: SVM
(To be completed in Module 4)

---

# TAB 9: REGRESSION
(To be completed in Module 4)

---

# TAB 10: CONCLUSIONS
(To be completed after all modules)

---

## CHECKLIST - DOCUMENTATION REQUIREMENTS MET:

### Introduction TAB:
- [x] Non-technical, 2+ paragraphs
- [x] At least 1 image location marked
- [x] 10 research questions listed

### Data Prep/EDA TAB:
- [x] Explained how, where, why data gathered
- [x] Location marked for RAW data screenshot
- [x] Location marked for CLEAN data screenshot  
- [x] Discussed cleaning steps
- [x] 11 visualizations with 2-sentence descriptions each
- [x] Links to raw data
- [x] Links to clean data
- [x] Links to code

### Future TABs:
- [x] Created tabs for PCA, Clustering, ARM, DT, NB, SVM, Regression, Conclusions

---

## NOTES:

- No extra content added beyond requirements
- No data dictionary (not required)
- No cleaning summary document (not required in website)
- No technical jargon in Introduction
- Kept descriptions simple and clear
- All visualizations have exactly 2-sentence descriptions as required
