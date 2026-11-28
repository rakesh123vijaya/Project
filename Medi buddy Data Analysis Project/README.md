# MediBuddy Health Insurance Cost Prediction

## Project Overview

This project analyzes health insurance data to identify the factors influencing insurance claim amounts and develop a Machine Learning model to predict medical insurance costs.

The project is based on the MediBuddy health insurance capstone assignment. It combines policyholder information and health-related data to perform exploratory data analysis, answer business questions, and build a predictive model.

## Objectives

- Analyze health insurance data to understand claim patterns.
- Identify the relationship between age, gender, BMI, smoking habits, dependents, and insurance charges.
- Explore the impact of geographical location on insurance costs.
- Determine whether BMI can help assess health-related insurance risk.
- Build and evaluate Machine Learning regression models.
- Predict insurance charges for new policyholders.

## Dataset Description

The project uses two datasets that were cleaned and merged using the `Policy no.` column.

The datasets contain information such as:

| Feature | Description |
|---|---|
| Policy no. | Unique policy identification number |
| Age | Age of the policyholder |
| Gender | Gender of the policyholder |
| BMI | Body Mass Index |
| Children | Number of dependents |
| Smoker | Smoking status |
| Region | Geographical location |
| Charges in INR | Medical insurance charges |

The merged dataset was saved as `health_insurance_data.xlsx`.

## Project Workflow

1. **Data Collection** – Imported the two health insurance datasets.
2. **Data Cleaning** – Checked and handled missing values, duplicate records, and data types.
3. **Data Integration** – Merged datasets using the policy number.
4. **Exploratory Data Analysis (EDA)** – Analyzed distributions, patterns, and relationships between variables.
5. **Business Analysis** – Answered the eight business questions provided in the assignment.
6. **Feature Engineering** – Prepared numerical and categorical features for Machine Learning.
7. **Model Building** – Trained multiple regression models.
8. **Model Evaluation** – Compared model performance using regression metrics.
9. **Hyperparameter Tuning** – Used GridSearchCV to improve the Random Forest model.
10. **Prediction** – Predicted insurance charges for new policyholders.

## Business Questions

The analysis addresses the following questions:

1. Does gender influence insurance charges?
2. What is the average insurance amount spent per policy?
3. Is geographical location relevant to insurance policy decisions?
4. Does the number of dependents affect insurance charges?
5. Can BMI help predict insurance claims?
6. Does smoking status significantly influence insurance costs?
7. Does age affect the amount claimed?
8. Can health status, such as BMI, support health-based discount strategies?

## Machine Learning

This project uses supervised Machine Learning with a regression approach.

### Models Implemented

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor

### Data Preprocessing

- Numerical missing values handled using median imputation.
- Categorical missing values handled using most-frequent imputation.
- Numerical features standardized using StandardScaler.
- Categorical features encoded using OneHotEncoder.
- Dataset split into training and testing sets using an 80:20 ratio.

### Model Evaluation Metrics

The models are evaluated using:

- **MAE** – Mean Absolute Error
- **MSE** – Mean Squared Error
- **RMSE** – Root Mean Squared Error
- **R² Score** – Coefficient of determination

Random Forest hyperparameters are tuned using GridSearchCV to identify a model with improved prediction performance.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Excel

## Project Structure

```text
MediBuddy-Health-Insurance/
│
├── health_insurance_data.xlsx
├── MediBuddy_Health_Insurance.ipynb
├── medibuddy_insurance_model.pkl
├── README.md
└── requirements.txt
```

*Update the filenames above to match the files in your repository.*

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/your-username/your-repository-name.git
```

### 2. Navigate to the project folder

```bash
cd your-repository-name
```

### 3. Install required libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn openpyxl joblib
```

### 4. Run the project

Open the Jupyter Notebook or Python script and execute the cells in order.

Make sure the dataset is available in the project folder.

## Results

The project compares multiple regression models to identify the most suitable model for predicting health insurance charges.

The final model is selected based on its performance on the test dataset using MAE, RMSE, and R² score.

## Business Insights

The analysis helps understand how policyholder characteristics and health-related factors are associated with insurance charges.

These insights can support:

- Insurance risk assessment
- Customer segmentation
- Policy pricing analysis
- Health-based discount strategies
- Data-driven insurance decision-making

## Conclusion

This project demonstrates the application of Data Analytics and Machine Learning in the health insurance domain. It combines data cleaning, exploratory analysis, business interpretation, regression modeling, and hyperparameter tuning to predict insurance charges and support data-driven business decisions.

## Author

**Gopireddy Rakesh**

Data Analytics | Python | SQL | Excel | Power BI | Tableau | Machine Learning
