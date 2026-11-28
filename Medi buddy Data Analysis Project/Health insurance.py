import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load both datasets
df1 = pd.read_excel("Medibuddy insurance data personal details.xlsx")
df2 = pd.read_excel("Medibuddy Insurance Data Price.xlsx")

# Display first dataset
print("Personal Details Dataset")
print(df1.head())
print(df1.shape)

# Display second dataset
print("Insurance Price Dataset")
print(df2.head())
print(df2.shape)

# Remove missing values
df1 = df1.dropna()
df2 = df2.dropna()

# Remove duplicate rows
df1 = df1.drop_duplicates()
df2 = df2.drop_duplicates()

# Check remaining duplicates
print("Duplicates in df1:", df1.duplicated().sum())
print("Duplicates in df2:", df2.duplicated().sum())

# Correlation of numerical columns
print("Personal Details Correlation:")
print(df1.corr(numeric_only=True))

print("Insurance Price Correlation:")
print(df2.corr(numeric_only=True))


print(df1.isnull().sum().sum())
print("Duplicate rows after:", df1.duplicated().sum())

print(df2.isnull().sum().sum())
print("Duplicate rows after:", df2.duplicated().sum())


print(df1.dtypes)
print(df2.dtypes)

rows_after = df1.shape[0]
print("rows removed", rows_after)

#concatenation
df = pd.merge(df1, df2, on='Policy no.', how='inner')
print(df)


print("Dataset 1 rows:", len(df1))
print("Dataset 2 rows:", len(df2))
print("Merged dataset rows:", len(df))

print(df['Policy no.'].duplicated().sum())

df.rename(columns={'sex': 'gender'}, inplace=True)
print(df.columns)

df.to_excel(
    "health_insurance_data.xlsx",
    index=False
)



df[df['gender'] == 'male']['charges in INR'].plot(
    kind='hist',
    bins=20,
    alpha=0.5,
    label='Male'
)

df[df['gender'] == 'female']['charges in INR'].plot(
    kind='hist',
    bins=20,
    alpha=0.5,
    label='Female'
)

plt.title('Distribution of Charges by Gender')
plt.xlabel('Charges (INR)')
plt.ylabel('Frequency')
plt.legend()
plt.show()


import plotly.express as px

fig = px.histogram(
    df,
    x='charges in INR',
    color='gender',
    nbins=20,
    barmode='overlay',
    opacity=0.5,
    title='Distribution of Charges by Gender',
    labels={
        'charges in INR': 'Charges (INR)',
        'count': 'Frequency',
        'gender': 'Gender'
    },
    color_discrete_map={
        'male': 'blue',
        'female': 'red'
    }
)

fig.update_layout(
    xaxis_title='Charges (INR)',
    yaxis_title='Frequency',
    hovermode='x unified'
)

fig.show()

# Change these names if your Excel columns are different

policy_col = 'Policy no.'
age_col = 'age'
gender_col = 'gender'
bmi_col = 'bmi'
children_col = 'children'
smoker_col = 'smoker'
region_col = 'region'
charges_col = 'charges in INR'


print(df[[age_col, bmi_col, children_col, charges_col]].describe())

average_charges = df[charges_col].mean()

print("Average Insurance Charges:", average_charges)

#age distribution
plt.figure(figsize=(8, 5))

sns.histplot(data=df, x=age_col, bins=20, kde=True)

plt.title("Distribution of Customer Age")
plt.xlabel("Age")
plt.ylabel("Number of Customers")

plt.show()

#BMI
plt.figure(figsize=(8, 5))

sns.histplot(data=df, x=bmi_col, bins=20, kde=True)

plt.title("Distribution of BMI")
plt.xlabel("BMI")
plt.ylabel("Number of Customers")

plt.show()

#Charges
plt.figure(figsize=(8, 5))

sns.histplot(data=df, x=charges_col, bins=30, kde=True)

plt.title("Distribution of Insurance Charges")
plt.xlabel("Charges in INR")
plt.ylabel("Number of Customers")

plt.show()

#Correlation
numeric_df = df.select_dtypes(include='number')

correlation = numeric_df.corr()

print(correlation)

plt.figure(figsize=(10, 6))

sns.heatmap(
    correlation,
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)

plt.title("Correlation Heatmap")

plt.show()

#Average charges by gender
gender_analysis = df.groupby(gender_col)[charges_col].mean()

print(gender_analysis)

gender_analysis.plot(
    kind='bar',
    figsize=(7, 5)
)

plt.title("Average Insurance Charges by Gender")
plt.xlabel("Gender")
plt.ylabel("Average Charges in INR")
plt.xticks(rotation=0)

plt.show()

#verage charges by policy number
average_policy_charges = df[charges_col].mean()

print("Average Charges per Policy:", average_policy_charges)

#Average charges by region
region_analysis = df.groupby(region_col)[charges_col].mean()

print(region_analysis)

region_analysis.plot(
    kind='bar',
    figsize=(8, 5)
)

plt.title("Average Insurance Charges by Region")
plt.xlabel("Region")
plt.ylabel("Average Charges in INR")
plt.xticks(rotation=0)

plt.show()

#Average charges by number of children
children_analysis = df.groupby(children_col)[charges_col].mean()

print(children_analysis)

children_analysis.plot(
    kind='bar',
    figsize=(8, 5)
)

plt.title("Average Insurance Charges by Number of Children")
plt.xlabel("Number of Children")
plt.ylabel("Average Charges in INR")
plt.xticks(rotation=0)

plt.show()

#BMI versus charges
plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x=bmi_col,
    y=charges_col
)

plt.title("BMI vs Insurance Charges")
plt.xlabel("BMI")
plt.ylabel("Charges in INR")

plt.show()

#Average charges by smoking status
smoker_analysis = df.groupby(smoker_col)[charges_col].mean()

print(smoker_analysis)

smoker_analysis.plot(
    kind='bar',
    figsize=(7, 5)
)

plt.title("Average Insurance Charges by Smoking Status")
plt.xlabel("Smoking Status")
plt.ylabel("Average Charges in INR")
plt.xticks(rotation=0)

plt.show()


#Age versus charges
df['Age Group'] = pd.cut(
    df['age'],
    bins=[0, 25, 40, 60, np.inf],
    labels=['Young', 'Adult', 'Middle-aged', 'Senior'],
    right=False
)

age_analysis = df.groupby(
    'Age Group',
    observed=False
)['charges in INR'].mean()

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x=age_col,
    y=charges_col
)

plt.title("Age vs Insurance Charges")
plt.xlabel("Age")
plt.ylabel("Charges in INR")

plt.show()

#discounts based on health status (BMI)
df['BMI Category'] = pd.cut(
    df['bmi'],
    bins=[0, 18.5, 25, 30, np.inf],
    labels=['Underweight', 'Normal', 'Overweight', 'Obese']
)

bmi_analysis = df.groupby(
    'BMI Category',
    observed=False
)['charges in INR'].mean()

print(bmi_analysis)

bmi_analysis.plot(
    kind='bar',
    figsize=(8, 5)
)

plt.title("Insurance Charges by BMI Category")
plt.xlabel("BMI Category")
plt.ylabel("Average Charges in INR")
plt.xticks(rotation=0)

plt.show()

#Findings and interpretations
print("Overall Average Charges:", df[charges_col].mean())

print("\nAverage Charges by Gender:")
print(gender_analysis)

print("\nAverage Charges by Region:")
print(region_analysis)

print("\nAverage Charges by Children:")
print(children_analysis)

print("\nAverage Charges by Smoker:")
print(smoker_analysis)

print("\nAverage Charges by Age Group:")
print(age_analysis)

print("\nAverage Charges by BMI Category:")
print(bmi_analysis)



