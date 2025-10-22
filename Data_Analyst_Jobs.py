import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import streamlit as st

# Step 2: Data Collection
# Load the dataset
# data = pd.read_csv("data_analyst_jobs.csv") # Original path
# Using the path from the second example for consistency:
data = pd.read_csv('DataAnalyst.csv')

# Inspect the dataset
print(data.head())
print(data.info())

# Step 3: Exploratory Data Analysis (EDA)
# Check for duplicates
print(f"Duplicate rows: {data.duplicated().sum()}")

# General statistics
print(data.describe(include='all'))

# Value counts for categorical columns
for col in ['Job Title', 'Type of ownership', 'Industry', 'Sector']:
    print(data[col].value_counts().head())

# --- Visualization ---

# Salary distribution
plt.figure(figsize=(10, 6))
# sns.histplot(data['Salary Estimate'], kde=True, bins=20) # This will fail after cleaning
# plt.title("Salary Estimate Distribution")
# plt.xlabel("Salary")
# plt.show()

# Ratings by Industry
plt.figure(figsize=(12, 6))
sns.boxplot(x='Industry', y='Rating', data=data)
plt.xticks(rotation=90)
plt.title("Company Ratings by Industry")
plt.show()

# Step 4: Data Cleaning
# Check missing values
print(data.isnull().sum())

# Fill missing numerical values
data['Rating'].fillna(data['Rating'].median(), inplace=True)

# Drop columns with > 30% missing data
threshold = len(data) * 0.3
# Note: The original document has a typo. Assuming it meant to drop columns *below* a threshold of non-nulls.
# Or, more likely, drop columns where *missing* values are *above* 70% (or non-missing are *below* 30%).
# The code in the example is `data = data.dropna(thresh=threshold, axis=1)`,
# which drops columns with *fewer than* `threshold` *non-null* values.
# Let's stick to the code as written:
data = data.dropna(thresh=threshold, axis=1)


# Forward-fill categorical values
categorical_cols = ['Company Name', 'Industry', 'Sector', 'Type of ownership']
data[categorical_cols] = data[categorical_cols].fillna(method='ffill')

# --- Standardizing Data ---

# Extract minimum salary
# Note: This regex is from the example, the sample code in Part 2 uses a different one.
data['Min Salary'] = data['Salary Estimate'].str.extract(r'(\d+)').astype(float)

# Extract maximum salary
# Note: This regex is different from the one in Part 2.
data['Max Salary'] = data['Salary Estimate'].str.extract(r'-\s*(\d+)').astype(float)

# Compute average salary
data['Avg Salary'] = (data['Min Salary'] + data['Max Salary']) / 2

# Drop old salary column
data.drop('Salary Estimate', axis=1, inplace=True)

# --- Plot Salary Distribution (Post-Cleaning) ---
plt.figure(figsize=(10, 6))
sns.histplot(data['Avg Salary'], kde=True, bins=20)
plt.title("Average Salary Distribution (Post-Cleaning)")
plt.xlabel("Average Salary")
plt.show()


# Step 5: Feature Engineering
# Extract keywords from Job Description
data['Python'] = data['Job Description'].str.contains('Python', case=False, na=False).astype(int)
data['Excel'] = data['Job Description'].str.contains('Excel', case=False, na=False).astype(int)

# Create a tech skills score
data['Tech_Skills'] = data['Python'] + data['Excel']

# Extract city and state from location
data['City'] = data['Location'].str.split(',', expand=True)[0]
data['State'] = data['Location'].str.split(',', expand=True)[1]

# Step 6: Statistics
# Correlation matrix
# Need to select numeric columns for correlation
numeric_cols = data.select_dtypes(include=['float64', 'int64', 'int32'])
plt.figure(figsize=(10, 8))
sns.heatmap(numeric_cols.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()

# Step 7: Model Development
# Define features and target
# Note: The example uses features 'Size' and 'Founded'
# but these may have been dropped or are not numeric.
# We will adapt based on the features we just engineered.
# Also, 'Size' is categorical, it would need encoding first.
# For this example, we'll just use the ones that are clearly numeric.
features = ['Rating', 'Tech_Skills'] # Simplified features
X = data[features]
y = data['Avg Salary']

# Handle potential NaN values in y (target) before splitting