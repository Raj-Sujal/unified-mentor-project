# 1. Import Required Libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# 2. Load The DataSet
# Note: The file path must be adjusted to your local machine.
df = pd.read_csv("COVID clinical trials.csv", index_col=0)

# 3. Initial Data Exploration
print("--- First 5 Rows ---")
print(df.head(n=5))
print("\n--- Data Shape ---")
print(df.shape)
print("\n--- Column Names ---")
print(df.columns)
print("\n--- Categorical Features ---")
print(df.select_dtypes(include='object').columns)
print("\n--- Numerical Features ---")
print(df.select_dtypes(exclude='object').columns)

# 4. Handling Missing Data
# Calculate the percentage of missing data
missing_data = df.isnull().mean() * 100
print("\n--- Percentage of Missing Data ---")
print(missing_data)

# Define the visualization function
def visualize_data(data, caption, ylabel):
    sns.set(rc={'figure.figsize': (15, 8.27)})
    plt.xticks(rotation=90)
    fig = sns.barplot(x=data.keys()[:min(40, len(data))].tolist(), y=data.values[: min(40, len(data))].tolist()) \
        .set_title(caption)
    plt.ylabel(ylabel)
    plt.show()

# Visualize the missing data
visualize_data(missing_data, caption='Percentage of missing data in each feature', ylabel='Percentage of Mising Data')

# Drop columns with >96% missing data
print("\nDropping 'Results First Posted' and 'Study Documents'...")
df.drop(['Results First Posted', 'Study Documents'], inplace=True, axis=1)
print(f"Shape after dropping high-null columns: {df.shape}")

# Check for and drop duplicates
print(f"Shape before dropping duplicates data {df.shape}")
df.drop_duplicates(inplace=True)
print(f"Shape after dropping duplicates data {df.shape}")

# Impute all other missing categorical features
print("\nImputing missing categorical data...")
categorical_features = df.select_dtypes(include='object').columns
features = categorical_features[df[categorical_features].isnull().mean() > 0]
for feature in features:
    df[feature] = df[feature].fillna(f"Missing {feature}")

# Handle missing numerical data (Enrollment)
print("Imputing missing numerical data ('Enrollment')...")
# Check skewness
print(f"Enrollment Skewness: {df.Enrollment.skew()}")

# Get median value
median_Value = df.Enrollment.median()
print(f"Enrollment Median: {median_Value}")

# Impute missing Enrollment with the median
df.Enrollment = df.Enrollment.fillna(median_Value)

# Check if all missing data is handled
print("\n--- Missing Data After Cleaning ---")
print(df.isnull().sum())

# 5. Feature Engineering
print("\nEngineering 'Country' feature from 'Locations'...")
# Create a 'Country' column from 'Locations'
countries = [str(df.Locations.iloc[i]).split(',')[-1] for i in range(df.shape[0])]
df['Country'] = countries
print("--- Top 35 Countries (Raw) ---")
print(df.Country.value_counts()[:35])

# 6. Data Visualizations
print("\n--- Generating Visualizations ---")

# Visualize Top 10 Countries
top_10_Countires = df.Country.value_counts()[:10]
visualize_data(top_10_Countires, caption='Top 10 Countries', ylabel='Contributions')

# Visualize Status of Applications
status = df.Status.value_counts()
visualize_data(status, caption='Status of The Application', ylabel='Density')

# Visualize Gender Distribution
gender = df.Gender.value_counts()
visualize_data(gender, caption='Gender Distribution', ylabel='Density')

# Visualize Start Month Distribution
start_month = pd.Series((str(df['Start Date'].iloc[i]).split(' ')[0] for i in range(df.shape[0])))
start_month_Distribution = start_month.value_counts()
visualize_data(start_month_Distribution, caption='Start Month Distribution', ylabel='Density')

# True Time Series Analysis
# Convert date columns to datetime objects
df['Start Date'] = pd.to_datetime(df['Start Date'], errors='coerce')

# Plot the number of trials started over time
print("\nPlotting trials started over time...")
df['Start Date'].dt.to_period('M').value_counts().sort_index().plot(kind='line', 
                                                                    title='Trials Started Over Time',
                                                                    figsize=(12, 6))
plt.ylabel("Number of Trials Started")
plt.xlabel("Month")
plt.show()

# 7. Final Steps
# Final check
print("\n--- Final Data Head ---")
print(df.head())

# Save the cleaned data
df.to_csv('cleaned_covid_clinical_trials.csv', index=False)
print("\nCleaned data saved to 'cleaned_covid_clinical_trials.csv'")
print("--- Project Complete ---")