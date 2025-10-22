import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
import statsmodels.api as sm
import os

# 1. Load data
df = pd.read_csv("salesforcourse-4fe2kehu.csv")

# 2. Fix drop commands by re-assigning the DataFrame
# Note: Check if 34866 is a valid index. If it errors, you might need to find it differently.
# This assumes 'Column1' and index 34866 exist.
try:
    df = df.drop(34866, axis=0)
except KeyError:
    print("Warning: Index 34866 not found. Skipping row drop.")

try:
    df = df.drop('Column1', axis=1)
except KeyError:
    print("Warning: 'Column1' not found. Skipping column drop.")


# 3. Fix IntCastingNaNError by using 'Int64' (supports NaN)
# We also remove the 'Year' conversion as it's created later
df['Customer Age'] = df['Customer Age'].astype('Int64')
df['Quantity'] = df['Quantity'].astype('Int64')

# 4. Date and feature engineering (Your code was good here)
df['Date'] = pd.to_datetime(df['Date'])

df['Year'] = df['Date'].dt.year
df['Year_Month'] = df['Date'].dt.strftime('%Y-%m')

df['profit'] = df['Revenue'] - df['Cost']
df['profit_margin'] = df['profit'] / df['Revenue']

# 5. Groupby and plotting
Month_Revenue = df.groupby(['Year_Month'])['Revenue'].sum().reset_index()
sns.relplot(data=Month_Revenue, x="Year_Month", y="Revenue", kind="line", height=10, aspect=2.1)
plt.xticks(rotation=45) # Added rotation for better readability of dates
plt.show()

# 6. Fix syntax for monthly_cost (removed comma)
monthly_cost = df.groupby(['Year_Month'])['Cost'].sum().reset_index()

# 7. Print info and head to check results
print("DataFrame Info after cleaning:")
df.info()

print("\nMonthly Cost DataFrame head:")
print(monthly_cost.head())

print("\nDataFrame Description:")
print(df.describe())