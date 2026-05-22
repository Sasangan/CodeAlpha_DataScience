import kagglehub
# Download latest version
path = kagglehub.dataset_download("gokulrajkmv/unemployment-in-india")
print("Path to dataset files:", path)
#Importing necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
# Load the dataset
import os
path = r"C:\Users\Sasangan\.cache\kagglehub\datasets\gokulrajkmv\unemployment-in-india\versions\5"
print(os.listdir(path))
file_path = path + r"\Unemployment in India.csv"
df = pd.read_csv(file_path)
print(df.head())
#Data Cleaning
# Check missing values
print(df.isnull().sum())
# Remove missing values
df.dropna(inplace=True)
# Remove extra spaces from column names
df.columns = df.columns.str.strip()
print(df.columns)
#Exploratory Data Analysis
print(df.info())
print(df.describe())
print(df['Region'].unique())
# Convert 'Date' column
df['Date'] = pd.to_datetime(df['Date'])
print(df['Date'].head())
# Visualize Overall Unemployment Rate
plt.figure(figsize=(12,6))
plt.plot(df['Date'], df['Estimated Unemployment Rate (%)'])
plt.title("Unemployment Rate Over Time")
plt.xlabel("Date")
plt.ylabel("Unemployment Rate (%)")
plt.xticks(rotation=45)
plt.show()
# Analysing Covid-19 Impact
covid_data = df[df['Date'].dt.year == 2020]
plt.figure(figsize=(12,6))
sns.lineplot(
    x='Date',
    y='Estimated Unemployment Rate (%)',
    data=covid_data
)
plt.title("Covid-19 Impact on Unemployment")
plt.xticks(rotation=45)
plt.show()
# Regional Analysis
plt.figure(figsize=(14,8))
sns.barplot(
    x='Region',
    y='Estimated Unemployment Rate (%)',
    data=df
)
plt.xticks(rotation=90)
plt.title("Region-wise Unemployment Rate")
plt.show()
# Monthly Analysis
df['Month'] = df['Date'].dt.month
monthly_avg = df.groupby('Month')['Estimated Unemployment Rate (%)'].mean()
plt.figure(figsize=(10,5))
monthly_avg.plot(kind='line', marker='o')
plt.title("Monthly Average Unemployment Trend")
plt.xlabel("Month")
plt.ylabel("Average Unemployment Rate")
plt.grid(True)
plt.show()
# Corelation Heatmap
numeric_df = df.select_dtypes(include=np.number)
plt.figure(figsize=(8,6))
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()