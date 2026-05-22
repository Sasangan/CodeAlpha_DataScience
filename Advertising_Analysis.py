import kagglehub
# Download latest version
path = kagglehub.dataset_download("bumba5341/advertisingcsv")
print("Path to dataset files:", path)
#Importing necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
# Load the dataset
import os
path = r"C:\Users\Sasangan\.cache\kagglehub\datasets\bumba5341\advertisingcsv\versions\1"
print(os.listdir(path))
file_path = path + r"\Advertising.csv"
df = pd.read_csv(file_path)
print(df.head())
# Exploratory Data Analysis
print(df.info())
print(df.describe())
print(df.isnull().sum())
# Data Cleaning
if 'Unnamed: 0' in df.columns:
    df.drop('Unnamed: 0', axis=1, inplace=True)
print(df.head())
# Visualize Relationships
plt.figure(figsize=(8,5))
sns.scatterplot(
    x='TV',
    y='Sales',
    data=df
)
plt.title("TV Advertising vs Sales")
plt.show()
# Radio Advertising vs Sales
plt.figure(figsize=(8,5))
sns.scatterplot(
    x='Radio',
    y='Sales',
    data=df
)
plt.title("Radio Advertising vs Sales")
plt.show()
# Newspaper Advertising vs Sales
plt.figure(figsize=(8,5))
sns.scatterplot(
    x='Newspaper',
    y='Sales',
    data=df
)
plt.title("Newspaper Advertising vs Sales")
plt.show()
# Corelation Heatmap
plt.figure(figsize=(8,6))
sns.heatmap(
    df.corr(),
    annot=True,
    cmap='coolwarm'
)
plt.title("Feature Correlation Heatmap")
plt.show()
# Preparin Features and Target
X = df[['TV', 'Radio', 'Newspaper']]
y = df['Sales']
# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
# train Regression Model
model = LinearRegression()
model.fit(X_train, y_train)
# Predictions
y_pred = model.predict(X_test)
print(y_pred[:5])
# Evaluate the model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)
# Actual vs Predicted
plt.figure(figsize=(8,5))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.show()