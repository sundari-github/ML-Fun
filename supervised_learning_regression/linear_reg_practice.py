import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import PolynomialFeatures    

# Load the dataset
df = pd.read_csv("boston.csv")

''' **** Understanding the dataset **** '''

# Total Rows and Columns
print("Total Rows and Columns:")
print(df.shape)

# Display the first few rows
print("First few rows of the dataset:")
print(df.head())

# Display basic information
print("\nBasic information of the dataset:")
print(df.info())

# Display descriptive statistics
print("\nDescriptive statistics of the dataset:")
print(df.describe())

''' **** Visual Representation **** '''

# Create a heatmap of the correlation matrix
# Correlation is a bivariate measurement that looks 2 features at a time, in vaccuum.
# It does not account for the effect of other features.
print("\nCreating a heatmap of the correlation matrix...")
correlation_matrix = df.corr()
plt.figure(figsize=(12, 10))
sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Matrix of the dataset")
plt.show()

# MEDV has the strongest positive correlation with RM
# MEDV has the strongest negative correlation with LSTAT

''' **** Model Building **** '''

# Split the data into training (70%) and testing (30%) sets
print("\nSplitting the data into training (70%) and testing (30%) sets...")
X = df.drop("MEDV", axis=1) # Features. 2D Matrix
y = df["MEDV"] # Target variable. 1D Vector
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Display the first few rows
print("First few rows of the training set:")
print(X_train.head())
print("\nFirst few rows of the testing set:")
print(X_test.head())
print("\nFirst few rows of the training set:")
print(y_train.head())
print("\nFirst few rows of the testing set:")
print(y_test.head())

# Fit a linear regression model to the training data
print("\nFitting a linear regression model to the training data...")
linear_model_var = LinearRegression()
linear_model_var.fit(X_train, y_train)

# Display the model coefficients alongwith the feature names
# The coefficients are the weights assigned to each feature
# Linear regression is a multivariate measurement. The coefficients represent the effect
# of the feature on the target variable, holding all other features constant.
print("\nModel coefficients:")
for feature, coefficient in zip(X_train.columns, linear_model_var.coef_):
    print(f"{feature}: {coefficient}")

# Display the model intercept
# The intercept is the value of the target variable when all features are 0
print("\nModel intercept:")
print(linear_model_var.intercept_)

# R^2 for the model on the training dataset
# Closer to 1, the better the model is at explaining the variance in the target variable
# This is called in-sample R^2
print("\nR^2 for the model on the training dataset:")
print(linear_model_var.score(X_train, y_train))

# R^2 for the model on the test dataset
# Closer to 1, the better the model is at explaining the variance in the target variable
# This is called out-of-sample R^2
print("\nR^2 for the model on the test dataset:")
print(linear_model_var.score(X_test, y_test))  

# RMSE for the model on the test dataset
# Unit of RMSE is same as the unit of the target variable  
print("\nRMSE for the model on the test dataset:")
print(np.sqrt(mean_squared_error(y_test, linear_model_var.predict(X_test))))