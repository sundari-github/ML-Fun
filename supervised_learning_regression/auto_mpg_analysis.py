import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import PolynomialFeatures    

# Load the dataset
df = pd.read_csv("auto-mpg.csv")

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

''' **** Data Preprocessing **** '''

# Horsepower column seems to be object type, convert it to numeric
print("\nConverting horsepower column to numeric...")
df["horsepower"] = pd.to_numeric(df["horsepower"], errors="coerce")
print(df.describe())

# Check for missing values
print("\nMissing values in the dataset:")
print(df.isnull().sum())

# # Drop rows with missing values
# print("\nDropping rows with missing values...")
# df = df.dropna()

# Instead of dropping the rows with missing values, 
# we can replace them with the mean of the column for numeric columns only
# and for categorical columns, we can replace them with the mode of the column
categorical_columns = df.select_dtypes(include=["object"]).columns
print("\nCategorical columns:", categorical_columns)
print("\nReplacing categorical missing values with the mode of the column...")
df[categorical_columns] = df[categorical_columns].fillna(df[categorical_columns].mode().iloc[0])
print("\nReplacing numerical missing values with the mean of the column...")
df = df.fillna(df.mean(numeric_only=True))

''' **** Visualization **** '''

# Visualize the data
print("\nVisualizing the data...")
# In a pairplot, the diagonal elements are histograms of the individual variables
# and the off-diagonal elements are scatter plots of the pairwise combinations of variables

# Commenting temporarily for testing other parts of code
# pp = sns.pairplot(df)
# pp.fig.suptitle("Pairplot of the dataset")
# # plt.tight_layout() 
# plt.subplots_adjust(bottom=0.1) # To prevent the title from overlapping with the x-axis labels
# plt.show()

''' **** Model Building **** '''

# Drop the 'car name' column as it is not needed for the analysis
print("\nDropping the 'car name' column...")
df = df.drop("car name", axis=1)

# Assign values to the Categorical variable origin
print("\nAssigning values to the Categorical variable origin...")
df["origin"] = df["origin"].replace({1: "USA", 2: "Europe", 3: "Japan"})

# Display the first few rows
print("First few rows of the dataset:")
print(df.head())

# Create dummy variables for the categorical variable origin using one-hot encoding method
print("\nCreating dummy variables for the categorical variable origin using one-hot encoding method...")
df = pd.get_dummies(df, columns=["origin"], dtype=int)

# Display the first few rows
print("First few rows of the dataset:")
print(df.head())

# Dropping one of the dummy variables to avoid multicollinearity
print("\nDropping one of the dummy variables to avoid multicollinearity...")
df = df.drop("origin_Japan", axis=1)

# Display the first few rows
print("First few rows of the dataset:")
print(df.head())

# Split the data into training (70%) and testing (30%) sets
print("\nSplitting the data into training (70%) and testing (30%) sets...")
X = df.drop("mpg", axis=1) # Features. 2D Matrix
y = df["mpg"] # Target variable. 1D Vector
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
print("\nModel coefficients:")
for feature, coefficient in zip(X_train.columns, linear_model_var.coef_):
    print(f"{feature}: {coefficient}")

# Display the model intercept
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

# Trying to see if Polynomial Equation will make the model even better
print(f'Fitting a polynomial model to the test data')
polynomial_model_var = PolynomialFeatures(degree=2) # order of the polynomial is 2; x1*x2, x1*x1, etc
X_train_poly = polynomial_model_var.fit_transform(X_train)
X_test_poly = polynomial_model_var.transform(X_test)

polynomial_model = LinearRegression()
polynomial_model.fit(X_train_poly, y_train)

print("\nR^2 for the polynomial model on the training dataset:")
print(polynomial_model.score(X_train_poly, y_train))

print("\nR^2 for the polynomial model on the test dataset:")
print(polynomial_model.score(X_test_poly, y_test))

'''
The difference in the R^2 value for training data set is .08
The difference in the R^2 value for test data set is .05
The difference is not too much for the model complexity between linear and polynomial
So, the complexity of the model is probably not a worthy addition and it is better to 
keep the linear one
'''