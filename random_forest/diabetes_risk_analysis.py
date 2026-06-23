import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, auc

# Set the display option to show all columns without truncation
pd.set_option('display.max_colwidth', None) # Prevents truncation of values inside a column
pd.set_option('display.max_columns', None) # Prevents truncation of columns as a whole
pd.set_option('display.width', None) # Prevents truncation of rows (tells Pandas to auto-detect your terminal width and properly wrap rows to the next line instead of truncating them)

# Load the dataset
data = pd.read_csv('pima-indians-diabetes.csv')

# Dimension of the dataset
print("Dataset shape:", data.shape)

# Display column names and any null values in the dataset
print("Column names:", data.columns)
print("Null values in each column:\n", data.isnull().sum())
print("Random 5 rows from the dataset:\n", data.sample(5))

# Find how much of the data set has 0 values in each column
print("Count of 0 values in each column:\n", (data == 0).sum())

# If BMI is 0, take the mean of the BMI values of people in the same age group and replace with that value
for i in range(len(data)):
    if data.loc[i, 'BMI'] == 0:
        data.loc[i, 'BMI'] = data.loc[data['Age'] == data.loc[i, 'Age'], 'BMI'].mean()
    if data.loc[i, 'Glucose'] == 0:
        data.loc[i, 'Glucose'] = data.loc[data['Age'] == data.loc[i, 'Age'], 'Glucose'].mean()
    if data.loc[i, 'BloodPressure'] == 0:
        data.loc[i, 'BloodPressure'] = data.loc[data['Age'] == data.loc[i, 'Age'], 'BloodPressure'].mean()
    if data.loc[i, 'SkinThickness'] == 0:
        data.loc[i, 'SkinThickness'] = data.loc[data['Age'] == data.loc[i, 'Age'], 'SkinThickness'].mean()
    if data.loc[i, 'Insulin'] == 0:
        data.loc[i, 'Insulin'] = data.loc[data['Age'] == data.loc[i, 'Age'], 'Insulin'].mean()

# Find how much of the data set has 0 values in each column
print("Count of 0 values in each column:\n", (data == 0).sum())

# Print random 5 rows from the dataset
print("Random 5 rows from the dataset:\n", data.sample(5))

# %age of Class Column
print("Percentage of Class 1 and Class 0:\n", data['Class'].value_counts(normalize=True) * 100)

# Separate dependent and independent variables
x = data.drop('Class', axis=1)
y = data['Class']

# Split the data into training and testing sets such that the train and test data
# for both dependent and independent variables are in the same order.
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)

# Print the training and testing sets
print("x_train shape:", x_train.shape)
print("x_test shape:", x_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

# Print the % of Class in train and test data
print("% of Class 1 and Class 0 in train data:", y_train.value_counts(normalize=True) * 100)
print("% of Class 1 and Class 0 in test data:", y_test.value_counts(normalize=True) * 100)

# Fit a random forest classifier to the data
# n_estimators is the number of trees in the forest
# random_state is the seed for the random number generator
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(x_train, y_train)

# Make predictions on the test set
y_pred = model.predict(x_test)

# Evaluate the model
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))


