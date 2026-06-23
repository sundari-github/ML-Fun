from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set the display option to show all columns without truncation
pd.set_option('display.max_colwidth', None) # Prevents truncation of values inside a column
pd.set_option('display.max_columns', None) # Prevents truncation of columns as a whole
pd.set_option('display.width', None) # Prevents truncation of rows (tells Pandas to auto-detect your terminal width and properly wrap rows to the next line instead of truncating them)

# Load the dataset
used_cars_data = pd.read_csv('used_cars_data.csv')

# Dimension of the dataset
print("Dataset shape:", used_cars_data.shape)

# Display column names and any null values in the dataset
print("Column names:", used_cars_data.columns)
print("Null values in each column:\n", used_cars_data.isnull().sum())

# We can drop the S.No. and Name columns as they are not useful for the analysis
used_cars_data = used_cars_data.drop(columns=['S.No.', 'Name'])
print("Column names:", used_cars_data.columns)

# Get the unique set of Location 
print("Unique values in Location column:", used_cars_data['Location'].unique())

cost_of_living_index = {
    'Mumbai': 11,      # Most expensive
    'Delhi': 10,
    'Bangalore': 9,
    'Pune': 8,
    'Hyderabad': 7,
    'Chennai': 6,
    'Ahmedabad': 5,
    'Kochi': 4,
    'Kolkata': 3,      # Known for being highly affordable among major metros
    'Coimbatore': 2,
    'Jaipur': 1        # Relatively low cost of living
}

# Map the cost of living index to the Location column
used_cars_data['Cost_of_Living_Index'] = used_cars_data['Location'].map(cost_of_living_index)
used_cars_data.drop(columns=['Location'], inplace=True)
print("Column names:", used_cars_data.columns)

# Print the unique values of Year column
print("Unique values in Year column:", used_cars_data['Year'].unique())

# Create a column 'Car_Age' by subtracting the 'Year' column from the current year
current_year = 2026
used_cars_data['Car_Age'] = current_year - used_cars_data['Year']
used_cars_data.drop(columns=['Year'], inplace=True)
print("Column names:", used_cars_data.columns)

# Print the unique values of Car_Age column
print("Unique values in Car_Age column:", used_cars_data['Car_Age'].unique())

# Unique values of Fuel_Type column
print("Unique values in Fuel_Type column:", used_cars_data['Fuel_Type'].unique())
# Relationship between Fuel_Type and New_Price
fuel_price_relationship = used_cars_data.groupby('Fuel_Type')['New_Price'].mean().reset_index()
print("Relationship between Fuel_Type and New_Price:\n", fuel_price_relationship)

'''
Below Implementation was the original thought. But when looking at mileage in different units, 
mapping the Fuel_Type to a scale of 1-5 would not let the model understand the significance of the 
Mileage value without the unit km/kg or km/l. 
Standard linear regression treats your 1-5 scale as a strictly continuous mathematical trend 
(e.g., assuming Diesel is exactly 5 times "more" of something than CNG). 
It won't act as an indicator to switch between interpreting km/kg and kmpl.

Hence changing the below implementation to use one-hot encoding for Fuel_Type column
'''

# # Above relationship shows that this is the order of cheapest to most expensive
# # CNG < LPG < Petrol < Electric < Diesel
# # We can map the Fuel_Type column to integers based on this order

# fuel_type_mapping = {
#     'CNG': 1,
#     'LPG': 2,
#     'Petrol': 3,
#     'Electric': 4,
#     'Diesel': 5
# }
# used_cars_data['Fuel_Type'] = used_cars_data['Fuel_Type'].map(fuel_type_mapping)
# print("Column names:", used_cars_data.columns)

# Create one-hot encoding for Fuel_Type column, dropping the first dummy to avoid the dummy variable trap
fuel_type_dummies = pd.get_dummies(used_cars_data['Fuel_Type'], prefix='Fuel_Type', drop_first=True)
used_cars_data = pd.concat([used_cars_data, fuel_type_dummies], axis=1)
used_cars_data.drop(columns=['Fuel_Type'], inplace=True)
print("Column names:", used_cars_data.columns)

# Randomly sample 5 rows from the dataset
print("Randomly sampled 5 rows from the dataset:\n", used_cars_data.sample(5))

# Relationship between Transmission and Price
transmission_price_relationship = used_cars_data.groupby('Transmission')['Price'].mean().reset_index()
print("Relationship between Transmission and Price:\n", transmission_price_relationship)

# Automatic is more expensive than Manual
# We can map the Transmission column to integers based on this order
transmission_mapping = {
    'Manual': 1,
    'Automatic': 2
}
used_cars_data['Transmission'] = used_cars_data['Transmission'].map(transmission_mapping)
print("Column names:", used_cars_data.columns)  

# Sample 5 rows from the dataset
print("Randomly sampled 5 rows from the dataset:\n", used_cars_data.sample(5))

# Unique values of Owner_Type column and count of each unique value
print("Unique values in Owner_Type column:", used_cars_data['Owner_Type'].unique())
print("Count of each unique value in Owner_Type column:", used_cars_data['Owner_Type'].value_counts())
# Relationship between Owner_Type and Price
owner_price_relationship = used_cars_data.groupby('Owner_Type')['Price'].mean().reset_index()
print("Relationship between Owner_Type and Price:\n", owner_price_relationship)

# First Owner is of the highest price, followed by Second Owner, then Third Owner, then Fourth & Above Owner
# We can map the Owner_Type column to integers based on this order
owner_type_mapping = {
    'First': 4,
    'Second': 3,
    'Third': 2,
    'Fourth & Above': 1
}
used_cars_data['Owner_Type'] = used_cars_data['Owner_Type'].map(owner_type_mapping)
print("Column names:", used_cars_data.columns)

# Sample 5 rows from the dataset
print("Randomly sampled 5 rows from the dataset:\n", used_cars_data.sample(5))

# Combine columns Engine and Power as they are related to each other
# Find the unique values of Engine and Power columns
print("Unique values in Engine column:", used_cars_data['Engine'].unique())
print("Unique values in Power column:", used_cars_data['Power'].unique())

# Remove the 'CC' and 'bhp' from the Engine and Power columns
# Any NaN (Not a Number / null string) values in the column are simply ignored during the replacement process. 
# Pandas skips over them, and they are left exactly as NaN.
used_cars_data['Engine'] = used_cars_data['Engine'].str.replace(' CC', '')
used_cars_data['Power'] = used_cars_data['Power'].str.replace(' bhp', '')

# Convert the columns to numeric (float), converting any invalid strings to NaN
used_cars_data['Engine'] = pd.to_numeric(used_cars_data['Engine'], errors='coerce')
used_cars_data['Power'] = pd.to_numeric(used_cars_data['Power'], errors='coerce')

# Print the number of null values before imputation
print(f"Nulls in Power before imputation: {used_cars_data['Power'].isnull().sum()}")

# Impute (fill) null Power values with the median Power of other rows that have the same Engine value
used_cars_data['Power'] = used_cars_data['Power'].fillna(used_cars_data.groupby('Engine')['Power'].transform('median'))

# Print the number of null values after imputation
print(f"Nulls in Power after imputation: {used_cars_data['Power'].isnull().sum()}")

# Combine Engine and Power into a single feature for modeling: Power-to-Engine Ratio (bhp per CC)
used_cars_data['Power_to_Engine_Ratio'] = used_cars_data['Power'] / used_cars_data['Engine']

# Drop the original Engine and Power columns to avoid multicollinearity
used_cars_data.drop(columns=['Engine', 'Power'], inplace=True)

print("Column names after combining Engine and Power:", used_cars_data.columns)

# Find the unique values of Mileage column
print("Unique values in Mileage column:", used_cars_data['Mileage'].unique())

# Convert kmpl and km/kg into a common unit for baselining comparison
used_cars_data['Mileage'] = used_cars_data['Mileage'].str.replace(' km/kg', '').str.replace(' kmpl', '')
used_cars_data['Mileage'] = pd.to_numeric(used_cars_data['Mileage'], errors='coerce')
print("Unique values in Mileage column after cleaning:", used_cars_data['Mileage'].unique())

# Print sample 5 rows from the dataset
print("Sample 5 rows from the dataset:\n", used_cars_data.sample(5))

# Print null values in each column and the percentage of null values
print("Null values in each column:\n", used_cars_data.isnull().sum())
print("Percentage of null values in each column:\n", used_cars_data.isnull().sum() / len(used_cars_data) * 100)

# Find the relationship between seats and New_Price
seats_price_relationship = used_cars_data.groupby('Seats')['New_Price'].mean().reset_index()
print("Relationship between Seats and New_Price:\n", seats_price_relationship)

# Draw Plots to understand the relationship
plt.figure(figsize=(18, 5))

# Plot 1: Bar Plot (for averages)
plt.subplot(1, 3, 1)
sns.barplot(x='Seats', y='New_Price', data=seats_price_relationship)
plt.title('Average New_Price by number of Seats')

# Plot 2: Box Plot (for distributions)
plt.subplot(1, 3, 2)
sns.boxplot(x='Seats', y='New_Price', data=used_cars_data)
plt.title('Distribution of New_Price by number of Seats')

# Plot 3: Line Plot (to easily see the trend!)
plt.subplot(1, 3, 3)
sns.lineplot(x='Seats', y='New_Price', data=used_cars_data, errorbar=None, marker='o', color='purple')
plt.title('Trend in New_Price as Seats Increase')

plt.tight_layout()
plt.show()

# After looking at the plots, if you still don't find a clear relationship, you can drop the Seats column.
used_cars_data.drop(columns=['Seats'], inplace=True)
print("Column names after dropping Seats column:", used_cars_data.columns)

# 17% of the data is missing for the Price column. 
# Instead of dropping those rows completely, we split them off into an 'unlabeled' prediction set.
prediction_data = used_cars_data[used_cars_data['Price'].isnull()]

# We then isolate the rows that actually have a Price to be our modeling dataset
modeling_data = used_cars_data[used_cars_data['Price'].notnull()]

print(f"\nRows ready for modeling (Has Price): {modeling_data.shape[0]}")
print(f"Rows to predict later (Missing Price): {prediction_data.shape[0]}")

# Calculating the Z-Score for the columns in the modeling_data to identify outliers
numeric_columns = modeling_data.select_dtypes(include=[np.number]).columns
for column in numeric_columns:
    mean = modeling_data[column].mean()
    std = modeling_data[column].std()
    zscore = (modeling_data[column] - mean) / std
    # Number of outliers in the column (using a common threshold of |z| > 3)
    outliers = (zscore.abs() > 3).sum()
    print(f"Number of outliers in {column}: {outliers}")

# Wait for input before proceeding to the next steps of modeling
input("\nPress Enter to continue with modeling...")

# You will later perform your 70/30 train_test_split strictly on the `modeling_data`!

# Drop the tiny percentage of rows that still have nulls (like Mileage or Power_to_Engine_Ratio)
modeling_data = modeling_data.dropna()

# Linear model for price prediction on the modeling_data 
X = modeling_data.drop(columns=['Price'])
y = modeling_data['Price']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Initialize the Linear Regression model
linear_reg = LinearRegression()

# Train the model
linear_reg.fit(X_train, y_train)

# Make predictions on the test set
y_pred = linear_reg.predict(X_test)

# Evaluate the model
# R-squared score explains how much % of the price is predicted correctly on the test and train sets
r2 = r2_score(y_test, y_pred)
print(f"R-squared score on the test set: {r2}")

r2_train = r2_score(y_train, linear_reg.predict(X_train))
print(f"R-squared score on the training set: {r2_train}")

# Root mean squared error 
# This explains by how much in target-variable-units is the prediction off on average on the test and train sets
mse = mean_squared_error(y_train, linear_reg.predict(X_train))
rmse = np.sqrt(mse)
print(f"Root Mean Squared Error on the training set: {rmse}")

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
print(f"Root Mean Squared Error on the test set: {rmse}")

'''
R-squared score on the test set: 0.702987117403189
R-squared score on the training set: 0.7184017174415134
Root Mean Squared Error on the training set: 5.903832738854597
Root Mean Squared Error on the test set: 6.18035146181604

The above values confirm that this is a good prediction model for the car prices

'''

# Using this model to predict the prices of the cars in the prediction_data
# Drop columns Mileage and Power_To_Engine Ratio where the values are null 
prediction_data = prediction_data.dropna(subset=['Mileage', 'Power_to_Engine_Ratio'])
prediction_data_X = prediction_data.drop(columns=['Price'])
prediction_data['Price'] = linear_reg.predict(prediction_data_X)

# Print the predicted prices
print("Predicted prices:", prediction_data['Price'])

