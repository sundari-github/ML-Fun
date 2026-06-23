import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import PolynomialFeatures    

# Load the dataset
df = pd.read_csv("FIFA2019.csv")

# General Pandas Configurations
pd.set_option("display.max_columns", None)

''' **** Understanding the dataset **** '''

# Total Rows and Columns
print("Total Rows and Columns:")
print(df.shape)

# Display basic information
print("\nBasic information of the dataset:")
print(df.info())

# Display random 10 rows of the dataset, display all the columns
print("\nRandom 10 rows of the dataset:")
print(df.sample(10))

# Display descriptive statistics
print("\nDescriptive statistics of the dataset:")
print(df.describe())

''' 
**** Data Preprocessing ****

# There are different ways to do this and the decision to do this is highly dependent on the 
# functional knowledge of the domain that the data represents. 

   1. Drop Columns that are not necessary 
   2. Ensure that the datatype of the respective columns are valid for handling
        2.1 Convert Currency Strings to Float
        2.2 Convert Weight Units to Float
        2.3 Convert Height to a common unit
   3. Group columns for easier handling into a new column; Drop the original columns
   4. Ensure that the datatype of the final resulting dataset is valid for processing 
      and the number of columns have been optimally reduced. 
   5. Understanding correlation between the values through visual graphs
   6. Convert Non-Numeric columns to a value that the model can understand 
   7. Understand the top 10 most frequent values in the column and replace the rest with the mode/median/mean
      depending on the context of the data
   8. Dropping columns that did not have a significant correlation with the target variable
   9. Splitting columns for dummifying and then dropping the original column
   10. Handling Null columns - 
            The pattern of null could be something to analyze by itself Or, 
            substitute it with the value of median/mean (for numeric columns) or mode (for categorical columns) Or
            have the column with a value "Unknown" for categorical columns and -1 for numeric columns to signify that the value is missing Or
            Drop the column if the percentage of null values is very high and cannot be substituted with a reasonable value
   11. Handling Outliers -
            Understand the outliers using Z-Score method, IQR method, Boxplot method, etc. and 
            decide on how to handle them based on the context of the data.  
            We may have to understand how much the outlier values impact the outcome. 
                If the outliers have a significant impact on the outcome (through correlation), we may have to keep them as they are. 
                If the outliers do not have a significant impact on the outcome, we may have to handle them by 
                either substituting them with a reasonable value or dropping them.
    12. Variable Transformation -
            If the data is skewed, we may have to apply a transformation to make it more normally distributed
                (Stabilize Variance, Improves linearity between variables, etc.)
            E.g. Log Transformation, Square Root or cube root Transformation, Power Transformation, etc.
    13. Variable Scaling - 
            Adjusting the range or units of variables so that they are comparable and can be effectively used in machine learning algorithms.
               (Improves algorithm performance) 
            E.g. Standardization (Z-score normalization), Min-Max Scaling, Robust Scaling (IQR), etc
'''   

# Drop the following columns as they are not needed for the analysis
# 'Unnamed: 0', 'ID', 'Photo', 'Flag', 'Club Logo', 'Real Face', 'Jersey Number'

columns_to_drop = ['Unnamed: 0', 'ID', 'Photo', 'Flag', 'Club Logo', 'Real Face', 'Jersey Number']
print("\nDropping the following columns...")
df = df.drop(columns=columns_to_drop)

# For those object columns that have the € symbol, remove it and convert into float
# If the suffix is K, multiply by 1000
# If the suffix is M, multiply by 1000000
# If the suffix is B, multiply by 1000000000
# If the suffix is nothing, convert to float
def convert_currency_string(val):
    if pd.isna(val):
        return val
    # Strip any white spaces
    val = str(val).strip()
    val = val.replace('€', '')
    if 'K' in val:
        return float(val.replace('K', '')) * 1000
    elif 'M' in val:
        return float(val.replace('M', '')) * 1000000
    elif 'B' in val:
        return float(val.replace('B', '')) * 1000000000
    else:
        return float(val)

# When you use .apply() on a Pandas Series (like df[column]), it acts as a loop under the hood. 
# It takes the function you provide as an argument and executes it over every single item in that 
# column, one by one.
# Whatever your function returns for a given item becomes the new value for that row.

columns_to_convert = ['Value', 'Wage', 'Release Clause']
for column in columns_to_convert:
    df[column] = df[column].apply(convert_currency_string)

# Display random 5 rows of the dataset
print("\nRandom 5 rows of the dataset:")
print(df.sample(5))

# Want to find the unique units for the Weight column after removing the numbers from it
# The Weight column has values like '168lbs', '175lbs', etc.
# We need to remove the '168', '175', etc and get the unique suffix values 'lbs', 'kg', etc.

weight_unique_values = df["Weight"].unique()
weight_unique_units = []
for val in weight_unique_values:
    if pd.isna(val):
        continue
    for char in val:
        if char.isdigit():
            continue
        else:
            suffix = val[val.index(char):]
            if suffix not in weight_unique_units:
                weight_unique_units.append(suffix)
            break

print("\nUnique values for the Weight units column:")
print(weight_unique_units)

# Now that we found that all weights are of lbs units, we can confidently remove the units and convert the column to float
print("\nRemoving the units from the Weight column and converting it to float...")
df["Weight"] = df["Weight"].str.replace("lbs", "")
df["Weight"] = pd.to_numeric(df["Weight"])

# Height column is in the format of "feet'inches" e.g., "5'10"
# We need to convert it to inches
print("\nConverting the Height column to inches...")
def convert_height_to_inches(val):
    if pd.isna(val):
        return val
    # Strip any white spaces
    val = str(val).strip()
    # Split the string by '
    feet, inches = val.split("'", 1)
    # Convert to inches
    return int(feet) * 12 + int(inches)

df["Height"] = df["Height"].apply(convert_height_to_inches)

# Display random 5 rows of the dataset
print("\nRandom 5 rows of the dataset:")
print(df.sample(5))

# Adding a new column Joined_Year by extracting the year from the Joined column
# Use dt.year accessor after converted Joined to datetime   
print("\nAdding a new column Joined_Year by extracting the year from the Joined column...")
df["Joined"] = pd.to_datetime(df["Joined"])
df["Joined_Year"] = df["Joined"].dt.year

# Display random 5 rows of the dataset
print("\nRandom 5 rows of the dataset:")
print(df.sample(5))

# Work Rate column has 2 values separated by a / 
# Split into 2 columns based on / and trim the whitespaces before storing them in the new columns
print("\nSplitting the Work Rate column into 2 columns based on / and trimming the whitespaces before storing them in the new columns...")
df[['Work_Rate_1', 'Work_Rate_2']] = df['Work Rate'].str.split('/', expand=True)
df['Work_Rate_1'] = df['Work_Rate_1'].str.strip()
df['Work_Rate_2'] = df['Work_Rate_2'].str.strip()

# Drop the original Work Rate and Joined columns
df = df.drop('Work Rate', axis=1)
df = df.drop('Joined', axis=1)

# Display random 5 rows of the dataset
print("\nRandom 5 rows of the dataset:")
print(df.sample(5))

# There are columns that have this pattern <number1>+<number2>
# I want to trim +<number2> from those and just store <number1> as a float
# columns are LS, ST, RS, LW, LF, CF, RF, RW, LAM, CAM, RAM, LM, LCM, CM, RCM, RM, LWB,
# LDM, CDM, RDM, RWB, LB, LCB, CB, RCB, RB

columns_to_trim = ['LS', 'ST', 'RS', 'LW', 'LF', 'CF', 'RF', 'RW', 'LAM', 'CAM', 'RAM', 'LM', 'LCM', 'CM', 'RCM', 'RM', 'LWB', 'LDM', 'CDM', 'RDM', 'RWB', 'LB', 'LCB', 'CB', 'RCB', 'RB']
for column in columns_to_trim:
    df[column] = df[column].str.split('+', expand=True)[0]
    df[column] = pd.to_numeric(df[column])

# Display random 5 rows of the dataset
print("\nRandom 5 rows of the dataset:")
print(df.sample(5))

# Grouping columns for easier handling: Attack, Midfield, Defence, Goalkeeping
columns_to_group ={
    'Attack_columns': ['LS', 'ST', 'RS', 'LW', 'LF', 'CF', 'RF', 'RW', 'LAM', 'CAM', 'RAM', 'LM', 'LCM', 'CM', 'RCM', 'RM'],
    'Midfield_columns':  ['LDM', 'CDM', 'RDM', 'LWB', 'RWB', 'LB', 'RB'],
    'Defence_columns':  ['LCB', 'CB', 'RCB'],
    'Goalkeeping_columns':  ['GKDiving', 'GKHandling', 'GKPositioning', 'GKReflexes']

}

# Create new columns by taking the mean of the grouped columns
# axis=1 means row-wise mean, axis=0 means column-wise mean
print("\nCreating new columns by taking the mean of the grouped columns...")
for column in columns_to_group:
    df[column + '_Mean' ] = df[columns_to_group[column]].mean(axis=1)
    df = df.drop(columns=columns_to_group[column])

# Display random 5 rows of the dataset
print("\nRandom 5 rows of the dataset:")
print(df.sample(5)) 

# Finding the outlier for the Value column using Z-Score method
print("\nFinding the outlier for the Value column using Z-Score method...")
df['Value_Z_Score'] = (df['Value'] - df['Value'].mean()) / df['Value'].std()
outliers = df[df['Value_Z_Score'].abs() > 3]
print("\nOutliers in the Value column:")
print(outliers[['Name', 'Value', 'Value_Z_Score']])

# Find the outlier for the Value column using IQR method
print("\nFinding the outlier for the Value column using IQR method...")
Q1 = df['Value'].quantile(0.25)
Q3 = df['Value'].quantile(0.75) 
IQR = Q3 - Q1
lower_bound = Q1 - 6 * IQR
upper_bound = Q3 + 6 * IQR
outliers_iqr = df[(df['Value'] < lower_bound) | (df['Value'] > upper_bound)]
print("\nOutliers in the Value column using IQR method:") 
print(outliers_iqr[['Name', 'Value']])

# Find the outlier for the Value column using boxplot method
# print("\nFinding the outlier for the Value column using boxplot method...")
# plt.figure(figsize=(10, 6))
# sns.boxplot(y='Value', data=df)
# plt.title('Boxplot of Player Values')
# plt.show()