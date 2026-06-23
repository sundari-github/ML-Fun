from sklearn.tree import plot_tree
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score

# Set the display option to show all columns without truncation
pd.set_option('display.max_colwidth', None) # Prevents truncation of values inside a column
pd.set_option('display.max_columns', None) # Prevents truncation of columns as a whole
pd.set_option('display.width', None) # Prevents truncation of rows (tells Pandas to auto-detect your terminal width and properly wrap rows to the next line instead of truncating them)

loan_df = pd.read_csv('Loan_Delinquent_Dataset.csv')

# Print Shape, Column, Null Values and Random Rows
print(f"Shape: {loan_df.shape}")
print(f"\nColumns:\n{loan_df.columns}")
print(f"\nNull Values:\n{loan_df.isnull().sum()}")
print(f"\nRandom Rows:\n{loan_df.sample(5)}")

# Print the unique values of term, gender, purpose, home_ownership, age, FICO
print(f"\nUnique Values:\n{loan_df['term'].unique()}")
print(f"\nUnique Values:\n{loan_df['gender'].unique()}")
print(f"\nUnique Values:\n{loan_df['purpose'].unique()}")
print(f"\nUnique Values:\n{loan_df['home_ownership'].unique()}")
print(f"\nUnique Values:\n{loan_df['age'].unique()}")
print(f"\nUnique Values:\n{loan_df['FICO'].unique()}")

# purpose has 2 categories 'other' and 'Other'. Concatenate them
loan_df['purpose'] = loan_df['purpose'].replace('other', 'Other')
print(f"\nUnique Values:\n{loan_df['purpose'].unique()}")

# Remove 'months' string from term column and convert the rest to int
loan_df['term'] = loan_df['term'].str.replace('months', '')
loan_df['term'] = loan_df['term'].astype(int)

# Plot a histogram for gender Vs isDelinquent
plt.figure(figsize=(10, 6))
sns.histplot(data=loan_df, x='gender', hue='isDelinquent', multiple='stack', palette='viridis')
plt.title('Gender Vs isDelinquent')
plt.xlabel('Gender')
plt.ylabel('Count')
plt.legend(title='isDelinquent')
plt.show()

# isDelinquent          0          1
# gender
# Female        37.051873  62.948127
# Male          30.160183  69.839817

# Show a percentage of gender Vs isDelinquent
gender_delinquency_percentage = loan_df.groupby(['gender', 'isDelinquent']).size().unstack(fill_value=0)
delinquency_percentage = gender_delinquency_percentage.apply(lambda x: x / x.sum() * 100, axis=1)
print("Delinquency Percentage by Gender:\n", delinquency_percentage)

# As the % of defaulters don't have a significant impact on gender, 
# Create dummy variable for gender by using get_dummies()
loan_df = pd.concat([loan_df, pd.get_dummies(loan_df['gender'], prefix='gender', drop_first=True)], axis=1)
loan_df.drop(columns=['gender'], inplace=True)
print(f"\nRandom Rows:\n{loan_df.sample(5)}")
print(f"\nColumns:\n{loan_df.columns}")

# Calculate the percentage of home_ownership Vs isDelinquent
home_ownership_delinquency_percentage = loan_df.groupby(['home_ownership', 'isDelinquent']).size().unstack(fill_value=0)
delinquency_percentage = home_ownership_delinquency_percentage.apply(lambda x: x / x.sum() * 100, axis=1)
print("Delinquency Percentage by Home Ownership:\n", delinquency_percentage)

# isDelinquent            0          1
# home_ownership
# Mortgage        33.528658  66.471342
# Own             29.735936  70.264064
# Rent            33.301380  66.698620

# As the % of defaulters don't have a significant impact on home_ownership, 
# Create dummy variable for home_ownership by using get_dummies()
loan_df = pd.concat([loan_df, pd.get_dummies(loan_df['home_ownership'], prefix='home_ownership', drop_first=True)], axis=1)
loan_df.drop(columns=['home_ownership'], inplace=True)
print(f"\nRandom Rows:\n{loan_df.sample(5)}")
print(f"\nColumns:\n{loan_df.columns}") 

# Plot a histogram for purpose Vs isDelinquent
plt.figure(figsize=(10, 6))
sns.histplot(data=loan_df, x='purpose', hue='isDelinquent', multiple='stack', palette='viridis')
plt.title('Purpose Vs isDelinquent')
plt.xlabel('Purpose')
plt.ylabel('Count')
plt.legend(title='isDelinquent')
plt.show()

# Calculate the percentage of purpose Vs isDelinquent
purpose_delinquency_percentage = loan_df.groupby(['purpose', 'isDelinquent']).size().unstack(fill_value=0)
delinquency_percentage = purpose_delinquency_percentage.apply(lambda x: x / x.sum() * 100, axis=1)
print("Delinquency Percentage by Purpose:\n", delinquency_percentage)

# isDelinquent          0          1
# purpose
# Car           32.596154  67.403846
# House         32.965757  67.034243
# Medical       40.225564  59.774436
# Other         35.346535  64.653465
# Personal      30.717489  69.282511
# Wedding       34.068627  65.931373

# Target Encoding (Mean Encoding) for 'purpose'
# We replace each purpose category with its corresponding delinquency probability (the percentage of 1s).
# This perfectly converts the categories into continuous numeric risk scores that the Decision Tree can use!
purpose_risk_scores = loan_df.groupby('purpose')['isDelinquent'].mean()
loan_df['purpose'] = loan_df['purpose'].map(purpose_risk_scores)

print("\nRandom Rows after Target Encoding 'purpose':")
print(loan_df.sample(5))

# Convert 'age' and 'FICO' to numeric 
# Because these are ordinal (they have a mathematical order) and only have 2 categories,
# mapping them to 0 and 1 is perfect! The tree will simply split at 0.5.
# Decision Trees do not care about the "weight" or "direction" of the numbers. 
# A Decision Tree simply looks for a way to split the data to group similar outcomes together.
loan_df['age'] = loan_df['age'].map({'20-25': 0, '>25': 1})
loan_df['FICO'] = loan_df['FICO'].map({'300-500': 0, '>500': 1})

print("\nFinal Data ready for Machine Learning:")
print(loan_df.head())   

X = loan_df.drop(columns=['ID', 'isDelinquent'])
y = loan_df['isDelinquent']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

# Create the Decision Tree Model
# random_state is used for reproducibility, ensuring we get the same random splits every time we run the code.
dtree = DecisionTreeClassifier(random_state=42)

# Train the Model
dtree.fit(X_train, y_train)

print("\n✅ Decision Tree Model successfully trained!")

# Measure the Impurity (Entropy/Gini) of the Root Node (Before any Splits)
# The calculation for the Root Node is simply the Gini impurity of the entire training dataset.
# Gini = 1 - (p(0)^2 + p(1)^2)
# p(0) = proportion of class 0 (Good)
# p(1) = proportion of class 1 (Bad)
p_0 = y_train.value_counts(normalize=True)[0]
p_1 = y_train.value_counts(normalize=True)[1]
root_gini = 1 - (p_0**2 + p_1**2)

print("Gini impurity of the Root Node:", root_gini)
print("Accuracy WITHOUT pruning:", accuracy_score(y_test, dtree.predict(X_test)))

# Visualize the Decision Tree
plt.figure(figsize=(20,10))
plot_tree(dtree, filled=True, feature_names=X.columns, class_names=['Good', 'Bad'], fontsize=10)
plt.title("Decision Tree for Loan Repayment Prediction")
plt.show()

# Aim is to reduce this value as much as possible.
# Ideally, we want to get it close to 0.0 (meaning perfect separation of classes).
# We can achieve this by splitting the data into smaller subsets based on certain criteria.

# Pruning the model with max_depth
dtree_pruned = DecisionTreeClassifier(max_depth=3, random_state=42)
dtree_pruned.fit(X_train, y_train)

print("\n✅ Decision Tree Model with max_depth=3 successfully trained!")

# Visualize the Pruned Decision Tree
plt.figure(figsize=(20,10))
plot_tree(dtree_pruned, filled=True, feature_names=X.columns, class_names=['Good', 'Bad'], fontsize=10)
plt.title("Pruned Decision Tree for Loan Repayment Prediction")
plt.show()

print("Accuracy WITH max_depth=3:", accuracy_score(y_test, dtree_pruned.predict(X_test)))

# Trying more pruning 
dtree_prune_1 = DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=42)
dtree_prune_1.fit(X_train, y_train)

print("\n✅ Decision Tree Model with max_depth=4 and min_samples_leaf=10 successfully trained!")

# Visualize the Pruned Decision Tree
plt.figure(figsize=(20,10))
plot_tree(dtree_prune_1, filled=True, feature_names=X.columns, class_names=['Good', 'Bad'], fontsize=10)
plt.title("Pruned Decision Tree for Loan Repayment Prediction")
plt.show()

print("Accuracy WITH max_depth=4 & min_samples=10:", accuracy_score(y_test, dtree_prune_1.predict(X_test)))   

# Accuracy only improved a little bit (from 84.9% to 85.1%)
# It's a good point to stop
# The unpruned tree had hundreds of rules and was an incomprehensible maze.
# Your pruned tree (max_depth=4) has a maximum of just 16 leaves. It's incredibly simple!
# The unpruned tree "cheated" by memorizing the training data.
# Your pruned tree learned the ACTUAL underlying patterns of the data, meaning it will
# remain highly accurate on new customers in the future.
# Getting 85% accuracy on loan defaults with a simple, interpretable model is a perfectly trained model!
