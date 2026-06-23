from sklearn.metrics import roc_curve
from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score
from sklearn.metrics import recall_score
from sklearn.metrics import precision_score
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set the display option to show all columns without truncation
pd.set_option('display.max_colwidth', None) # Prevents truncation of values inside a column
pd.set_option('display.max_columns', None) # Prevents truncation of columns as a whole
pd.set_option('display.width', None) # Prevents truncation of rows (tells Pandas to auto-detect your terminal width and properly wrap rows to the next line instead of truncating them)

# Load the dataset
credit_data = pd.read_csv('German_Credit.csv')

# Dimension of the dataset
print("Dataset shape:", credit_data.shape)

# Display column names and any null values in the dataset
print("Column names:", credit_data.columns)
print("Null values in each column:\n", credit_data.isnull().sum())
print("Random 5 rows from the dataset:\n", credit_data.sample(5))

# Find how much of the data set has Risk as 0 and Risk as 1
print("Count of Risk as 0:", credit_data[credit_data['Risk'] == 0].shape[0])
print("Count of Risk as 1:", credit_data[credit_data['Risk'] == 1].shape[0])

# Create dummy columns for Sex column
sex_dummies = pd.get_dummies(credit_data['Sex'], prefix='Sex', drop_first=True)
credit_data = pd.concat([credit_data, sex_dummies], axis=1)
credit_data.drop(columns=['Sex'], inplace=True)
print("Column names:", credit_data.columns)
print("Random 5 rows from the dataset:\n", credit_data.sample(5))

# Print the unique values of Job
print("Unique values of Job:\n", credit_data['Job'].unique())

# Map the Job column to numerical values
job_mapping = {'unskilled_and_non-resident': 0, 'skilled': 1, 'highly skilled': 2}
credit_data['Job'] = credit_data['Job'].map(job_mapping)
print("Random 5 rows from the dataset:\n", credit_data.sample(5))

# Print the unique values of Housing
print("Unique values of Housing:\n", credit_data['Housing'].unique())

# Map the Housing column to numerical values
housing_mapping = {'rent': 0, 'own': 1, 'free': 2}
credit_data['Housing'] = credit_data['Housing'].map(housing_mapping)
print("Random 5 rows from the dataset:\n", credit_data.sample(5))

# Print the unique values of Saving accounts
print("Unique values of Saving accounts:\n", credit_data['Saving accounts'].unique())

# Map the Saving accounts column to numerical values
saving_accounts_mapping = {'little': 0, 'moderate': 1, 'quite rich': 2, 'rich': 3}
credit_data['Saving accounts'] = credit_data['Saving accounts'].map(saving_accounts_mapping)
print("Random 5 rows from the dataset:\n", credit_data.sample(5))

# Print the unique values of Checking account
print("Unique values of Checking account:\n", credit_data['Checking account'].unique())

# Map the Checking account column to numerical values
checking_account_mapping = {'little': 0, 'moderate': 1, 'rich': 2}
credit_data['Checking account'] = credit_data['Checking account'].map(checking_account_mapping)
print("Random 5 rows from the dataset:\n", credit_data.sample(5))

# Print the unique values of Purpose
print("Unique values of Purpose:\n", credit_data['Purpose'].unique())

# Create dummy columns for Purpose column
# purpose_dummies = pd.get_dummies(credit_data['Purpose'], prefix='Purpose', drop_first=True)
# credit_data = pd.concat([credit_data, purpose_dummies], axis=1)
# credit_data.drop(columns=['Purpose'], inplace=True)
# print("Column names:", credit_data.columns)
# print("Random 5 rows from the dataset:\n", credit_data.sample(5))

# Had done the above initially later thought of categorizing the Purpose column 
# based on the ability to repay the loan
# I want to see percentage of people with each purpose who have good and bad credit risk
purpose_risk = credit_data.groupby(['Purpose', 'Risk']).size().unstack(fill_value=0)
purpose_risk_percentage = purpose_risk.apply(lambda x: x / x.sum() * 100, axis=1)
print("Percentage of people with each purpose who have good and bad credit risk:\n", purpose_risk_percentage)

# Purpose column in credit_data is categorical, so I want to convert it to numerical values
# 2: good, 1: moderate, 0: bad
# Values of 2, 1, 0 come from purpose_risk_percentage df 
# if the good risk percentage (Risk=0) is > 65% then credit_data['Purpose'] = 2
# if the good risk percentage (Risk=0) is <= 65% and > 60% then credit_data['Purpose'] = 1
# if the good risk percentage (Risk=0) is <= 60% then credit_data['Purpose'] = 0

credit_data['Purpose'] = credit_data['Purpose'].apply(lambda x: 2 if purpose_risk_percentage.loc[x, 0] > 65 else 1 if purpose_risk_percentage.loc[x, 0] > 60 else 0)
print("Random 5 rows from the dataset:\n", credit_data.sample(5))

# Split the data into features and target
X = credit_data.drop(columns=['Risk'])
y = credit_data['Risk']
print("Features:\n", X.head())
print("Target:\n", y.head())

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

# Build a logistic regression model
log_reg = LogisticRegression(solver='liblinear', random_state=42)
log_reg.fit(X_train, y_train)

# Predict the target variable
y_pred = log_reg.predict(X_test)

# Evaluate the model
# Accuracy is the ratio of correctly predicted instances to the total number of instances.
# TP/(TP+TN+FP+FN)
print("Accuracy:", accuracy_score(y_test, y_pred))

# Precision is the ratio of correctly predicted positive instances to the total number of predicted positive instances.
# TP/(TP+FP)
print("Precision:", precision_score(y_test, y_pred))

# Recall is the ratio of correctly predicted positive instances to the total number of actual positive instances.
# TP/(TP+FN)
print("Recall:", recall_score(y_test, y_pred))

# F1 Score is the harmonic mean of precision and recall.
# 2 * (Precision * Recall) / (Precision + Recall)
print("F1 Score:", f1_score(y_test, y_pred))

# Confusion Matrix is a table that is used to describe the performance of a classification model on a set of test data for which the 
# true values are known.
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

# Create a Pandas DataFrame to display it with row/column labels
# Transposing the array (cm.T) to place Predicted on rows and Actual on columns
cm_df = pd.DataFrame(cm.T, 
                     index=['Predicted 0 (Good)', 'Predicted 1 (Bad)'], 
                     columns=['Actual 0 (Good)', 'Actual 1 (Bad)'])
print("Confusion Matrix:\n", cm_df)

# Print them out individually for complete clarity
tn, fp, fn, tp = cm.ravel()
print(f"\nConfusion Matrix Breakdown:")
print(f"True Negatives (TN)  : {tn} (Predicted Good risk correctly)")
print(f"False Positives (FP) : {fp} (Predicted Bad risk, but actually Good)")
print(f"False Negatives (FN) : {fn} (Predicted Good risk, but actually Bad)")
print(f"True Positives (TP)  : {tp} (Predicted Bad risk correctly)")

# Result Analysis:
# Accuracy: 0.6933333333333334
# Precision: 0.48148148148148145
# Recall: 0.14285714285714285
# F1 Score: 0.22033898305084745
# Confusion Matrix: [[195, 78], [14, 13]]

# As the data for accuracy is good but precision and recall is not, 
# making few change to the model for better prediction

# 1. class_weight='balanced' gives more weight to the minority class (Risk 1)
# This is done to improve the recall of the model
# 
# 2. As the values of Credit Amount is high compared to other feature values, 
# it is dominating the model
# This is done to reduce the effect of Credit Amount on the model
#
# 3. Making the duration of the loan in months to years
# This is done to reduce the effect of Duration on the model

X_train['Duration'] = X_train['Duration'] / 12
X_test['Duration'] = X_test['Duration'] / 12

# Standardize the features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

log_reg = LogisticRegression(solver='newton-cg', class_weight='balanced', random_state=42)
log_reg.fit(X_train, y_train)

def evaluate_model_with_threshold(model, X, y, threshold=0.5):
    """
    Evaluates a classification model using a custom probability threshold.
    """
    # Get the raw probabilities for the positive class (Risk=1)
    y_pred_prob = model.predict_proba(X)[:, 1]
    
    # Apply the custom threshold
    y_pred_custom = (y_pred_prob >= threshold).astype(int)
    
    print(f"\n" + "="*50)
    print(f"Evaluation at Threshold: {threshold}")
    print(f"="*50)
    
    print("Accuracy :", accuracy_score(y, y_pred_custom))
    print("Precision:", precision_score(y, y_pred_custom))
    print("Recall   :", recall_score(y, y_pred_custom))
    print("F1 Score :", f1_score(y, y_pred_custom))
    
    cm = confusion_matrix(y, y_pred_custom, labels=[0, 1])
    cm_df = pd.DataFrame(cm.T, 
                         index=['Predicted 0 (Good)', 'Predicted 1 (Bad)'], 
                         columns=['Actual 0 (Good)', 'Actual 1 (Bad)'])
    print("\nConfusion Matrix:\n", cm_df)
    
    tn, fp, fn, tp = cm.ravel()
    print(f"\nBreakdown:")
    print(f"True Negatives (TN)  : {tn}")
    print(f"False Positives (FP) : {fp}")
    print(f"False Negatives (FN) : {fn}")
    print(f"True Positives (TP)  : {tp}")
    
    return y_pred_custom

# Plot a ROC Curve to determine the best threshold
# ROC Curve is a plot between True Positive Rate (Recall) and False Positive Rate
# False Positive Rate = FP / (FP + TN)
# True Positive Rate = TP / (TP + FN)

# Calculate ROC curve
fpr, tpr, thresholds = roc_curve(y_test, log_reg.predict_proba(X_test)[:, 1])

# Calculate Youden's J statistic to find the optimal threshold
# J = True Positive Rate (TPR) - False Positive Rate (FPR)
J_stats = tpr - fpr
optimal_idx = np.argmax(J_stats)
optimal_threshold = thresholds[optimal_idx]

print(f"\nOptimal Threshold (using Youden's J statistic): {optimal_threshold:.4f}")

# Plot ROC curve
plt.plot(fpr, tpr, label='ROC curve')
plt.plot([0, 1], [0, 1], 'k--', label='Random guess')

# Mark the optimal point on the curve
plt.scatter(fpr[optimal_idx], tpr[optimal_idx], marker='o', color='red', label=f'Best Threshold: {optimal_threshold:.2f}')

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC curve')
plt.legend(loc="lower right")
plt.show()

# 1. Test the default threshold of 0.5 (same as standard prediction)
evaluate_model_with_threshold(log_reg, X_test, y_test, threshold=0.5503) 
# as the above curve returned .5503 as the best threshold

# # 2. Test a lower threshold of 0.4 (More "paranoid", forces model to catch MORE Bad risks)
# evaluate_model_with_threshold(log_reg, X_test, y_test, threshold=0.35)

# # 3. Test a higher threshold of 0.6 (More "lenient", forces model to have LESS False Positives)
# evaluate_model_with_threshold(log_reg, X_test, y_test, threshold=0.7)
