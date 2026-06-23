import pandas as pd 
import seaborn as sspicon
import matplotlib.pyplot as plt
from ydata_profiling import ProfileReport

file = pd.read_csv('Titanic+Data+Set.csv')

print(f'{file.describe}')

# report = ProfileReport(file)
# report.to_file('Titanic_cleaned.html')

# print the numbers of missing values in the columns
print(f'{file.isnull().sum()}')
file.drop(['Cabin'], axis=1, inplace=True)

# Print the correlation value for PClass > 0.5
# Using abs gets both the strength of the relationship, irrespective of whether it is positive or negative
print(f'{file.corr(numeric_only=True)[abs(file.corr(numeric_only=True)["Pclass"])>0.5]}') 

# To get only the positive correlation - without the abs() function
print(f'{file.corr(numeric_only=True)[file.corr(numeric_only=True)["Pclass"]>0.5]}')

# Histplot of Parch
sspicon.histplot(data=file, x='Parch', bins=10, kde=True)
plt.show()

# Scatter plot of Age Vs Sex with hue as Survived
sspicon.scatterplot(data=file, x='Age', y='Sex', hue='Survived')
plt.show()

# Barplot of Pclass Vs Age with hue as Survived
sspicon.barplot(data=file, x='Pclass', y='Age', hue='Survived')
plt.show()

# Relation between Age and Survived
sspicon.scatterplot(data=file, x='Age', y='Survived')
plt.show()

# Count plot of Embarked with hue as Survived
sspicon.countplot(data=file, x='Embarked', hue='Survived')
plt.show()

# Box plot of Fare with hue as as Sex
sspicon.boxplot(data=file, x='Fare', y='Sex')
plt.show()