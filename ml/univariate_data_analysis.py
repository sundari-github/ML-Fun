import numpy as np
import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns

# Read data from the file Melbourne_housing_FULL.csv
data = pd.read_csv('Melbourne_housing_FULL.csv', low_memory=False)

# Get the number of rows and columns in the dataframe
print(f'Number of rows and columns in data: {data.shape}')

# Get the column names and data types of each column
print('\nColumn names in data:')
print(data.columns.tolist())
print('\nData types in data:')
print(data.dtypes)

# Get the first 5 rows of the dataframe
print('\nFirst 5 rows of data:')
print(data.head())

# Univariate Analysis - For one of the columns, say Price
price_data = data['Price']

# Remove empty values 
price_data = price_data.dropna()

# Construct a histogram 
# bins is the number of bars
# x-axis is the price range
# y-axis is the frequency
plt.hist(price_data, bins = 50) 
plt.xlabel('Price')
plt.ticklabel_format(style='plain', axis='x')
plt.ylabel('Frequency')
plt.title('Price Distribution: Matplotlib Histogram')
plt.show()

# Using seaborn to plot the histogram
# kde = True adds a kernel density estimate
sns.displot(price_data, bins = 50, kde = True)
plt.xlabel('Price')
plt.ticklabel_format(style='plain', axis='x')
plt.ylabel('Frequency')
plt.title('Price Distribution: Seaborn Displot')
plt.show()

# Violin plot
sns.violinplot(x=price_data)
plt.xlabel('Price')
plt.ticklabel_format(style='plain', axis='x')
plt.title('Price Distribution: Seaborn Violinplot')
plt.yticks([])
plt.ylabel('')
plt.show()

# Multivariate Analysis

# Remove empty values 
data = data.dropna()

# Plots every variable against every other variable
# Diagonal plots are histograms
# Off-diagonal plots are scatter plots
# sns.pairplot(data)
# plt.show()

# Scatterplot with regression line
sns.scatterplot(x='Price', y='Distance', data=data)
plt.show()

# Correlation matrix
# value > 0.7 is strong positive correlation
# value between 0.4 and 0.7 is moderate positive correlation
# value between 0.2 and 0.4 is weak positive correlation
# value between -0.2 and 0.2 is no correlation
# value between -0.4 and -0.2 is weak negative correlation
# value between -0.7 and -0.4 is moderate negative correlation
# value < -0.7 is strong negative correlation
correlation_matrix = data.corr(numeric_only=True)
pd.set_option('display.max_columns', None)
print(correlation_matrix)

# Heatmap - Visual representation of the same correlation matrix
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm')
plt.show()