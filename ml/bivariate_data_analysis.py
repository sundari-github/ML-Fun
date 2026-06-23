import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
import seaborn as sns

data = pd.read_csv('master.csv')

# Preliminary data analysis
print(f'Number of rows and columns in data: {data.shape}')
print(f'Column names in data: {data.columns.tolist()}')
print(f'Data types in data: {data.dtypes}')
print(f'First 5 rows of data: {data.head()}')
print(f'Describe data:\n{data.describe()}')

# Find missing values in the data column-wise
# Print how many null values are there in each column
print('\nMissing values in data column-wise:')
print(f'{data.isnull().sum()}')

# Remove the rows with missing values
data = data.dropna()
print(f'Number of rows and columns in data after removing missing values: {data.shape}')

### Understanding the data ###

# Create a frequency table of sex and age
frequency_table = pd.crosstab(data['sex'], data['age'])
print(f'Frequency table of sex and age:\n{frequency_table}')

# Find the suicides_no by country and sort descending and plot a bar chart
suicides_by_country = data.groupby('country')['suicides_no'].sum().sort_values(ascending=False)
plt.figure(figsize=(12, 6))
sns.barplot(x=suicides_by_country.head(10).index, y=suicides_by_country.tail(10).values)
plt.title('Suicides by Country')
plt.xlabel('Country')
plt.ylabel('Number of Suicides')
plt.xticks(rotation=90)
plt.show()

# Find the year with the highest number of suicides and plot a histogram
year_with_highest_suicides = data.groupby('year')['suicides_no'].sum().sort_values(ascending=False)
plt.figure(figsize=(12, 6))
sns.barplot(x=year_with_highest_suicides.head(10).index, y=year_with_highest_suicides.head(10).values)
plt.title('Year with the Highest Number of Suicides')
plt.xlabel('Year')
plt.ylabel('Number of Suicides')
plt.xticks(rotation=90)
plt.show()

# Find the age group with the highest number of suicides and plot a histogram
age_group_with_highest_suicides = data.groupby('age')['suicides_no'].sum().sort_values(ascending=False)
plt.figure(figsize=(12, 6))
sns.barplot(x=age_group_with_highest_suicides.index, y=age_group_with_highest_suicides.values)
plt.title('Age Group with the Highest Number of Suicides')
plt.xlabel('Age Group')
plt.ylabel('Number of Suicides')
plt.xticks(rotation=90)
plt.show()

# Plot a bar chart of the number of suicides by generation and sex in the age group 35-54 in the country "United States" during the year 2000
age_35_54_us_2000 = data[(data['age'] == '35-54 years') & (data['country'] == 'United States') & (data['year'] == 2000)]
print(f'Number of suicides by generation in the age group 35-54 in the country "United States" during the year 2000:\n{age_35_54_us_2000}')
plt.figure(figsize=(12, 6))
sns.barplot(x=age_35_54_us_2000['generation'], y=age_35_54_us_2000['suicides_no'], hue=age_35_54_us_2000['sex'])
plt.title('Number of Suicides by Generation in the Age Group 35-54 in the Country "United States" During the Year 2000')
plt.xlabel('Generation')
plt.ylabel('Number of Suicides')
plt.xticks(rotation=90)
plt.show()

# heat correlation map to understand the correlation between suicides_no and other fields
# Remove non-numeric columns from the data
numeric_data = data.select_dtypes(include=[np.number])
plt.figure(figsize=(12, 6))
sns.heatmap(numeric_data.corr(), annot=True, cmap='viridis')
plt.title('Correlation Heatmap')
plt.show()

# We find that suicides_no is highly correlated with population
# try drawing a scatter plot and a regression line to visualize the relationship between suicides_no and population
plt.figure(figsize=(12, 6))
sns.regplot(x='population', y='suicides_no', data=data)
plt.title('Scatter Plot of Suicides_no vs Population')
plt.xlabel('Population')
plt.ylabel('Number of Suicides')
plt.show()

# Plot a chart to show the suicides_no by sex and age group
plt.figure(figsize=(12, 6))
sns.barplot(x='sex', y='suicides_no', hue='age', data=data)
plt.title('Number of Suicides by Sex and Age Group')
plt.xlabel('Sex')
plt.ylabel('Number of Suicides')
plt.xticks(rotation=90)
plt.show()  


# Plot a trend chart of suicides_no over years
plt.figure(figsize=(12, 6))
sns.lineplot(x='year', y='suicides_no', data=data)
plt.title('Number of Suicides by Year')
plt.xlabel('Year')
plt.ylabel('Number of Suicides')
plt.xticks(rotation=90)
plt.show()  

