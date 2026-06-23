import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set the color codes for the seaborn library
sns.set_color_codes()

# Read Automobile.csv into a dataframe called auto_df.
auto_df = pd.read_csv('Automobile.csv') 

# Give me the number of rows and columns in the dataframe.
print(f'Number of rows and columns in auto_df: {auto_df.shape}')
# Give me the column names and data types of each column.
print(f'Column names in auto_df: {auto_df.columns}')
print(f'Data types in auto_df: {auto_df.dtypes}')
# Give me the first 5 rows of the dataframe.
print(f'First 5 rows of auto_df: {auto_df.head()}')

# Below plots are primarily for numerical data in the dataframe.

# 1. Histogram (Univariate)
ax = sns.histplot(auto_df['highway_mpg'], kde=True)
ax.set_title('Highway MPG Distribution (Histogram)')
plt.show()

# 2. Jointplot (Bivariate Scatter)
g1 = sns.jointplot(x='horsepower', y='price', data=auto_df)
g1.fig.suptitle('Horsepower vs Price (Jointplot Scatter)')
plt.show()

# 3. Jointplot (Bivariate Hexbin)
g2 = sns.jointplot(x='city_mpg', y='price', data=auto_df, kind='hex')
g2.fig.suptitle('City MPG vs Price (Jointplot Hexbin)')
plt.show()

# 4. Correlation Heatmap (Multivariate)

# Filter the DataFrame for numerical columns only (corr() requires numbers)
numerical_cols = auto_df.select_dtypes(include=[np.number])

# Set the size of the matplotlib canvas (10x8 inches) so the heatmap isn't cramped
plt.figure(figsize=(10, 8))

# Calculate the Pearson correlation matrix and draw the heatmap.
# annot=False hides the exact numerical values inside the boxes (which would be unreadable here)
# cmap='coolwarm_r' sets a reversed color scale: red = negative correlation, blue = positive correlation
ax_heat = sns.heatmap(numerical_cols.corr(), annot=False, cmap='coolwarm_r')

# Set the descriptive title for the chart
ax_heat.set_title('Correlation Heatmap of Numerical Features (Heatmap)')
plt.show()

new_df = pd.DataFrame(auto_df[['highway_mpg', 'city_mpg', 'price']])
print(f'new df head\n{new_df.head()}')

g = sns.PairGrid(new_df) # Row A B C, Column 1 2 3
g.map_diag(sns.histplot) # Chart that needs to be used for the diagonal charts (A1, B2, C3)
g.map_lower(sns.scatterplot) # Chart that needs to be used for the lower charts (B1, C1, C2)
g.map_upper(sns.kdeplot) # Chart that needs to be used for the upper charts (A2, A3, B3)
g.fig.suptitle('Highway MPG, City MPG, Price (PairGrid Scatter/KDE)')
plt.show()

# Below plots are primarily for categorical data in the dataframe.

ax1 = sns.stripplot(x='make', y='price', data=auto_df)
ax1.set_title('Make vs Price (Stripplot)')
plt.show()

ax2 = sns.swarmplot(x='fuel_type', y='horsepower', data=auto_df)
ax2.set_title('Fuel Type vs Horsepower (Swarmplot)')
plt.show()

# 5. Boxplot (Univariate)
# The boxplot shows the distribution of a numerical variable for each category of a categorical variable.
# The box shows the interquartile range (IQR), which is the middle 50% of the data.
# The line inside the box is the median.
# The whiskers extend to 1.5 times the IQR from the box.
# Points outside the whiskers are considered outliers.
ax3 = sns.boxplot(x='number_of_doors', y='price', data=auto_df)
ax3.set_title('Number of Doors vs Price (Boxplot)')
plt.show()

# hue parameter can be used to compare the distribution of a numerical variable for each category of a categorical variable.
ax4 = sns.boxplot(x="number_of_doors", y="price", hue="fuel_type", data=auto_df)
ax4.set_title('Number of Doors vs Price by Fuel Type (Boxplot)')
plt.show()

# 6. Barplot (Bivariate)
# The barplot shows the distribution of a numerical variable for each category of a categorical variable.
# This plots the mean of the numerical variable for each category of a categorical variable.
# The line in the barplot is the confidence interval of the mean.
# At the top of the line, the confidence interval is 0. As we go down the line, the confidence interval increases.
# Line that is equal in length inside and outside the bar represents a 50% confidence interval.
# Line that is longer inside the bar represents a 95% confidence interval.
# Line that is shorter inside the bar represents a 99% confidence interval.
ax5 = sns.barplot(x="body_style", y="price", data=auto_df)
ax5.set_title('Body Style vs Price (Barplot)')
plt.show()

# 7. Countplot (Univariate)
# Countplot plots the count of each category of a categorical variable.
ax6 = sns.countplot(x="drive_wheels", data=auto_df)
ax6.set_title('Drive Wheels Count (Countplot)')
plt.show()

# 8. Pointplot (Bivariate)
# Pointplot plots the count of each category of a categorical variable.
ax7 = sns.pointplot(x="drive_wheels", y="price", data=auto_df)
ax7.set_title('Drive Wheels vs Price (Pointplot)')
plt.show()

ax8 = sns.pointplot(x="drive_wheels", y="price", hue="fuel_type", data=auto_df)
ax8.set_title('Drive Wheels vs Price by Fuel Type (Pointplot)')
plt.show()

# 9. Multi-Panel Categorical Plot (Bivariate)
# Catplot plots the count of each category of a categorical variable.
# col parameter can be used to create separate plots for each category of a categorical variable.
# x and y parameters are the same for all the columns
# In the below example, there will be a column for each body style
# In each column, there will be a point plot of drive_wheels vs price for each fuel_type
# In effect we are creating a view of 4 variables at once
g3 = sns.catplot(x="drive_wheels", y="price", hue="fuel_type", col="body_style", data=auto_df, kind="box")
g3.fig.suptitle('Drive Wheels vs Price by Fuel Type and Body Style (Catplot)')
plt.show()

# 10. Regression Plot (Bivariate)
# lmplot is a function that plots the distribution of a numerical variable for each category of a categorical variable.
# It is a scatter plot with a regression line.
sns.lmplot(x="horsepower", y="price", hue="fuel_type", data=auto_df)
plt.show()