import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set the display option to show all columns
pd.set_option('display.max_colwidth', None)

# Load the dataset
laptop_data = pd.read_csv('laptop_price.csv')

# Dimension of the dataset
print("Dataset shape:", laptop_data.shape)

# Display column names and any null values in the dataset
print("Column names:", laptop_data.columns)
print("Null values in each column:\n", laptop_data.isnull().sum())

# Realized that Notebook) is showing as a new typename
# Removing all ) and ( from all the data values in the dataset, from all the columns
laptop_data = laptop_data.replace(r"\)", "", regex=True)
laptop_data = laptop_data.replace(r"\(", "", regex=True)

# Find if there are anymore ( or ) in the dataset values
print("Values with ( or ) in them:", laptop_data.values[laptop_data.values == '('].shape[0] + laptop_data.values[laptop_data.values == ')'].shape[0])

# Group the data by 'Company', count the number of rows for each company and
# the minimum and maximum value of Price_euros for each company and display the results

# Aggregation functions provided by pandas:
    # size: Counts the number of items in each group.
    # min: Returns the minimum value in each group.
    # max: Returns the maximum value in each group.
company_summary = laptop_data.groupby('Company').agg(count=('Company', 'size'),
                                                     min_price=('Price_euros', 'min'),
                                                     max_price=('Price_euros', 'max')).reset_index()
print("Company Summary: Number of rows, minimum and maximum price of laptops for each company")
print(company_summary)

# Group the data by 'TypeName', count the number of rows for each type and
# the minimum and maximum value of Price_euros for each type and display the results
type_summary = laptop_data.groupby('TypeName').agg(count=('TypeName', 'size'),
                                                 min_price=('Price_euros', 'min'),
                                                 max_price=('Price_euros', 'max')).reset_index()
print(type_summary)

# print the unique values of Ram column
print("Unique values in Ram column:", laptop_data['Ram'].unique())
# Replace the values in Ram column by removing the 'GB' and converting the values to integers
laptop_data['Ram'] = laptop_data['Ram'].str.replace('GB', '').astype(int)
print("Unique values in Ram column after cleaning:", laptop_data['Ram'].unique())

# Group by Company. Within each company, filter for 'TypeName' as "Gaming" 
# Print the miinimum and maximum Ram values for each company
gaming_ram_summary = laptop_data[laptop_data['TypeName'] == 'Gaming'].groupby('Company').agg(min_ram=('Ram', 'min'),
                                                                            max_ram=('Ram', 'max')).reset_index()
print("Gaming RAM Summary: Minimum and maximum RAM values for each company")
print(gaming_ram_summary)

# Print the number of rows where the Gpu contains "Nvidia GeForce GTX" and the TypeName is "Gaming"
gaming_gpu_count = laptop_data[(laptop_data['Gpu'].str.contains('Nvidia GeForce GTX')) & (laptop_data['TypeName'] == 'Gaming')].shape[0]
print("Number of gaming laptops with Nvidia GeForce GTX GPU:", gaming_gpu_count)

# Group by company. Within each company, filter for 'TypeName' as "Gaming" and Gpu contains "Nvidia GeForce GTX"
# Print the minimum and maximum Price_euros values for each company
gaming_gpu_price_summary = laptop_data[(laptop_data['TypeName'] == 'Gaming') & (laptop_data['Gpu'].str.contains('Nvidia GeForce GTX'))].groupby('Company').agg(min_price=('Price_euros', 'min'),
                                                                                                                                                    max_price=('Price_euros', 'max')).reset_index()
print("Gaming GPU Price Summary: Minimum and maximum Price_euros values for each company")
print(gaming_gpu_price_summary)

# Print the unique price of the Weight column
print("Unique values in Weight column:", laptop_data['Weight'].unique())

# Replace the 'kg' in the Weight column and convert the values to float
laptop_data['Weight'] = laptop_data['Weight'].str.replace('kg', '').astype(float)

# Filter the Typename as "Ultrabook", Group by Company and print the minimum and maximum weight for each company
ultrabook_weight_summary = laptop_data[laptop_data['TypeName'] == 'Ultrabook'].groupby('Company').agg(min_weight=('Weight', 'min'), max_weight=('Weight', 'max')).reset_index()
print("Ultrabook Weight Summary: Minimum and maximum weight values for each company")
print(ultrabook_weight_summary)

# print unique values of OpSys and Inches column
print("Unique values in OpSys column:", laptop_data['OpSys'].unique())
print("Unique values in Inches column:", laptop_data['Inches'].unique())

# Filter OpSys contains "Windows" and Group by Company, print the count of rows for each company 
# where the Inches is <= 14
windows_laptops_summary = laptop_data[(laptop_data['OpSys'].str.contains('Windows')) & (laptop_data['Inches'] <= 14)].groupby('Company').agg(count=('Company', 'size')).reset_index()
print("Windows Laptops Summary: Count of rows for each company where the Inches is <= 14")
print(windows_laptops_summary)

# Filter for OpSys column contains Chrome or Linux, Group by company and print the count of rows for each company
chrome_linux_summary = laptop_data[(laptop_data['OpSys'].str.contains('Chrome')) | (laptop_data['OpSys'].str.contains('Linux'))].groupby('Company').agg(count=('Company', 'size')).reset_index()
print("Chrome Linux Summary: Count of rows for each company where the OpSys contains Chrome or Linux")
print(chrome_linux_summary)

# Need to extract the pattern from ScreenResolution column
# Extract the resolution values from the ScreenResolution column with pattern <nnnn>x<nnnn> or <nnnn>x<nnn>
laptop_data['Resolution'] = laptop_data['ScreenResolution'].str.extract(r'(\d{4}x\d{3,4})')
print("Resolution values:", laptop_data['Resolution'].unique())
laptop_data['Resolution_x'] = laptop_data['Resolution'].str.split('x').str[0].astype(int)
laptop_data['Resolution_y'] = laptop_data['Resolution'].str.split('x').str[1].astype(int)

# Group by company and print those rows where Resolution_x >= 1600 and Resolution_y >= 900
# Also print the percentage of those rows with respect to the total number of rows for each company
resolution_summary = laptop_data[(laptop_data['Resolution_x'] >= 1600) & (laptop_data['Resolution_y'] >= 900)].groupby('Company').agg(count=('Company', 'size')).reset_index()
resolution_summary['percentage'] = (resolution_summary['count'] / laptop_data.shape[0]) * 100
print("Resolution Summary: Count of rows for each company where the Resolution_x >= 1600 and Resolution_y >= 900")
print(resolution_summary)   

# Print unique values of CPU column
print("Unique values in Cpu column:", laptop_data['Cpu'].unique())

# Extract the first word from the Cpu column and store it in a new column Cpu_brand
# Get the last word from the Cpu column and store it in a new column Cpu_speed  
laptop_data['Cpu_brand'] = laptop_data['Cpu'].str.split(' ').str[0]
laptop_data['Cpu_speed_tmp'] = laptop_data['Cpu'].str.split(' ').str[-1]
laptop_data['Cpu_speed'] = laptop_data['Cpu_speed_tmp'].apply(lambda x: x.replace('GHz', '')).astype(float)
laptop_data.drop(columns=['Cpu_speed_tmp'], inplace=True)
print("Unique values in Cpu_brand column:", laptop_data['Cpu_brand'].unique())
print("Unique values in Cpu_speed column:", laptop_data['Cpu_speed'].unique())

# Filter for Cpu_brand containing "AMD" or "Intel" and TypeName as "Notebook"
# Print Cpu_brand and unique Cpu_speed values
notebook_cpu_summary = laptop_data[(laptop_data['Cpu_brand'].str.contains('AMD')) | (laptop_data['Cpu_brand'].str.contains('Intel')) & (laptop_data['TypeName'] == 'Notebook')].groupby('Cpu_brand').agg(unique_cpu_speed=('Cpu_speed', 'unique')).reset_index()
print("Notebook CPU Summary: Unique Cpu_speed values for each company where the Cpu_brand contains AMD or Intel and TypeName is Notebook")
print(notebook_cpu_summary)

# Unique values for Memory column
print("Unique values in Memory column:", laptop_data['Memory'].unique())

# Filter for Company = "Apple", Print the unique values of Memory Column
apple_memory_summary = laptop_data[laptop_data['Company'] == 'Apple'].groupby('Company').agg(unique_memory=('Memory', 'unique')).reset_index()
print("Apple Memory Summary: Unique Memory values for Apple company")
print(apple_memory_summary)