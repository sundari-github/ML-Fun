import pandas as pd
import numpy as np
import re

# Read from file Random Email Dataset.csv into a dataframe called email_df.
email_df = pd.read_csv('Random Email Dataset.csv')
# Give me the number of rows and columns in the dataframe.
# Give me the column names and data types of each column.
print(f'Number of rows and columns in email_df: {email_df.shape}')
print(f'Column names in email_df: {email_df.columns}')
print(f'Data types in email_df: {email_df.dtypes}')
# Give me the first 5 rows of the dataframe.
print(f'First 5 rows of email_df: {email_df.head()}')
# Give me the last 5 rows of the dataframe.
print(f'Last 5 rows of email_df: {email_df.tail()}')
# Display all the emails in the dataframe.
print(f'Emails in email_df: {email_df["Email Address"]}')
# Display all the emails in the dataframe that are valid emails.
valid_emails = email_df[email_df["Email Address"].str.match(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$')]
print(f'Valid emails in email_df: {valid_emails}')
# Email IDs ending with gamail.com
gmail_emails = email_df[email_df["Email Address"].str.endswith("@gamail.com")]
print(f'Gmail emails in email_df: {gmail_emails}')
# Email IDs ending with yahooo.com
yahoo_emails = email_df[email_df["Email Address"].str.endswith("@yahooo.com")]
print(f'Yahoo emails in email_df: {yahoo_emails}')
# Number of entries that are not email IDs
not_email_ids = email_df[~email_df["Email Address"].str.match(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$')]
print(f'Number of entries that are not email IDs: {len(not_email_ids)}')
# Number of entries that have the pattern asd in them
asd_entries = email_df[email_df["Email Address"].str.contains("asd")]
print(f'Number of entries that have the pattern asd in them: {len(asd_entries)}')
# Number of entries that start with k
k_entries = email_df[email_df["Email Address"].str.startswith("k")]
print(f'Number of entries that start with k: {len(k_entries)}')