from ydata_profiling import ProfileReport
import pandas as pd

# Read from csv file
file = pd.read_csv("match_data.csv")

# Generate the profile report
profile = ProfileReport(file, title="Pandas Profiling Report", explorative=True)
profile.to_file("match_data_profile.html")

print("Profile report generated successfully")
