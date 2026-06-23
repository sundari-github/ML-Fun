import pandas as pd
import numpy as np

# Read the file ratings.csv, movies.csv and users.csv from current directory into a dataframe called ratings_df.
ratings_df = pd.read_csv('ratings.csv')
movies_df = pd.read_csv('movie.csv')
users_df = pd.read_csv('user.csv')

# For each dataframe, perform the following analysis:
# Give me the number of rows and columns.
# Give me the column names and data types of each column.
print(f'Number of rows and columns in ratings_df: {ratings_df.shape}')
print(f'Column names in ratings_df: {ratings_df.columns}')
print(f'Data types in ratings_df:\n{ratings_df.dtypes}')
print(f'Number of rows and columns in movies_df: {movies_df.shape}')
print(f'Column names in movies_df: {movies_df.columns}')
print(f'Data types in movies_df:\n{movies_df.dtypes}')
print(f'Number of rows and columns in users_df: {users_df.shape}')
print(f'Column names in users_df: {users_df.columns}')
print(f'Data types in users_df:\n{users_df.dtypes}')
# Give me the first 5 rows of each dataframe.
print(f'First 5 rows of ratings_df:\n{ratings_df.head()}')
print(f'First 5 rows of movies_df:\n{movies_df.head()}')
print(f'First 5 rows of users_df:\n{users_df.head()}')

# Find the number of movies per genre
# There is no genre column. Each of the columns starting from Action to Western are the genres
# If a movie is of a particular genre, the value in the column for that genre will be 1. Otherwise 0.
# Now find the number of movies per genre.
genre_columns = movies_df.columns[3:]
for genre in genre_columns:
    print(f'Number of movies in {genre} genre: {movies_df[movies_df[genre] == 1].shape[0]}')

# Find the top 25 best rated movies using the ratings dataframe with a rating count greater than 100.
# Give me the names of the movies based on movie id from the movies dataframe.
# Common column in the two dataframes is the movie id.
top_25_best_rated_movies = ratings_df.groupby('movie id')['rating'].agg(['mean', 'count']).sort_values(by='mean', ascending=False).head(25)
# I want to get the movie names from the movies dataframe based on the movie id.
top_25_best_rated_movies = top_25_best_rated_movies.merge(movies_df, left_index=True, right_on='movie id', how='left')
print(f'Top 25 best rated movies:\n{top_25_best_rated_movies[['movie title', 'mean']]}')  
# I want to find the relationship between the user.occupation and movie.rating they have given
merged_df = pd.merge(ratings_df, users_df, on='user id', how='left')
merged_df = pd.merge(merged_df, movies_df, on='movie id', how='left')
print(f'Relationship between occupation and movie.rating:\n{merged_df.groupby('occupation')['rating'].agg(['mean', 'count']).sort_values(by='mean', ascending=False)}')

# Find the distinct occupations in the users dataframe.
print(f'Distinct occupations in users_df:\n{users_df["occupation"].unique()}')

# I want to find how many users with 'student ' as the occupation have rated the Children's movies
# Get all the user who are with occupation as 'student'
students = users_df[users_df['occupation'] == 'student']
print(f'Students:\n{students}')
# Get all the rows in ratings_df where user id matches with the user id in students dataframe
students_ratings = ratings_df[ratings_df['user id'].isin(students['user id'])]
print(f'Students ratings:\n{students_ratings}')
# Get all movie id from students_ratings dataframe and find the unique movie ids
student_movie_ids = students_ratings['movie id'].unique()
# Join student_movie_ids with movies dataframe and get the movies that are Childrens movies
# We need to check if the Childrens column is 1 in the movies dataframe for the movie ids in student_movie_ids
children_movies = movies_df[movies_df['movie id'].isin(student_movie_ids) & (movies_df['Childrens'] == 1)]
print(f'Children movies:\n{children_movies}')
# Print the count of Childrens movies reviewed by students
print(f'Count of Childrens movies reviewed by students:\n{len(children_movies)}')



