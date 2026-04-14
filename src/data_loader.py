import pandas as pd

def load_data():
    ratings = pd.read_csv("data/rating.csv")
    movies = pd.read_csv("data/movie.csv")
    data = pd.merge(ratings, movies, on="movieId")
    return data, movies