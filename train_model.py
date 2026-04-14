import pandas as pd
import pickle
from sklearn.neighbors import KNeighborsRegressor

print("⏳ Training model...")

# Load data
ratings = pd.read_csv("data/rating.csv")
movies = pd.read_csv("data/movie.csv")

data = pd.merge(ratings, movies, on="movieId")

# Features
X = data[['userId', 'movieId']]
y = data['rating']

# Train model
model = KNeighborsRegressor(n_neighbors=5)
model.fit(X, y)

# Save model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model saved as model.pkl")