import pandas as pd

ratings = pd.read_csv("data/rating.csv")

# Convert timestamp to readable date
ratings['date'] = pd.to_datetime(ratings['timestamp'], unit='s')

# Get min and max date
print("Start Date:", ratings['date'].min())
print("End Date:", ratings['date'].max())