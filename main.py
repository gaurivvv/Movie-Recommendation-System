import pandas as pd
from surprise import Dataset, Reader
from surprise.model_selection import train_test_split
from surprise import SVD
from surprise import accuracy

# -----------------------------
# Step 1: Load Dataset
# -----------------------------
ratings = pd.read_csv('ratings.csv')  # columns: userId, movieId, rating, timestamp
movies = pd.read_csv('movies.csv')    # columns: movieId, title, genres

# -----------------------------
# Step 2: Prepare Surprise Dataset
# -----------------------------
reader = Reader(rating_scale=(0.5, 5.0))
data = Dataset.load_from_df(ratings[['userId', 'movieId', 'rating']], reader)

# Split dataset into training and testing sets
trainset, testset = train_test_split(data, test_size=0.25)

# -----------------------------
# Step 3: Build and Train SVD Model
# -----------------------------
model = SVD()
model.fit(trainset)

# -----------------------------
# Step 4: Evaluate Model
# -----------------------------
predictions = model.test(testset)
rmse = accuracy.rmse(predictions)
print(f"RMSE: {rmse:.4f}\n")

# -----------------------------
# Step 5: Function to Recommend Top N Movies (Filter Already Rated)
# -----------------------------
def get_top_n_recommendations(model, user_id, ratings_df, movies_df, n=5):
    # Movies already rated by the user
    rated_movies = ratings_df[ratings_df['userId'] == user_id]['movieId'].tolist()
    
    # All movie IDs
    movie_ids = movies_df['movieId'].unique()
    
    # Predict ratings only for movies the user hasn't rated
    predictions = []
    for movie_id in movie_ids:
        if movie_id not in rated_movies:
            predictions.append((movie_id, model.predict(user_id, movie_id).est))
    
    # Sort by predicted rating
    predictions.sort(key=lambda x: x[1], reverse=True)
    
    # Take top N
    top_n = predictions[:n]
    
    # Map movie IDs to titles
    top_movies = [(movies_df[movies_df['movieId'] == movie_id]['title'].values[0], rating) 
                  for movie_id, rating in top_n]
    
    return top_movies

# -----------------------------
# Step 6: Interactive Recommendations
# -----------------------------
while True:
    try:
        user_input = input("Enter User ID to get recommendations (or 'exit' to quit): ")
        if user_input.lower() == 'exit':
            print("Exiting...")
            break
        
        user_id = int(user_input)
        top_movies = get_top_n_recommendations(model, user_id, ratings_df=ratings, movies_df=movies, n=5)
        
        print(f"\nTop 5 Movie Recommendations for User {user_id}:")
        for i, (title, rating) in enumerate(top_movies, start=1):
            print(f"{i}. {title} (Predicted Rating: {rating:.2f})")
        print("\n" + "-"*40 + "\n")
    
    except ValueError:
        print("Please enter a valid numeric User ID.")
