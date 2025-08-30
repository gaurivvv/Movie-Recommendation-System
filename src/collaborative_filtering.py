from surprise import SVD, Dataset, Reader
from surprise.model_selection import train_test_split

def svd_recommender(ratings):
    """
    Train an SVD recommender model using Surprise library.
    ratings: DataFrame with columns ['userId', 'movieId', 'rating']
    Returns: trained SVD model
    """
    # Define a Reader to handle rating scale
    reader = Reader(rating_scale=(0.5, 5.0))
    
    # Load dataset from DataFrame
    data = Dataset.load_from_df(ratings[['userId', 'movieId', 'rating']], reader)
    
    # Split into train and test
    trainset, testset = train_test_split(data, test_size=0.2, random_state=42)
    
    # Train SVD model
    model = SVD()
    model.fit(trainset)
    
    return model
