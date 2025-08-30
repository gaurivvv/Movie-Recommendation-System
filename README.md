# 🎬 Movie Recommendation System

A machine learning project that recommends movies to users based on their past ratings using **Collaborative Filtering**.

---

## 📌 Objective
The goal of this project is to build a **Movie Recommendation System** that suggests movies a user is likely to enjoy, based on their historical ratings and preferences.

---

## 📊 Dataset
- **MovieLens Dataset** ([link](https://grouplens.org/datasets/movielens/))
- Contains:
  - `movies.csv` → movieId, title, genres  
  - `ratings.csv` → userId, movieId, rating, timestamp  

For this project, we used the **MovieLens 100K** dataset.

---

## 🧠 Algorithm
We implemented two approaches:

1. **User-User Collaborative Filtering**  
   - Finds similar users using **cosine similarity**.  
   - Recommends movies liked by similar users.  

2. **Model-based Collaborative Filtering (SVD)**  
   - Uses **Singular Value Decomposition (SVD)** from the Surprise library.  
   - Learns latent features of users and movies for better predictions.  

---

## ⚙️ Project Structure
