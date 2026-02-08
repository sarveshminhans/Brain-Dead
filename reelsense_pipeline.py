"""
ReelSense Movie Recommendation System
A comprehensive hybrid recommendation system with explainability
"""

import pandas as pd
import numpy as np
from datetime import datetime
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# For matrix factorization
from sklearn.decomposition import NMF
from scipy.sparse import csr_matrix

# For similarity computations
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

# For evaluation
from sklearn.metrics import mean_squared_error, mean_absolute_error
import math

class ReelSenseRecommender:
    """
    Hybrid Movie Recommendation System
    """
    
    def __init__(self, data_path='ml-latest-small/'):
        self.data_path = data_path
        self.ratings = None
        self.movies = None
        self.tags = None
        self.links = None
        
        # Processed data
        self.train_ratings = None
        self.test_ratings = None
        self.user_item_matrix = None
        
        # Models
        self.svd_model = None
        self.user_similarity = None
        self.item_similarity = None
        self.content_similarity = None
        
        # Metadata
        self.movie_genres = {}
        self.movie_tags = {}
        self.movie_popularity = {}
        
    def load_data(self):
        """Load all data files"""
        print("Loading data...")
        self.ratings = pd.read_csv(f'{self.data_path}ratings.csv')
        self.movies = pd.read_csv(f'{self.data_path}movies.csv')
        self.tags = pd.read_csv(f'{self.data_path}tags.csv')
        self.links = pd.read_csv(f'{self.data_path}links.csv')
        
        # Convert timestamp to datetime
        self.ratings['datetime'] = pd.to_datetime(self.ratings['timestamp'], unit='s')
        if 'timestamp' in self.tags.columns:
            self.tags['datetime'] = pd.to_datetime(self.tags['timestamp'], unit='s')
        
        print(f"Loaded {len(self.ratings)} ratings from {self.ratings['userId'].nunique()} users")
        print(f"on {self.ratings['movieId'].nunique()} movies")
        
    def preprocess_data(self):
        """Clean and preprocess the data"""
        print("\nPreprocessing data...")
        
        # Clean tags - lowercase and strip
        if len(self.tags) > 0:
            self.tags['tag'] = self.tags['tag'].str.lower().str.strip()
        
        # Process genres
        for _, row in self.movies.iterrows():
            self.movie_genres[row['movieId']] = row['genres'].split('|') if pd.notna(row['genres']) else []
        
        # Process tags - aggregate per movie
        if len(self.tags) > 0:
            tag_groups = self.tags.groupby('movieId')['tag'].apply(list).to_dict()
            self.movie_tags = tag_groups
        
        # Calculate popularity (number of ratings)
        movie_rating_counts = self.ratings.groupby('movieId').size()
        self.movie_popularity = movie_rating_counts.to_dict()
        
        print("Preprocessing complete")
        
    def create_train_test_split(self, n_last=1):
        """
        Time-based leave-last-N split per user
        """
        print(f"\nCreating train-test split (leave-last-{n_last})...")
        
        # Sort by userId and timestamp
        self.ratings = self.ratings.sort_values(['userId', 'timestamp'])
        
        test_indices = []
        for user_id in self.ratings['userId'].unique():
            user_ratings = self.ratings[self.ratings['userId'] == user_id]
            # Take last n_last ratings for test
            test_indices.extend(user_ratings.tail(n_last).index.tolist())
        
        self.test_ratings = self.ratings.loc[test_indices]
        self.train_ratings = self.ratings.drop(test_indices)
        
        print(f"Train set: {len(self.train_ratings)} ratings")
        print(f"Test set: {len(self.test_ratings)} ratings")
        
    def build_user_item_matrix(self):
        """Build user-item interaction matrix"""
        print("\nBuilding user-item matrix...")
        
        self.user_item_matrix = self.train_ratings.pivot_table(
            index='userId', 
            columns='movieId', 
            values='rating'
        ).fillna(0)
        
        print(f"Matrix shape: {self.user_item_matrix.shape}")
        
    def train_collaborative_filtering(self):
        """Train user-user and item-item collaborative filtering"""
        print("\nTraining collaborative filtering models...")
        
        # User-User similarity
        user_matrix = self.user_item_matrix.values
        self.user_similarity = cosine_similarity(user_matrix)
        
        # Item-Item similarity
        item_matrix = self.user_item_matrix.T.values
        self.item_similarity = cosine_similarity(item_matrix)
        
        print("CF models trained")
        
    def train_matrix_factorization(self):
        """Train NMF model for matrix factorization"""
        print("\nTraining Matrix Factorization (NMF)...")
        
        # Create sparse matrix
        user_ids = self.user_item_matrix.index.tolist()
        movie_ids = self.user_item_matrix.columns.tolist()
        
        # Train NMF
        self.nmf_model = NMF(n_components=50, init='random', random_state=42, max_iter=200)
        self.user_features = self.nmf_model.fit_transform(self.user_item_matrix.values)
        self.movie_features = self.nmf_model.components_.T
        
        # Store mappings
        self.user_id_to_idx = {user_id: idx for idx, user_id in enumerate(user_ids)}
        self.movie_id_to_idx = {movie_id: idx for idx, movie_id in enumerate(movie_ids)}
        
        print("NMF model trained")

        
    def build_content_features(self):
        """Build content-based features using genres and tags"""
        print("\nBuilding content features...")
        
        # Create feature strings for each movie
        movie_features = {}
        for movie_id in self.movies['movieId']:
            features = []
            
            # Add genres
            if movie_id in self.movie_genres:
                features.extend(self.movie_genres[movie_id])
            
            # Add tags
            if movie_id in self.movie_tags:
                features.extend(self.movie_tags[movie_id])
            
            movie_features[movie_id] = ' '.join(features)
        
        # Create TF-IDF matrix
        movie_ids = list(movie_features.keys())
        feature_strings = [movie_features[mid] for mid in movie_ids]
        
        if any(feature_strings):  # Check if there are any features
            tfidf = TfidfVectorizer(max_features=500)
            tfidf_matrix = tfidf.fit_transform(feature_strings)
            self.content_similarity = cosine_similarity(tfidf_matrix)
            self.content_movie_ids = movie_ids
        else:
            self.content_similarity = None
            
        print("Content features built")
        
    def get_popularity_recommendations(self, k=10):
        """Get top-K most popular movies"""
        popular_movies = sorted(
            self.movie_popularity.items(), 
            key=lambda x: x[1], 
            reverse=True
        )[:k]
        return [movie_id for movie_id, _ in popular_movies]
    
    def get_user_based_cf_recommendations(self, user_id, k=10, n_neighbors=20):
        """Get recommendations using User-User CF"""
        if user_id not in self.user_item_matrix.index:
            return []
        
        user_idx = self.user_item_matrix.index.get_loc(user_id)
        user_similarities = self.user_similarity[user_idx]
        
        # Get top similar users
        similar_users_idx = np.argsort(user_similarities)[-n_neighbors-1:-1][::-1]
        
        # Get movies rated by similar users
        candidate_movies = set()
        for similar_idx in similar_users_idx:
            similar_user_id = self.user_item_matrix.index[similar_idx]
            rated_movies = self.user_item_matrix.loc[similar_user_id]
            candidate_movies.update(rated_movies[rated_movies > 0].index.tolist())
        
        # Remove movies already rated by user
        user_rated = self.user_item_matrix.loc[user_id]
        candidate_movies -= set(user_rated[user_rated > 0].index.tolist())
        
        # Score candidates
        movie_scores = {}
        for movie_id in candidate_movies:
            if movie_id not in self.user_item_matrix.columns:
                continue
            movie_idx = self.user_item_matrix.columns.get_loc(movie_id)
            
            weighted_sum = 0
            similarity_sum = 0
            for similar_idx in similar_users_idx:
                similar_user_id = self.user_item_matrix.index[similar_idx]
                rating = self.user_item_matrix.iloc[similar_idx, movie_idx]
                if rating > 0:
                    weighted_sum += user_similarities[similar_idx] * rating
                    similarity_sum += abs(user_similarities[similar_idx])
            
            if similarity_sum > 0:
                movie_scores[movie_id] = weighted_sum / similarity_sum
        
        # Return top-K
        top_movies = sorted(movie_scores.items(), key=lambda x: x[1], reverse=True)[:k]
        return [movie_id for movie_id, _ in top_movies]
    
    def get_item_based_cf_recommendations(self, user_id, k=10):
        """Get recommendations using Item-Item CF"""
        if user_id not in self.user_item_matrix.index:
            return []
        
        user_rated = self.user_item_matrix.loc[user_id]
        rated_movies = user_rated[user_rated > 0]
        
        # Score all unrated movies
        movie_scores = defaultdict(float)
        for rated_movie_id, rating in rated_movies.items():
            if rated_movie_id not in self.user_item_matrix.columns:
                continue
            movie_idx = self.user_item_matrix.columns.get_loc(rated_movie_id)
            
            # Get similar items
            similarities = self.item_similarity[movie_idx]
            
            for i, candidate_movie_id in enumerate(self.user_item_matrix.columns):
                if candidate_movie_id not in rated_movies.index:
                    movie_scores[candidate_movie_id] += similarities[i] * rating
        
        # Return top-K
        top_movies = sorted(movie_scores.items(), key=lambda x: x[1], reverse=True)[:k]
        return [movie_id for movie_id, _ in top_movies]
    
    def get_svd_recommendations(self, user_id, k=10):
        """Get recommendations using NMF"""
        # Get all movies not rated by user
        if user_id not in self.user_item_matrix.index:
            return []
        
        user_rated = self.user_item_matrix.loc[user_id]
        all_movies = set(self.movie_id_to_idx.keys())
        unrated_movies = all_movies - set(user_rated[user_rated > 0].index.tolist())
        
        # Predict ratings
        user_idx = self.user_id_to_idx[user_id]
        predictions = []
        
        for movie_id in unrated_movies:
            if movie_id in self.movie_id_to_idx:
                movie_idx = self.movie_id_to_idx[movie_id]
                pred_rating = np.dot(self.user_features[user_idx], self.movie_features[movie_idx])
                predictions.append((movie_id, pred_rating))
        
        # Return top-K
        predictions.sort(key=lambda x: x[1], reverse=True)
        return [movie_id for movie_id, _ in predictions[:k]]
    
    def get_hybrid_recommendations(self, user_id, k=10, weights=None):
        """
        Get hybrid recommendations combining multiple approaches
        """
        if weights is None:
            weights = {
                'user_cf': 0.25,
                'item_cf': 0.25,
                'svd': 0.35,
                'content': 0.15
            }
        
        # Get recommendations from each method
        user_cf_recs = self.get_user_based_cf_recommendations(user_id, k=k*2)
        item_cf_recs = self.get_item_based_cf_recommendations(user_id, k=k*2)
        svd_recs = self.get_svd_recommendations(user_id, k=k*2)
        
        # Combine scores
        movie_scores = defaultdict(float)
        
        # User CF scores
        for i, movie_id in enumerate(user_cf_recs):
            score = (len(user_cf_recs) - i) / len(user_cf_recs)
            movie_scores[movie_id] += weights['user_cf'] * score
        
        # Item CF scores
        for i, movie_id in enumerate(item_cf_recs):
            score = (len(item_cf_recs) - i) / len(item_cf_recs)
            movie_scores[movie_id] += weights['item_cf'] * score
        
        # SVD scores
        for i, movie_id in enumerate(svd_recs):
            score = (len(svd_recs) - i) / len(svd_recs)
            movie_scores[movie_id] += weights['svd'] * score
        
        # Content-based boost (if similar to highly-rated movies)
        if self.content_similarity is not None:
            user_rated = self.user_item_matrix.loc[user_id] if user_id in self.user_item_matrix.index else pd.Series()
            high_rated = user_rated[user_rated >= 4.0].index.tolist()
            
            for candidate_movie in movie_scores.keys():
                if candidate_movie in self.content_movie_ids:
                    candidate_idx = self.content_movie_ids.index(candidate_movie)
                    content_score = 0
                    for high_rated_movie in high_rated:
                        if high_rated_movie in self.content_movie_ids:
                            high_rated_idx = self.content_movie_ids.index(high_rated_movie)
                            content_score += self.content_similarity[candidate_idx][high_rated_idx]
                    
                    if len(high_rated) > 0:
                        movie_scores[candidate_movie] += weights['content'] * (content_score / len(high_rated))
        
        # Return top-K
        top_movies = sorted(movie_scores.items(), key=lambda x: x[1], reverse=True)[:k]
        return [movie_id for movie_id, _ in top_movies]
    
    def generate_explanation(self, user_id, movie_id, method='hybrid'):
        """
        Generate natural language explanation for a recommendation
        """
        explanations = []
        
        # Get user's highly rated movies
        if user_id in self.user_item_matrix.index:
            user_rated = self.user_item_matrix.loc[user_id]
            high_rated = user_rated[user_rated >= 4.0]
            
            # Genre-based explanation
            if movie_id in self.movie_genres:
                movie_genres = set(self.movie_genres[movie_id])
                similar_genres_movies = []
                
                for rated_movie in high_rated.index[:5]:
                    if rated_movie in self.movie_genres:
                        rated_genres = set(self.movie_genres[rated_movie])
                        overlap = movie_genres & rated_genres
                        if overlap:
                            movie_title = self.movies[self.movies['movieId'] == rated_movie]['title'].values[0]
                            similar_genres_movies.append((movie_title, list(overlap)))
                
                if similar_genres_movies:
                    movie_title = similar_genres_movies[0][0]
                    genres = ', '.join(similar_genres_movies[0][1])
                    explanations.append(
                        f"Because you enjoyed '{movie_title}' which shares the {genres} genre(s)"
                    )
            
            # Tag-based explanation
            if movie_id in self.movie_tags and len(self.movie_tags[movie_id]) > 0:
                movie_tags = set(self.movie_tags[movie_id])
                similar_tags_movies = []
                
                for rated_movie in high_rated.index[:5]:
                    if rated_movie in self.movie_tags:
                        rated_tags = set(self.movie_tags[rated_movie])
                        overlap = movie_tags & rated_tags
                        if overlap and len(overlap) > 0:
                            movie_title = self.movies[self.movies['movieId'] == rated_movie]['title'].values[0]
                            similar_tags_movies.append((movie_title, list(overlap)[:2]))
                
                if similar_tags_movies:
                    movie_title = similar_tags_movies[0][0]
                    tags = ', '.join(similar_tags_movies[0][1])
                    explanations.append(
                        f"Similar tags to '{movie_title}': {tags}"
                    )
        
        # Popularity explanation
        if movie_id in self.movie_popularity:
            popularity = self.movie_popularity[movie_id]
            if popularity > 100:
                explanations.append(f"Popular among users ({popularity} ratings)")
        
        # Default explanation
        if not explanations:
            explanations.append("Based on your viewing preferences and similar users")
        
        return " | ".join(explanations)
    
    def train_all_models(self):
        """Train all recommendation models"""
        self.build_user_item_matrix()
        self.train_collaborative_filtering()
        self.train_matrix_factorization()
        self.build_content_features()
        
    def evaluate_rating_prediction(self):
        """Evaluate RMSE and MAE for rating prediction"""
        print("\n=== Rating Prediction Evaluation ===")
        
        predictions = []
        actuals = []
        
        for _, row in self.test_ratings.iterrows():
            user_id = row['userId']
            movie_id = row['movieId']
            actual_rating = row['rating']
            
            # Skip if user or movie not in training set
            if user_id not in self.user_id_to_idx or movie_id not in self.movie_id_to_idx:
                continue
            
            user_idx = self.user_id_to_idx[user_id]
            movie_idx = self.movie_id_to_idx[movie_id]
            pred_rating = np.dot(self.user_features[user_idx], self.movie_features[movie_idx])
            
            # Clip predictions to valid range
            pred_rating = np.clip(pred_rating, 0.5, 5.0)
            
            predictions.append(pred_rating)
            actuals.append(actual_rating)
        
        rmse = math.sqrt(mean_squared_error(actuals, predictions))
        mae = mean_absolute_error(actuals, predictions)
        
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE: {mae:.4f}")
        
        return {'rmse': rmse, 'mae': mae}
    
    def evaluate_ranking_metrics(self, k=10, sample_users=None):
        """
        Evaluate ranking metrics: Precision@K, Recall@K, NDCG@K, MAP@K
        """
        print(f"\n=== Ranking Evaluation @K={k} ===")
        
        if sample_users is None:
            sample_users = self.test_ratings['userId'].unique()[:100]
        
        precision_scores = []
        recall_scores = []
        ndcg_scores = []
        ap_scores = []
        
        for user_id in sample_users:
            # Get test items for this user
            user_test = self.test_ratings[self.test_ratings['userId'] == user_id]
            relevant_items = set(user_test[user_test['rating'] >= 4.0]['movieId'])
            
            if len(relevant_items) == 0:
                continue
            
            # Get recommendations
            recommendations = self.get_hybrid_recommendations(user_id, k=k)
            
            # Precision@K
            hits = len(set(recommendations) & relevant_items)
            precision = hits / k if k > 0 else 0
            precision_scores.append(precision)
            
            # Recall@K
            recall = hits / len(relevant_items) if len(relevant_items) > 0 else 0
            recall_scores.append(recall)
            
            # NDCG@K
            dcg = 0
            idcg = sum([1 / math.log2(i + 2) for i in range(min(len(relevant_items), k))])
            for i, movie_id in enumerate(recommendations):
                if movie_id in relevant_items:
                    dcg += 1 / math.log2(i + 2)
            ndcg = dcg / idcg if idcg > 0 else 0
            ndcg_scores.append(ndcg)
            
            # Average Precision
            num_hits = 0
            sum_precisions = 0
            for i, movie_id in enumerate(recommendations):
                if movie_id in relevant_items:
                    num_hits += 1
                    sum_precisions += num_hits / (i + 1)
            ap = sum_precisions / len(relevant_items) if len(relevant_items) > 0 else 0
            ap_scores.append(ap)
        
        results = {
            'precision': np.mean(precision_scores),
            'recall': np.mean(recall_scores),
            'ndcg': np.mean(ndcg_scores),
            'map': np.mean(ap_scores)
        }
        
        print(f"Precision@{k}: {results['precision']:.4f}")
        print(f"Recall@{k}: {results['recall']:.4f}")
        print(f"NDCG@{k}: {results['ndcg']:.4f}")
        print(f"MAP@{k}: {results['map']:.4f}")
        
        return results
    
    def evaluate_diversity_metrics(self, k=10, sample_users=None):
        """
        Evaluate diversity and novelty metrics
        """
        print(f"\n=== Diversity & Novelty Evaluation ===")
        
        if sample_users is None:
            sample_users = self.test_ratings['userId'].unique()[:100]
        
        # Catalog Coverage
        all_recommended = set()
        for user_id in sample_users:
            recommendations = self.get_hybrid_recommendations(user_id, k=k)
            all_recommended.update(recommendations)
        
        catalog_coverage = len(all_recommended) / len(self.movies)
        
        # Intra-List Diversity
        diversity_scores = []
        for user_id in sample_users:
            recommendations = self.get_hybrid_recommendations(user_id, k=k)
            
            if len(recommendations) < 2:
                continue
            
            # Calculate average pairwise dissimilarity based on genres
            dissimilarities = []
            for i in range(len(recommendations)):
                for j in range(i+1, len(recommendations)):
                    movie_i = recommendations[i]
                    movie_j = recommendations[j]
                    
                    genres_i = set(self.movie_genres.get(movie_i, []))
                    genres_j = set(self.movie_genres.get(movie_j, []))
                    
                    # Jaccard dissimilarity
                    union = genres_i | genres_j
                    intersection = genres_i & genres_j
                    dissim = 1 - (len(intersection) / len(union)) if len(union) > 0 else 1
                    dissimilarities.append(dissim)
            
            if dissimilarities:
                diversity_scores.append(np.mean(dissimilarities))
        
        intra_list_diversity = np.mean(diversity_scores) if diversity_scores else 0
        
        # Novelty (average popularity rank of recommendations)
        novelty_scores = []
        sorted_movies = sorted(self.movie_popularity.items(), key=lambda x: x[1], reverse=True)
        movie_rank = {movie_id: rank for rank, (movie_id, _) in enumerate(sorted_movies)}
        
        for user_id in sample_users:
            recommendations = self.get_hybrid_recommendations(user_id, k=k)
            ranks = [movie_rank.get(movie_id, len(movie_rank)) for movie_id in recommendations]
            novelty_scores.append(np.mean(ranks))
        
        avg_novelty_rank = np.mean(novelty_scores) if novelty_scores else 0
        novelty_score = avg_novelty_rank / len(movie_rank)  # Normalize
        
        results = {
            'catalog_coverage': catalog_coverage,
            'intra_list_diversity': intra_list_diversity,
            'novelty': novelty_score
        }
        
        print(f"Catalog Coverage: {results['catalog_coverage']:.4f}")
        print(f"Intra-List Diversity: {results['intra_list_diversity']:.4f}")
        print(f"Novelty Score: {results['novelty']:.4f}")
        
        return results


if __name__ == "__main__":
    # Initialize recommender
    recommender = ReelSenseRecommender()
    
    # Load and preprocess data
    recommender.load_data()
    recommender.preprocess_data()
    recommender.create_train_test_split(n_last=1)
    
    # Train all models
    print("\n" + "="*60)
    print("TRAINING ALL MODELS")
    print("="*60)
    recommender.train_all_models()
    
    # Evaluate
    print("\n" + "="*60)
    print("EVALUATION")
    print("="*60)
    
    rating_metrics = recommender.evaluate_rating_prediction()
    ranking_metrics = recommender.evaluate_ranking_metrics(k=10)
    diversity_metrics = recommender.evaluate_diversity_metrics(k=10)
    
    # Example recommendations with explanations
    print("\n" + "="*60)
    print("EXAMPLE RECOMMENDATIONS")
    print("="*60)
    
    sample_user = recommender.test_ratings['userId'].iloc[0]
    recommendations = recommender.get_hybrid_recommendations(sample_user, k=10)
    
    print(f"\nTop 10 recommendations for User {sample_user}:\n")
    for i, movie_id in enumerate(recommendations, 1):
        movie_title = recommender.movies[recommender.movies['movieId'] == movie_id]['title'].values[0]
        explanation = recommender.generate_explanation(sample_user, movie_id)
        print(f"{i}. {movie_title}")
        print(f"   → {explanation}\n")
