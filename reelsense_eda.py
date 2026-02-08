"""
ReelSense - Exploratory Data Analysis
Comprehensive visualization and analysis of MovieLens dataset
WINDOWS COMPATIBLE VERSION
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
import os
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

class MovieLensEDA:
    """
    Exploratory Data Analysis for MovieLens dataset
    """
    
    def __init__(self, data_path='ml-latest-small/', output_dir='./'):
        self.data_path = data_path
        self.output_dir = output_dir
        self.ratings = None
        self.movies = None
        self.tags = None
        
        # Create output directory if it doesn't exist
        os.makedirs(self.output_dir, exist_ok=True)
        
    def load_data(self):
        """Load all data files"""
        print("Loading data...")
        self.ratings = pd.read_csv(f'{self.data_path}ratings.csv')
        self.movies = pd.read_csv(f'{self.data_path}movies.csv')
        self.tags = pd.read_csv(f'{self.data_path}tags.csv')
        
        # Convert timestamps
        self.ratings['datetime'] = pd.to_datetime(self.ratings['timestamp'], unit='s')
        if 'timestamp' in self.tags.columns:
            self.tags['datetime'] = pd.to_datetime(self.tags['timestamp'], unit='s')
        
        print(f"✓ Loaded {len(self.ratings)} ratings")
        print(f"✓ {self.ratings['userId'].nunique()} unique users")
        print(f"✓ {self.ratings['movieId'].nunique()} unique movies")
        print(f"✓ {len(self.tags)} tags")
        
    def basic_statistics(self):
        """Print basic statistics"""
        print("\n" + "="*60)
        print("BASIC STATISTICS")
        print("="*60)
        
        print(f"\nRatings Statistics:")
        print(self.ratings['rating'].describe())
        
        print(f"\nRating Distribution:")
        print(self.ratings['rating'].value_counts().sort_index())
        
        print(f"\nUser Activity:")
        user_counts = self.ratings.groupby('userId').size()
        print(f"  Mean ratings per user: {user_counts.mean():.2f}")
        print(f"  Median ratings per user: {user_counts.median():.2f}")
        print(f"  Max ratings by a user: {user_counts.max()}")
        
        print(f"\nMovie Popularity:")
        movie_counts = self.ratings.groupby('movieId').size()
        print(f"  Mean ratings per movie: {movie_counts.mean():.2f}")
        print(f"  Median ratings per movie: {movie_counts.median():.2f}")
        print(f"  Max ratings for a movie: {movie_counts.max()}")
        
        # Sparsity
        n_users = self.ratings['userId'].nunique()
        n_movies = self.ratings['movieId'].nunique()
        n_ratings = len(self.ratings)
        sparsity = 1 - (n_ratings / (n_users * n_movies))
        print(f"\nMatrix Sparsity: {sparsity:.4f} ({sparsity*100:.2f}%)")
        
    def plot_rating_distribution(self):
        """Plot distribution of ratings"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Histogram
        self.ratings['rating'].hist(bins=20, ax=axes[0], edgecolor='black', alpha=0.7)
        axes[0].set_xlabel('Rating')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Distribution of Ratings')
        axes[0].grid(alpha=0.3)
        
        # Box plot
        self.ratings.boxplot(column='rating', ax=axes[1])
        axes[1].set_ylabel('Rating')
        axes[1].set_title('Rating Distribution (Box Plot)')
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, 'eda_rating_distribution.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {output_path}")
        plt.close()
        
    def plot_user_activity(self):
        """Plot user activity distribution"""
        user_counts = self.ratings.groupby('userId').size()
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Histogram
        axes[0].hist(user_counts, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
        axes[0].set_xlabel('Number of Ratings')
        axes[0].set_ylabel('Number of Users')
        axes[0].set_title('User Activity Distribution')
        axes[0].grid(alpha=0.3)
        
        # Log scale
        axes[1].hist(user_counts, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
        axes[1].set_xlabel('Number of Ratings')
        axes[1].set_ylabel('Number of Users (log scale)')
        axes[1].set_yscale('log')
        axes[1].set_title('User Activity Distribution (Log Scale)')
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, 'eda_user_activity.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {output_path}")
        plt.close()
        
    def plot_movie_popularity(self):
        """Plot movie popularity (long-tail analysis)"""
        movie_counts = self.ratings.groupby('movieId').size().sort_values(ascending=False)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Top 50 movies
        top_50 = movie_counts.head(50)
        axes[0].bar(range(len(top_50)), top_50.values, color='coral', alpha=0.7)
        axes[0].set_xlabel('Movie Rank')
        axes[0].set_ylabel('Number of Ratings')
        axes[0].set_title('Top 50 Most Rated Movies')
        axes[0].grid(alpha=0.3, axis='y')
        
        # Long tail (log-log plot)
        axes[1].plot(range(len(movie_counts)), movie_counts.values, color='coral', linewidth=2)
        axes[1].set_xlabel('Movie Rank (log scale)')
        axes[1].set_ylabel('Number of Ratings (log scale)')
        axes[1].set_xscale('log')
        axes[1].set_yscale('log')
        axes[1].set_title('Long-Tail Distribution of Movie Ratings')
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, 'eda_movie_popularity.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {output_path}")
        plt.close()
        
    def plot_genre_analysis(self):
        """Analyze and plot genre statistics"""
        # Extract all genres
        all_genres = []
        for genres_str in self.movies['genres'].dropna():
            genres = genres_str.split('|')
            all_genres.extend(genres)
        
        genre_counts = pd.Series(all_genres).value_counts()
        
        # Merge with ratings
        movie_genre_map = {}
        for _, row in self.movies.iterrows():
            if pd.notna(row['genres']):
                genres = row['genres'].split('|')
                for genre in genres:
                    if genre not in movie_genre_map:
                        movie_genre_map[genre] = []
                    movie_genre_map[genre].append(row['movieId'])
        
        # Calculate average rating per genre
        genre_avg_ratings = {}
        for genre, movie_ids in movie_genre_map.items():
            genre_ratings = self.ratings[self.ratings['movieId'].isin(movie_ids)]['rating']
            genre_avg_ratings[genre] = genre_ratings.mean()
        
        # Plot
        fig, axes = plt.subplots(2, 1, figsize=(12, 10))
        
        # Genre frequency
        top_genres = genre_counts.head(15)
        axes[0].barh(range(len(top_genres)), top_genres.values, color='teal', alpha=0.7)
        axes[0].set_yticks(range(len(top_genres)))
        axes[0].set_yticklabels(top_genres.index)
        axes[0].set_xlabel('Number of Movies')
        axes[0].set_title('Top 15 Genres by Number of Movies')
        axes[0].grid(alpha=0.3, axis='x')
        
        # Average rating per genre
        genre_ratings_df = pd.DataFrame({
            'genre': list(genre_avg_ratings.keys()),
            'avg_rating': list(genre_avg_ratings.values())
        }).sort_values('avg_rating', ascending=False).head(15)
        
        axes[1].barh(range(len(genre_ratings_df)), genre_ratings_df['avg_rating'], 
                     color='darkgreen', alpha=0.7)
        axes[1].set_yticks(range(len(genre_ratings_df)))
        axes[1].set_yticklabels(genre_ratings_df['genre'])
        axes[1].set_xlabel('Average Rating')
        axes[1].set_title('Top 15 Genres by Average Rating')
        axes[1].grid(alpha=0.3, axis='x')
        axes[1].set_xlim([3.0, 4.5])
        
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, 'eda_genre_analysis.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {output_path}")
        plt.close()
        
    def plot_temporal_trends(self):
        """Plot rating trends over time"""
        # Aggregate by month
        self.ratings['year_month'] = self.ratings['datetime'].dt.to_period('M')
        temporal_stats = self.ratings.groupby('year_month').agg({
            'rating': ['mean', 'count']
        })
        temporal_stats.columns = ['avg_rating', 'num_ratings']
        temporal_stats = temporal_stats.reset_index()
        temporal_stats['year_month'] = temporal_stats['year_month'].dt.to_timestamp()
        
        fig, axes = plt.subplots(2, 1, figsize=(14, 8))
        
        # Number of ratings over time
        axes[0].plot(temporal_stats['year_month'], temporal_stats['num_ratings'], 
                     color='navy', linewidth=2)
        axes[0].set_xlabel('Date')
        axes[0].set_ylabel('Number of Ratings')
        axes[0].set_title('Rating Activity Over Time')
        axes[0].grid(alpha=0.3)
        
        # Average rating over time
        axes[1].plot(temporal_stats['year_month'], temporal_stats['avg_rating'], 
                     color='darkred', linewidth=2)
        axes[1].set_xlabel('Date')
        axes[1].set_ylabel('Average Rating')
        axes[1].set_title('Average Rating Over Time')
        axes[1].grid(alpha=0.3)
        axes[1].set_ylim([3.0, 4.5])
        
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, 'eda_temporal_trends.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {output_path}")
        plt.close()
        
    def plot_rating_matrix_heatmap(self, sample_size=50):
        """Plot heatmap of user-item matrix (sample)"""
        # Sample users and movies
        sample_users = self.ratings['userId'].value_counts().head(sample_size).index
        sample_movies = self.ratings['movieId'].value_counts().head(sample_size).index
        
        # Create matrix
        sample_data = self.ratings[
            (self.ratings['userId'].isin(sample_users)) & 
            (self.ratings['movieId'].isin(sample_movies))
        ]
        
        matrix = sample_data.pivot_table(
            index='userId', 
            columns='movieId', 
            values='rating'
        )
        
        # Plot
        plt.figure(figsize=(14, 10))
        sns.heatmap(matrix, cmap='YlOrRd', cbar_kws={'label': 'Rating'})
        plt.xlabel('Movie ID')
        plt.ylabel('User ID')
        plt.title(f'User-Item Rating Matrix (Sample: {sample_size}x{sample_size})')
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, 'eda_rating_matrix.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {output_path}")
        plt.close()
        
    def plot_top_movies(self, n=20):
        """Plot top N most rated movies with their average ratings"""
        movie_stats = self.ratings.groupby('movieId').agg({
            'rating': ['mean', 'count']
        })
        movie_stats.columns = ['avg_rating', 'num_ratings']
        movie_stats = movie_stats.sort_values('num_ratings', ascending=False).head(n)
        
        # Merge with movie titles
        movie_stats = movie_stats.merge(
            self.movies[['movieId', 'title']], 
            left_index=True, 
            right_on='movieId'
        )
        
        # Plot
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))
        
        # Number of ratings
        axes[0].barh(range(len(movie_stats)), movie_stats['num_ratings'], 
                     color='steelblue', alpha=0.7)
        axes[0].set_yticks(range(len(movie_stats)))
        axes[0].set_yticklabels([title[:40] + '...' if len(title) > 40 else title 
                                  for title in movie_stats['title']])
        axes[0].set_xlabel('Number of Ratings')
        axes[0].set_title(f'Top {n} Most Rated Movies')
        axes[0].grid(alpha=0.3, axis='x')
        
        # Average ratings
        colors = ['green' if r >= 4.0 else 'orange' if r >= 3.5 else 'red' 
                  for r in movie_stats['avg_rating']]
        axes[1].barh(range(len(movie_stats)), movie_stats['avg_rating'], 
                     color=colors, alpha=0.7)
        axes[1].set_yticks(range(len(movie_stats)))
        axes[1].set_yticklabels([title[:40] + '...' if len(title) > 40 else title 
                                  for title in movie_stats['title']])
        axes[1].set_xlabel('Average Rating')
        axes[1].set_title(f'Average Ratings of Top {n} Movies')
        axes[1].grid(alpha=0.3, axis='x')
        axes[1].set_xlim([3.0, 5.0])
        
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, 'eda_top_movies.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {output_path}")
        plt.close()
        
    def plot_tags_analysis(self):
        """Analyze and plot tag statistics"""
        if len(self.tags) == 0:
            print("No tags available for analysis")
            return
        
        # Clean tags
        self.tags['tag_clean'] = self.tags['tag'].str.lower().str.strip()
        tag_counts = self.tags['tag_clean'].value_counts().head(30)
        
        # Plot
        plt.figure(figsize=(12, 8))
        plt.barh(range(len(tag_counts)), tag_counts.values, color='purple', alpha=0.7)
        plt.yticks(range(len(tag_counts)), tag_counts.index)
        plt.xlabel('Frequency')
        plt.title('Top 30 Most Frequent Tags')
        plt.grid(alpha=0.3, axis='x')
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, 'eda_tags_analysis.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {output_path}")
        plt.close()
        
    def generate_summary_statistics(self):
        """Generate comprehensive summary statistics"""
        summary = {
            'Dataset Overview': {
                'Total Ratings': len(self.ratings),
                'Unique Users': self.ratings['userId'].nunique(),
                'Unique Movies': self.ratings['movieId'].nunique(),
                'Total Tags': len(self.tags),
                'Date Range': f"{self.ratings['datetime'].min()} to {self.ratings['datetime'].max()}"
            },
            'Rating Statistics': {
                'Mean Rating': self.ratings['rating'].mean(),
                'Median Rating': self.ratings['rating'].median(),
                'Std Dev': self.ratings['rating'].std(),
                'Min Rating': self.ratings['rating'].min(),
                'Max Rating': self.ratings['rating'].max()
            },
            'User Activity': {
                'Mean Ratings per User': self.ratings.groupby('userId').size().mean(),
                'Median Ratings per User': self.ratings.groupby('userId').size().median(),
                'Most Active User': self.ratings.groupby('userId').size().max()
            },
            'Movie Popularity': {
                'Mean Ratings per Movie': self.ratings.groupby('movieId').size().mean(),
                'Median Ratings per Movie': self.ratings.groupby('movieId').size().median(),
                'Most Rated Movie': self.ratings.groupby('movieId').size().max()
            },
            'Data Quality': {
                'Matrix Sparsity': 1 - (len(self.ratings) / (self.ratings['userId'].nunique() * 
                                                               self.ratings['movieId'].nunique())),
                'Missing Genres': self.movies['genres'].isna().sum(),
                'Movies with Tags': self.tags['movieId'].nunique()
            }
        }
        
        # Save to file
        output_path = os.path.join(self.output_dir, 'eda_summary_statistics.txt')
        with open(output_path, 'w') as f:
            f.write("="*60 + "\n")
            f.write("MovieLens Dataset - Summary Statistics\n")
            f.write("="*60 + "\n\n")
            
            for category, stats in summary.items():
                f.write(f"\n{category}:\n")
                f.write("-" * 40 + "\n")
                for key, value in stats.items():
                    if isinstance(value, float):
                        f.write(f"  {key}: {value:.4f}\n")
                    else:
                        f.write(f"  {key}: {value}\n")
        
        print(f"✓ Saved: {output_path}")
        
        return summary
        
    def run_full_eda(self):
        """Run complete EDA pipeline"""
        print("\n" + "="*60)
        print("RUNNING COMPREHENSIVE EDA")
        print("="*60 + "\n")
        
        self.load_data()
        self.basic_statistics()
        
        print("\nGenerating visualizations...")
        self.plot_rating_distribution()
        self.plot_user_activity()
        self.plot_movie_popularity()
        self.plot_genre_analysis()
        self.plot_temporal_trends()
        self.plot_rating_matrix_heatmap()
        self.plot_top_movies()
        self.plot_tags_analysis()
        
        print("\nGenerating summary statistics...")
        self.generate_summary_statistics()
        
        print("\n" + "="*60)
        print("EDA COMPLETE!")
        print("="*60)
        print(f"\nAll files saved to: {os.path.abspath(self.output_dir)}")


if __name__ == "__main__":
    # Create EDA instance - outputs will be saved in current directory
    eda = MovieLensEDA(data_path='ml-latest-small/', output_dir='./')
    eda.run_full_eda()
