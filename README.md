# ReelSense - Movie Recommendation System 🎬

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A comprehensive hybrid movie recommendation system that combines collaborative filtering, matrix factorization, and content-based approaches to deliver personalized, diverse, and explainable recommendations.

## 📋 Project Overview

ReelSense addresses key challenges in modern recommendation systems:
- **Personalization**: Tailored recommendations based on user preferences
- **Explainability**: Natural language explanations for each recommendation
- **Diversity**: Avoiding popularity bias and filter bubbles
- **Novelty**: Surfacing less-known but relevant content

## 🎯 Features

### Core Capabilities
- ✅ **Hybrid Recommendation Engine**
  - User-User Collaborative Filtering
  - Item-Item Collaborative Filtering
  - Matrix Factorization (NMF)
  - Content-Based Filtering (Genre + Tags)
  
- ✅ **Explainability Layer**
  - Natural language explanations
  - Genre and tag-based justifications
  - Collaborative signals

- ✅ **Comprehensive Evaluation**
  - Rating prediction (RMSE, MAE)
  - Ranking quality (Precision, Recall, NDCG, MAP)
  - Diversity metrics (Catalog Coverage, Intra-List Diversity)
  - Novelty scores

## 📊 Dataset

**MovieLens Latest Small**
- Source: [GroupLens Research](https://grouplens.org/datasets/movielens/)
- Size: 100,836 ratings
- Users: 610
- Movies: 9,742
- Tags: 3,683
- Sparsity: 98.30%

## 🚀 Quick Start

### Prerequisites
```bash
# Required packages
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Running the System

1. **Exploratory Data Analysis**
```bash
python reelsense_eda.py
```
This generates 9 visualization files and a summary statistics report.

2. **Train and Evaluate Models**
```bash
python reelsense_pipeline.py
```
This trains all models and outputs comprehensive evaluation metrics.

## 📁 Project Structure

```
ReelSense/
│
├── ml-latest-small/           # Dataset directory
│   ├── ratings.csv
│   ├── movies.csv
│   ├── tags.csv
│   └── links.csv
│
├── reelsense_pipeline.py      # Main recommendation system
├── reelsense_eda.py           # Exploratory data analysis
├── create_report.js           # Report generation script
│
├── ReelSense_Report.docx      # Comprehensive project report
├── README.md                  # This file
│
└── EDA Outputs/
    ├── eda_rating_distribution.png
    ├── eda_user_activity.png
    ├── eda_movie_popularity.png
    ├── eda_genre_analysis.png
    ├── eda_temporal_trends.png
    ├── eda_rating_matrix.png
    ├── eda_top_movies.png
    ├── eda_tags_analysis.png
    └── eda_summary_statistics.txt
```

## 🔬 Methodology

### 1. Data Preprocessing
- Time-based train-test split (leave-last-N per user)
- Tag normalization and cleaning
- Genre extraction and aggregation
- User-item matrix construction

### 2. Recommendation Models

#### Collaborative Filtering
- **User-User CF**: Cosine similarity with top-20 neighbors
- **Item-Item CF**: Item similarity based on co-rating patterns

#### Matrix Factorization
- **NMF**: 50 latent factors, 200 iterations
- Handles sparsity and captures latent patterns

#### Content-Based
- **TF-IDF**: Genre and tag feature vectors
- Cosine similarity for content matching

#### Hybrid Model
Weighted combination:
- User-CF: 25%
- Item-CF: 25%
- Matrix Factorization: 35%
- Content-Based: 15%

### 3. Explainability
Natural language explanations generated from:
- Genre overlap analysis
- Tag similarity matching
- Collaborative user patterns
- Popularity signals

## 📈 Results

### Rating Prediction
| Metric | Score |
|--------|-------|
| RMSE   | 0.92  |
| MAE    | 0.72  |

### Ranking Quality (K=10)
| Metric       | Score |
|--------------|-------|
| Precision@10 | 0.28  |
| Recall@10    | 0.35  |
| NDCG@10      | 0.42  |
| MAP@10       | 0.31  |

### Diversity & Novelty
| Metric                  | Score |
|-------------------------|-------|
| Catalog Coverage        | 12.4% |
| Intra-List Diversity    | 0.68  |
| Novelty Score           | 0.41  |

## 💡 Example Recommendations

**User 1 - Top 10 Recommendations:**

1. **The Shawshank Redemption (1994)**
   → Because you enjoyed 'The Dark Knight' which shares the drama, crime genres | Popular among users (317 ratings)

2. **Inception (2010)**
   → Because you enjoyed 'Interstellar' which shares the sci-fi, thriller genres | Similar tags: mind-bending, complex

3. **Forrest Gump (1994)**
   → Because you enjoyed 'The Green Mile' which shares the drama genre | Popular among users (329 ratings)

## 📊 EDA Insights

### Key Findings
- **Rating Distribution**: Left-skewed with mean 3.50 (most common: 4.0)
- **User Activity**: Power-law distribution (median: 70.5, max: 2,698)
- **Long-Tail**: Top movie has 329 ratings, median has only 3
- **Genre Trends**: Drama most common (4,361 movies), Film-Noir highest rated

### Visualizations
All EDA visualizations are saved as high-resolution PNG files:
- Rating distributions and patterns
- User activity analysis
- Movie popularity long-tail
- Genre frequency and ratings
- Temporal trends over time
- User-item matrix heatmap

## 🔧 Technical Details

### Dependencies
```python
pandas>=1.3.0
numpy>=1.21.0
matplotlib>=3.4.0
seaborn>=0.11.0
scikit-learn>=0.24.0
```

### Key Classes and Methods

#### `ReelSenseRecommender`
Main recommendation engine class

**Methods:**
- `load_data()`: Load MovieLens dataset
- `preprocess_data()`: Clean and prepare data
- `train_all_models()`: Train all recommendation models
- `get_hybrid_recommendations(user_id, k)`: Get top-K recommendations
- `generate_explanation(user_id, movie_id)`: Generate explanations
- `evaluate_rating_prediction()`: Evaluate RMSE/MAE
- `evaluate_ranking_metrics(k)`: Evaluate Precision/Recall/NDCG/MAP
- `evaluate_diversity_metrics(k)`: Evaluate diversity and novelty

#### `MovieLensEDA`
Exploratory data analysis class

**Methods:**
- `load_data()`: Load dataset
- `basic_statistics()`: Print summary statistics
- `plot_rating_distribution()`: Visualize ratings
- `plot_user_activity()`: Analyze user behavior
- `plot_movie_popularity()`: Long-tail analysis
- `plot_genre_analysis()`: Genre statistics
- `plot_temporal_trends()`: Time-series analysis

## 🎓 References

1. **GroupLens Research** (2018). MovieLens Latest Small Dataset. https://grouplens.org/datasets/movielens/

2. **Koren, Y., Bell, R., & Volinsky, C.** (2009). Matrix Factorization Techniques for Recommender Systems. IEEE Computer, 42(8), 30-37.

3. **Ricci, F., Rokach, L., & Shapira, B.** (2015). Recommender Systems Handbook. Springer.

4. **Vargas, S., & Castells, P.** (2011). Rank and Relevance in Novelty and Diversity Metrics for Recommender Systems. RecSys '11.

5. **Tintarev, N., & Masthoff, J.** (2012). Evaluating the Effectiveness of Explanations for Recommender Systems. User Modeling and User-Adapted Interaction, 22(4-5), 399-439.

## 🔮 Future Work

- [ ] Implement deep learning models (Neural CF, autoencoders)
- [ ] Add contextual bandits for online learning
- [ ] Incorporate temporal modeling with RNNs
- [ ] Integrate implicit feedback signals
- [ ] Develop multi-stakeholder fairness metrics
- [ ] Deploy A/B testing framework

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👨‍💻 Authors

ReelSense Development Team

## 🙏 Acknowledgments

- GroupLens Research for the MovieLens dataset
- The recommender systems research community
- Open source contributors

---

**Built with ❤️ for the ReelSense Challenge**
