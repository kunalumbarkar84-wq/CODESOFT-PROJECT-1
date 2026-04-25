# Movie Rating Prediction

Predicts IMDb movie ratings based on features like **genre**, **director**, and **actors** using regression techniques. This project analyzes historical Indian movie data from IMDb and develops models that accurately estimate the rating given to a movie by users or critics.

## Project Structure

```
CODESOFT-PROJECT-1/
├── data/
│   └── IMDb Movies India.csv    # Source dataset (15,509 movies)
├── outputs/
│   ├── best_model.joblib        # Serialized best model pipeline
│   ├── model_metrics.csv        # Performance metrics for all models
│   ├── rating_distribution.png  # Rating distribution plot
│   ├── top_genres.png           # Top genres by count
│   ├── avg_rating_by_genre.png  # Average rating by genre
│   ├── rating_vs_votes.png      # Rating vs votes scatter
│   ├── rating_by_decade.png     # Rating trend over decades
│   ├── correlation_heatmap.png  # Feature correlation heatmap
│   ├── model_comparison.png     # Model comparison bar chart
│   ├── actual_vs_predicted.png  # Actual vs predicted scatter
│   ├── residual_distribution.png# Residual distribution
│   └── feature_importance.png   # Top feature importances
├── movie_rating_prediction.py   # Main pipeline script
├── requirements.txt             # Python dependencies
├── .gitignore
└── README.md
```

## Dataset

**IMDb Movies India** contains **15,509** Indian movies with the following features:

| Feature   | Description                        |
|-----------|------------------------------------|
| Name      | Movie title                        |
| Year      | Release year                       |
| Duration  | Runtime in minutes                 |
| Genre     | Comma-separated genre labels       |
| Rating    | IMDb rating (1.0 - 10.0) - Target |
| Votes     | Number of user votes               |
| Director  | Director name                      |
| Actor 1-3 | Lead cast members                  |

## Pipeline Steps

1. **Data Loading** - Read CSV with proper encoding
2. **Preprocessing** - Clean Year, Duration, Votes; drop rows without ratings
3. **Feature Engineering**
   - Extract primary genre and genre count
   - Compute decade from year
   - Frequency-encode high-cardinality features (Director, Actors)
   - Log-transform Votes to reduce skewness
4. **Exploratory Data Analysis** - Generate distribution, trend, and correlation plots
5. **Model Training & Evaluation** - Train and compare 4 regression models with cross-validation
6. **Artifact Export** - Save best model and metrics

## Models Trained

| Model              | MAE    | RMSE   | R2     | CV R2 (5-fold)    |
|--------------------|--------|--------|--------|-------------------|
| Linear Regression  | 0.9375 | 1.1977 | 0.2284 | 0.1937 +/- 0.0115 |
| Ridge Regression   | 0.9369 | 1.1966 | 0.2299 | 0.1955 +/- 0.0117 |
| Random Forest      | 0.8133 | 1.0796 | 0.3730 | 0.3649 +/- 0.0129 |
| **Gradient Boosting** | **0.8048** | **1.0759** | **0.3774** | **0.3760 +/- 0.0093** |

**Best Model: Gradient Boosting** with R2 = 0.3774 and MAE = 0.8048

## Exploratory Data Analysis

### Rating Distribution
![Rating Distribution](outputs/rating_distribution.png)

### Top Genres by Count
![Top Genres](outputs/top_genres.png)

### Average Rating by Genre
![Average Rating by Genre](outputs/avg_rating_by_genre.png)

### Rating vs Votes
![Rating vs Votes](outputs/rating_vs_votes.png)

### Rating Trend Over Decades
![Rating by Decade](outputs/rating_by_decade.png)

### Feature Correlation Heatmap
![Correlation Heatmap](outputs/correlation_heatmap.png)

## Model Evaluation

### Model Comparison
![Model Comparison](outputs/model_comparison.png)

### Actual vs Predicted Ratings
![Actual vs Predicted](outputs/actual_vs_predicted.png)

### Residual Distribution
![Residual Distribution](outputs/residual_distribution.png)

### Feature Importance (Gradient Boosting)
![Feature Importance](outputs/feature_importance.png)

## Setup & Usage

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Pipeline

```bash
python movie_rating_prediction.py
```

This will:
- Load and preprocess the dataset
- Generate EDA visualizations in `outputs/`
- Train and evaluate 4 regression models
- Save the best model to `outputs/best_model.joblib`
- Print a performance summary

### Load the Saved Model

```python
import joblib
pipeline = joblib.load("outputs/best_model.joblib")
```

## Key Technologies

Python, Scikit-learn, Pandas, NumPy, Matplotlib, Seaborn, Joblib

## Key Insights

- **Votes** (log-transformed) is the strongest predictor of movie ratings
- **Gradient Boosting** outperforms all other models with the lowest MAE and highest R2
- Genre, director popularity, and actor popularity all contribute to rating prediction
- Movies with more votes tend to have higher and more reliable ratings
- The average rating has remained relatively stable across decades
