"""
Movie Rating Prediction
========================
Predicts IMDb movie ratings based on features like genre, director, and actors
using regression techniques. Performs data analysis, preprocessing, feature
engineering, and trains multiple regression models to find the best predictor.

Dataset: IMDb Movies India (data/IMDb Movies India.csv)
"""

import os
import warnings

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

matplotlib.use("Agg")
warnings.filterwarnings("ignore")

OUTPUTS_DIR = "outputs"
DATA_PATH = "data/IMDb Movies India.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_data(path: str) -> pd.DataFrame:
    """Load the IMDb Movies India dataset."""
    df = pd.read_csv(path, encoding="latin-1")
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def clean_year(year_str: str) -> float:
    """Extract numeric year from string like '(2019)'."""
    if pd.isna(year_str):
        return np.nan
    cleaned = str(year_str).strip().strip("()")
    try:
        return float(cleaned)
    except ValueError:
        return np.nan


def clean_duration(duration_str: str) -> float:
    """Extract numeric duration from string like '109 min'."""
    if pd.isna(duration_str):
        return np.nan
    cleaned = str(duration_str).strip().replace("min", "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return np.nan


def clean_votes(votes_str: str) -> float:
    """Convert votes string like '1,086' to numeric."""
    if pd.isna(votes_str):
        return np.nan
    cleaned = str(votes_str).strip().replace(",", "")
    try:
        return float(cleaned)
    except ValueError:
        return np.nan


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and preprocess the raw dataframe."""
    df = df.copy()

    # Clean numeric columns stored as strings
    df["Year"] = df["Year"].apply(clean_year)
    df["Duration"] = df["Duration"].apply(clean_duration)
    df["Votes"] = df["Votes"].apply(clean_votes)

    # Drop rows without a rating (target variable)
    initial_count = len(df)
    df = df.dropna(subset=["Rating"])
    print(f"Dropped {initial_count - len(df)} rows with missing Rating")
    print(f"Remaining rows: {len(df)}")

    # Extract primary genre (first listed genre)
    df["Primary_Genre"] = df["Genre"].apply(
        lambda x: str(x).split(",")[0].strip() if pd.notna(x) else "Unknown"
    )

    # Count number of genres per movie
    df["Genre_Count"] = df["Genre"].apply(
        lambda x: len(str(x).split(",")) if pd.notna(x) else 0
    )

    # Calculate decade from year
    df["Decade"] = df["Year"].apply(
        lambda x: int(x // 10 * 10) if pd.notna(x) else np.nan
    )

    return df


def compute_frequency_encoding(
    series: pd.Series, min_count: int = 5
) -> dict[str, float]:
    """Build a frequency map; values below min_count are grouped as 'Other'."""
    counts = series.value_counts()
    freq_map = {}
    for val, cnt in counts.items():
        if cnt >= min_count:
            freq_map[val] = cnt
        else:
            freq_map[val] = -1  # sentinel for "rare"
    return freq_map


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create additional features for modelling."""
    df = df.copy()

    # Frequency-encode high-cardinality categorical features
    for col in ["Director", "Actor 1", "Actor 2", "Actor 3"]:
        freq_map = compute_frequency_encoding(df[col].fillna("Unknown"))
        encoded_col = f"{col.replace(' ', '_')}_Freq"
        df[encoded_col] = df[col].fillna("Unknown").map(freq_map).fillna(0).astype(int)
        # Replace rare/sentinel with 0
        df[encoded_col] = df[encoded_col].apply(lambda x: 0 if x == -1 else x)

    # Log-transform Votes to reduce skewness
    df["Log_Votes"] = np.log1p(df["Votes"].fillna(0))

    # Fill remaining numeric missing values with median
    for col in ["Year", "Duration", "Decade"]:
        df[col] = df[col].fillna(df[col].median())

    return df


def exploratory_analysis(df: pd.DataFrame) -> None:
    """Generate and save exploratory data analysis plots."""
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    # 1. Rating distribution
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(df["Rating"], bins=30, kde=True, color="steelblue", ax=ax)
    ax.set_title("Distribution of Movie Ratings", fontsize=14)
    ax.set_xlabel("Rating")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUTS_DIR, "rating_distribution.png"), dpi=150)
    plt.close(fig)

    # 2. Top 15 genres by count
    top_genres = df["Primary_Genre"].value_counts().head(15)
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(x=top_genres.values, y=top_genres.index, palette="viridis", ax=ax)
    ax.set_title("Top 15 Primary Genres by Count", fontsize=14)
    ax.set_xlabel("Count")
    ax.set_ylabel("Genre")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUTS_DIR, "top_genres.png"), dpi=150)
    plt.close(fig)

    # 3. Average rating by top genres
    genre_rating = (
        df.groupby("Primary_Genre")["Rating"]
        .agg(["mean", "count"])
        .query("count >= 20")
        .sort_values("mean", ascending=False)
        .head(15)
    )
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(
        x=genre_rating["mean"].values,
        y=genre_rating.index,
        palette="magma",
        ax=ax,
    )
    ax.set_title("Average Rating by Genre (min 20 movies)", fontsize=14)
    ax.set_xlabel("Average Rating")
    ax.set_ylabel("Genre")
    ax.set_xlim(0, 10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUTS_DIR, "avg_rating_by_genre.png"), dpi=150)
    plt.close(fig)

    # 4. Rating vs Votes scatter
    valid = df.dropna(subset=["Votes"])
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(valid["Votes"], valid["Rating"], alpha=0.3, s=10, color="coral")
    ax.set_title("Rating vs Number of Votes", fontsize=14)
    ax.set_xlabel("Votes")
    ax.set_ylabel("Rating")
    ax.set_xscale("log")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUTS_DIR, "rating_vs_votes.png"), dpi=150)
    plt.close(fig)

    # 5. Rating trend over decades
    decade_rating = df.groupby("Decade")["Rating"].mean().dropna().sort_index()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(
        decade_rating.index,
        decade_rating.values,
        marker="o",
        color="teal",
        linewidth=2,
    )
    ax.set_title("Average Rating by Decade", fontsize=14)
    ax.set_xlabel("Decade")
    ax.set_ylabel("Average Rating")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUTS_DIR, "rating_by_decade.png"), dpi=150)
    plt.close(fig)

    # 6. Correlation heatmap of numeric features
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    corr = df[numeric_cols].corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Heatmap", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUTS_DIR, "correlation_heatmap.png"), dpi=150)
    plt.close(fig)

    print(f"EDA plots saved to {OUTPUTS_DIR}/")


def prepare_modelling_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    """Select and prepare features for modelling."""
    numeric_features = [
        "Year",
        "Duration",
        "Log_Votes",
        "Genre_Count",
        "Director_Freq",
        "Actor_1_Freq",
        "Actor_2_Freq",
        "Actor_3_Freq",
    ]

    categorical_features = ["Primary_Genre"]

    feature_cols = numeric_features + categorical_features

    # Drop any remaining rows with NaN in features
    model_df = df[feature_cols + ["Rating"]].dropna()
    print(f"Modelling dataset: {len(model_df)} rows")

    x = model_df[feature_cols]
    y = model_df["Rating"]
    return x, y, numeric_features, categorical_features


def build_preprocessor(
    numeric_features: list[str], categorical_features: list[str]
) -> ColumnTransformer:
    """Build a ColumnTransformer for numeric scaling and categorical encoding."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
        ]
    )


def train_and_evaluate(
    x: pd.DataFrame,
    y: pd.Series,
    numeric_features: list[str],
    categorical_features: list[str],
) -> tuple[dict[str, dict[str, float]], Pipeline]:
    """Train multiple regression models and evaluate them."""
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"Train set: {len(x_train)}, Test set: {len(x_test)}")

    preprocessor = build_preprocessor(numeric_features, categorical_features)

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=15, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            random_state=RANDOM_STATE,
        ),
    }

    results: dict[str, dict[str, float]] = {}
    best_score = -float("inf")
    best_pipeline: Pipeline | None = None
    best_name = ""

    for name, model in models.items():
        print(f"\nTraining {name}...")
        pipeline = Pipeline([("preprocessor", preprocessor), ("regressor", model)])
        pipeline.fit(x_train, y_train)
        y_pred = pipeline.predict(x_test)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        # Cross-validation R2
        cv_scores = cross_val_score(
            pipeline, x_train, y_train, cv=5, scoring="r2", n_jobs=-1
        )
        cv_r2_mean = cv_scores.mean()
        cv_r2_std = cv_scores.std()

        results[name] = {
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "R2": round(r2, 4),
            "CV_R2_Mean": round(cv_r2_mean, 4),
            "CV_R2_Std": round(cv_r2_std, 4),
        }

        print(
            f"  MAE: {mae:.4f} | RMSE: {rmse:.4f} | "
            f"R2: {r2:.4f} | CV R2: {cv_r2_mean:.4f} (+/- {cv_r2_std:.4f})"
        )

        if r2 > best_score:
            best_score = r2
            best_pipeline = pipeline
            best_name = name

    print(f"\nBest model: {best_name} (R2 = {best_score:.4f})")
    return results, best_pipeline


def plot_results(
    results: dict[str, dict[str, float]],
    best_pipeline: Pipeline,
    x: pd.DataFrame,
    y: pd.Series,
    numeric_features: list[str],
    categorical_features: list[str],
) -> None:
    """Generate model comparison and diagnostic plots."""
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    # 1. Model comparison bar chart
    results_df = pd.DataFrame(results).T
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for i, metric in enumerate(["MAE", "RMSE", "R2"]):
        sns.barplot(
            x=results_df.index,
            y=results_df[metric],
            palette="Set2",
            ax=axes[i],
        )
        axes[i].set_title(metric, fontsize=14)
        axes[i].tick_params(axis="x", rotation=30)
        for bar_idx, val in enumerate(results_df[metric]):
            axes[i].text(
                bar_idx, val, f"{val:.3f}", ha="center", va="bottom", fontsize=9
            )
    fig.suptitle("Model Comparison", fontsize=16)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUTS_DIR, "model_comparison.png"), dpi=150)
    plt.close(fig)

    # 2. Actual vs Predicted for best model
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    y_pred = best_pipeline.predict(x_test)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(y_test, y_pred, alpha=0.4, s=15, color="steelblue")
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2)
    ax.set_title("Actual vs Predicted Ratings (Best Model)", fontsize=14)
    ax.set_xlabel("Actual Rating")
    ax.set_ylabel("Predicted Rating")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUTS_DIR, "actual_vs_predicted.png"), dpi=150)
    plt.close(fig)

    # 3. Residual distribution
    residuals = y_test - y_pred
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(residuals, bins=40, kde=True, color="salmon", ax=ax)
    ax.axvline(x=0, color="black", linestyle="--", linewidth=1)
    ax.set_title("Residual Distribution (Best Model)", fontsize=14)
    ax.set_xlabel("Residual (Actual - Predicted)")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUTS_DIR, "residual_distribution.png"), dpi=150)
    plt.close(fig)

    # 4. Feature importance (if tree-based best model)
    regressor = best_pipeline.named_steps["regressor"]
    if hasattr(regressor, "feature_importances_"):
        preprocessor = best_pipeline.named_steps["preprocessor"]
        cat_encoder = preprocessor.named_transformers_["cat"]
        cat_feature_names = cat_encoder.get_feature_names_out(
            categorical_features
        ).tolist()
        all_feature_names = numeric_features + cat_feature_names

        importances = regressor.feature_importances_
        sorted_idx = np.argsort(importances)[-20:]  # top 20

        fig, ax = plt.subplots(figsize=(10, 8))
        ax.barh(
            range(len(sorted_idx)),
            importances[sorted_idx],
            color="teal",
        )
        ax.set_yticks(range(len(sorted_idx)))
        ax.set_yticklabels([all_feature_names[i] for i in sorted_idx])
        ax.set_title("Top 20 Feature Importances (Best Model)", fontsize=14)
        ax.set_xlabel("Importance")
        fig.tight_layout()
        fig.savefig(os.path.join(OUTPUTS_DIR, "feature_importance.png"), dpi=150)
        plt.close(fig)

    print(f"Model evaluation plots saved to {OUTPUTS_DIR}/")


def save_artifacts(
    best_pipeline: Pipeline,
    results: dict[str, dict[str, float]],
) -> None:
    """Save the best model and metrics to disk."""
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    # Save model
    model_path = os.path.join(OUTPUTS_DIR, "best_model.joblib")
    joblib.dump(best_pipeline, model_path)
    print(f"Best model saved to {model_path}")

    # Save metrics
    metrics_df = pd.DataFrame(results).T
    metrics_path = os.path.join(OUTPUTS_DIR, "model_metrics.csv")
    metrics_df.to_csv(metrics_path)
    print(f"Model metrics saved to {metrics_path}")


def main() -> None:
    """Run the full movie rating prediction pipeline."""
    print("=" * 60)
    print("MOVIE RATING PREDICTION PIPELINE")
    print("=" * 60)

    # Step 1: Load data
    print("\n--- Step 1: Loading Data ---")
    df = load_data(DATA_PATH)

    # Step 2: Preprocess
    print("\n--- Step 2: Preprocessing ---")
    df = preprocess_data(df)

    # Step 3: Feature engineering
    print("\n--- Step 3: Feature Engineering ---")
    df = engineer_features(df)

    # Step 4: EDA
    print("\n--- Step 4: Exploratory Data Analysis ---")
    exploratory_analysis(df)

    # Step 5: Prepare modelling data
    print("\n--- Step 5: Preparing Modelling Data ---")
    x, y, numeric_features, categorical_features = prepare_modelling_data(df)

    # Step 6: Train and evaluate models
    print("\n--- Step 6: Training & Evaluating Models ---")
    results, best_pipeline = train_and_evaluate(
        x, y, numeric_features, categorical_features
    )

    # Step 7: Generate plots
    print("\n--- Step 7: Generating Evaluation Plots ---")
    plot_results(results, best_pipeline, x, y, numeric_features, categorical_features)

    # Step 8: Save artifacts
    print("\n--- Step 8: Saving Artifacts ---")
    save_artifacts(best_pipeline, results)

    # Summary
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    results_df = pd.DataFrame(results).T
    print("\nModel Performance Summary:")
    print(results_df.to_string())
    best_model_name = results_df["R2"].idxmax()
    print(f"\nBest Model: {best_model_name}")
    print(f"  R2 Score: {results_df.loc[best_model_name, 'R2']}")
    print(f"  MAE: {results_df.loc[best_model_name, 'MAE']}")
    print(f"  RMSE: {results_df.loc[best_model_name, 'RMSE']}")


if __name__ == "__main__":
    main()
