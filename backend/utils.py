"""
Utility functions for the recommendation backend.

These helpers read the ratings and items data, compute simple
recommendations and load artefacts from disk. A real system would
replace these with more sophisticated collaborative filtering or
neural networks.
"""

import pandas as pd
import numpy as np
import joblib
from typing import Dict, List


def load_data(ratings_path: str, items_path: str) -> tuple:
    """Load ratings and items CSV files into DataFrames."""
    ratings = pd.read_csv(ratings_path)
    items = pd.read_csv(items_path)
    return ratings, items


def compute_user_recommendations(ratings: pd.DataFrame, items: pd.DataFrame, top_k: int = 5) -> Dict[int, List[int]]:
    """
    Compute a simple recommendation list for each user.

    For each user we find items they haven't rated and rank them by the
    global average rating. This is a simplistic baseline that favours
    popular items. In a production system you would use user‑based or
    item‑based collaborative filtering or a deep model.

    Args:
        ratings: DataFrame with columns [user_id, item_id, rating].
        items: DataFrame with at least a column 'id'.
        top_k: Number of recommendations to generate per user.

    Returns:
        A dictionary mapping user IDs to lists of recommended item IDs.
    """
    # Compute global average rating per item
    item_means = ratings.groupby("item_id")["rating"].mean()

    # Build a set of all item IDs
    all_items = set(items["id"])
    recommendations: Dict[int, List[int]] = {}

    # Group ratings by user for quick lookup
    user_groups = ratings.groupby("user_id")
    for user_id in ratings["user_id"].unique():
        user_rated = set(user_groups.get_group(user_id)["item_id"])
        # Items not yet rated by user
        candidate_items = list(all_items - user_rated)
        # Sort candidate items by global average rating (descending)
        candidate_items.sort(key=lambda x: item_means.get(x, 0), reverse=True)
        recommendations[user_id] = candidate_items[:top_k]
    return recommendations


def save_model(model: Dict[int, List[int]], path: str) -> None:
    """Save the recommendations dictionary to a file."""
    joblib.dump(model, path)


def load_model(path: str) -> Dict[int, List[int]]:
    """Load the recommendations dictionary from disk."""
    return joblib.load(path)