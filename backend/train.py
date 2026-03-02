"""
Training script for the full‑stack recommendation system.

This script reads user‑item ratings and item metadata from CSV files,
computes a simple recommendation list for each user based on global
average ratings, and saves the resulting dictionary to a pickle file.

Usage:
    python train.py --ratings-path data/ratings.csv --items-path data/items.csv --model-out models/model.pkl
"""

import argparse
from pathlib import Path

from utils import load_data, compute_user_recommendations, save_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train recommendation model")
    parser.add_argument("--ratings-path", type=str, required=True, help="Path to ratings CSV file")
    parser.add_argument("--items-path", type=str, required=True, help="Path to items CSV file")
    parser.add_argument(
        "--model-out", type=str, default="models/model.pkl", help="Where to save the trained model"
    )
    parser.add_argument("--top-k", type=int, default=5, help="Number of recommendations per user")
    return parser.parse_args()


def main():
    args = parse_args()
    ratings, items = load_data(args.ratings_path, args.items_path)
    recommendations = compute_user_recommendations(ratings, items, top_k=args.top_k)
    # Ensure output directory exists
    out_path = Path(args.model_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_model(recommendations, out_path)
    # Print a sample of recommendations
    sample_users = list(recommendations.keys())[:5]
    print("Sample recommendations:")
    for user_id in sample_users:
        print(f"User {user_id}: {recommendations[user_id]}")
    print(f"Model saved to {out_path}")


if __name__ == "__main__":
    main()