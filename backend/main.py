"""
FastAPI backend for the recommendation system.

This application exposes endpoints to fetch recommended items for a user
and to retrieve item metadata. The model is a simple dictionary mapping
user IDs to lists of recommended item IDs; it is loaded from disk at
startup. The item metadata comes from `items.csv`.
"""

import os
from typing import List, Dict, Any

import pandas as pd
from fastapi import FastAPI, HTTPException

from utils import load_model


MODEL_PATH = os.getenv("MODEL_PATH", "backend/models/model.pkl")
ITEMS_PATH = os.getenv("ITEMS_PATH", "backend/data/items.csv")

try:
    recommendations: Dict[int, List[int]] = load_model(MODEL_PATH)
except Exception as exc:
    raise RuntimeError(f"Failed to load recommendation model from {MODEL_PATH}: {exc}")

try:
    items_df: pd.DataFrame = pd.read_csv(ITEMS_PATH)
except Exception as exc:
    raise RuntimeError(f"Failed to load items data from {ITEMS_PATH}: {exc}")


app = FastAPI(title="Recommendation API")


def get_item_info(item_id: int) -> Dict[str, Any]:
    row = items_df[items_df["id"] == item_id]
    if row.empty:
        raise KeyError(f"Item {item_id} not found")
    rec = row.iloc[0]
    return {
        "id": int(rec["id"]),
        "name": rec["name"],
        "description": rec["description"],
    }


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/recommendations/{user_id}")
def get_recommendations(user_id: int) -> Dict[str, List[Dict[str, Any]]]:
    """Return a list of recommended items for the given user."""
    user_id_int = int(user_id)
    if user_id_int not in recommendations:
        raise HTTPException(status_code=404, detail=f"No recommendations found for user {user_id}")
    item_ids = recommendations[user_id_int]
    items = []
    for iid in item_ids:
        try:
            items.append(get_item_info(iid))
        except KeyError:
            continue
    return {"user_id": user_id_int, "recommendations": items}


@app.get("/items/{item_id}")
def get_item(item_id: int) -> Dict[str, Any]:
    """Return metadata for a single item."""
    try:
        return get_item_info(int(item_id))
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Item {item_id} not found")


@app.get("/items")
def list_items() -> List[Dict[str, Any]]:
    """Return metadata for all items."""
    return [get_item_info(int(row["id"])) for _, row in items_df.iterrows()]