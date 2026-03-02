# Full‑Stack Recommendation System (Customised)

This repository demonstrates a simple full‑stack recommendation system built
with a Python FastAPI backend and a lightweight HTML/JavaScript frontend.
It trains a recommendation model on a small synthetic dataset of user
ratings and exposes an API to fetch personalised recommendations. The
frontend consumes the API and displays recommended items for a selected
user. This customised version is intentionally minimal to make it easy to
understand and adapt to your own datasets and domains.

## Key features

* **Synthetic dataset:** The `backend/data/` directory contains two CSV
  files (`ratings.csv` and `items.csv`) with randomly generated user
  ratings and item metadata. Feel free to replace these with your own
  data.
* **Training script:** The `backend/train.py` script reads the ratings,
  computes simple collaborative‑filtering recommendations (based on item
  popularity and user history) and saves a recommendations dictionary
  into `backend/models/model.pkl`.
* **FastAPI service:** `backend/main.py` loads the model and item
  metadata, serving endpoints to fetch user‑specific recommendations and
  item details. You can run the API locally or containerise it with
  Docker.
* **Frontend:** The `frontend/` folder contains a single HTML page with
  embedded JavaScript. It provides a form for entering a user ID and
  displays recommended items by fetching data from the backend.
* **Self‑contained:** No external databases or message brokers are
  required. This project is designed to be a starting point—you can
  extend it with React, authentication, database storage, scheduled
  retraining and more.

## Repository structure

```text
full_stack_recommendation/
├── README.md               # This document
├── backend/
│   ├── data/
│   │   ├── items.csv        # Item metadata (id, name, description)
│   │   └── ratings.csv      # User–item ratings (user_id, item_id, rating)
│   ├── models/
│   │   └── model.pkl        # Pickled recommendations dictionary
│   ├── requirements.txt     # Python dependencies
│   ├── train.py             # Training script to generate recommendations
│   ├── main.py              # FastAPI service exposing the API
│   └── utils.py             # Helper functions
└── frontend/
    └── index.html           # Simple HTML/JS frontend
```

## Getting started

### 1. Install backend dependencies

Create and activate a virtual environment and install the requirements:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r backend/requirements.txt
```

### 2. Train the model

Run the training script to build the recommendations dictionary:

```bash
python backend/train.py --ratings-path backend/data/ratings.csv --items-path backend/data/items.csv --model-out backend/models/model.pkl
```

This script calculates popular items for each user and saves the result to
`backend/models/model.pkl`. It also prints the first few recommendations
for inspection.

### 3. Serve the API

Start the FastAPI app locally:

```bash
uvicorn backend.main:app --reload --port 8000
```

Now you can request recommendations via:

```
GET http://localhost:8000/recommendations/1
```

which returns a list of recommended item IDs and names for user 1.

### 4. Launch the frontend

Open `frontend/index.html` in your browser. Enter a user ID into the form
and click **Get Recommendations**. The page will fetch recommendations
from the API and display them.

> **Note:** For cross‑origin requests to work when loading the HTML file directly,
> you may need to run a local HTTP server. For example:
>
> ```bash
> python -m http.server --directory frontend 9000
> ```
>
> then navigate to `http://localhost:9000/index.html`.

## Extending this project

This skeleton can serve as a foundation for more advanced systems:

* Replace the synthetic dataset with real user–item interactions (e.g.
  MovieLens, Goodreads). Update the training logic to use a more
  sophisticated model such as matrix factorisation or a neural
  recommender.
* Build a richer frontend with React or Vue and add user login
  functionality.
* Add a database to persist user ratings and enable real‑time updates.
* Deploy the API and frontend using Docker and a cloud provider of your
  choice.