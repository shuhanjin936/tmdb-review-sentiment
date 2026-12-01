"""
TMDB Review Sentiment Analysis

Do the words in a movie review match the score the reviewer gave it?

Pulls popular movies in every TMDB genre, scores each review's text with a BERT
sentiment model (1-5 stars), rescales to TMDB's 1-10 scale, and compares it with
the reviewer's own rating, by genre and by box-office success vs. failure.

Setup:
    pip install -r requirements.txt
    Put your key in a file named .env next to this script:  TMDB_API_KEY=your_key_here
Run:
    python tmdb_sentiment.py            # uses the cached CSV if it exists
    python tmdb_sentiment.py --refresh  # re-download and re-score everything

Outputs: movie_sentiment_results.csv and three charts in figures/.
"""

import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")  # save charts to files, no pop-up windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import torch
from scipy import stats
from transformers import AutoTokenizer, AutoModelForSequenceClassification

NUM_MOVIES_PER_GENRE = 20    # popular movies pulled per genre
NUM_REVIEWS_PER_MOVIE = 20   # max reviews per movie (many movies have fewer)
CACHE_PATH = "movie_sentiment_results.csv"
FIG_DIR = "figures"
MODEL_NAME = "nlptown/bert-base-multilingual-uncased-sentiment"
BASE_URL = "https://api.themoviedb.org/3"
BATCH_SIZE = 16


# ---------- Setup ----------

def load_api_key() -> str:
    """Read the TMDB key from a .env file or the TMDB_API_KEY environment variable."""
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    key = os.getenv("TMDB_API_KEY")
    if not key:
        raise SystemExit("No TMDB API key found. Create a .env file containing "
                         "TMDB_API_KEY=your_key, or set the environment variable.")
    return key


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():  # Apple Silicon GPU
        return torch.device("mps")
    return torch.device("cpu")


# ---------- TMDB API ----------

class TMDB:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.session = requests.Session()

    def get(self, path: str, **params) -> dict:
        """GET a TMDB endpoint, retrying briefly on rate limits and server errors."""
        params["api_key"] = self.api_key
        for attempt in range(5):
            resp = self.session.get(f"{BASE_URL}{path}", params=params, timeout=20)
            if resp.status_code == 429 or resp.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            resp.raise_for_status()
            return resp.json()
        resp.raise_for_status()

    def genres(self) -> dict:
        """{genre name: genre id} for all TMDB movie genres."""
        return {g["name"]: g["id"] for g in self.get("/genre/movie/list")["genres"]}

    def popular_movies(self, genre_id: int, n: int) -> list:
        """The n most popular movies in a genre, paging through results."""
        movies, page = [], 1
        while len(movies) < n:
            data = self.get("/discover/movie", with_genres=genre_id,
                            sort_by="popularity.desc", page=page)
            movies.extend(data["results"])
            if page >= data["total_pages"]:
                break
            page += 1
        return movies[:n]

    def movie_details(self, movie_id: int) -> dict:
        """Budget and revenue, looked up by ID (not by title, which can match the wrong movie)."""
        d = self.get(f"/movie/{movie_id}")
        return {"title": d["title"], "budget": d.get("budget", 0), "revenue": d.get("revenue", 0)}

    def reviews(self, movie_id: int, n: int) -> list:
        """Up to n reviews for a movie, paging through results."""
        reviews, page = [], 1
        while len(reviews) < n:
            data = self.get(f"/movie/{movie_id}/reviews", language="en-US", page=page)
            reviews.extend(data["results"])
            if page >= data.get("total_pages", 1):
                break
            page += 1
        return reviews[:n]


# ---------- Sentiment model ----------

class SentimentScorer:
    def __init__(self, device: torch.device):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).to(device).eval()

    def score(self, texts: list) -> list:
        """Predict 1-5 stars for each review text, in batches."""
        stars = []
        for i in range(0, len(texts), BATCH_SIZE):
            batch = self.tokenizer(texts[i:i + BATCH_SIZE], padding=True, truncation=True,
                                   max_length=512, return_tensors="pt").to(self.device)
            with torch.no_grad():
                logits = self.model(**batch).logits
            stars.extend((logits.argmax(dim=-1) + 1).tolist())
        return stars


def stars_to_10(s):
    """Map 1-5 stars linearly onto TMDB's 1-10 scale: 1 -> 1, 5 -> 10."""
    return 1 + (s - 1) * 9 / 4


# ---------- Data collection ----------

def build_dataset(tmdb: TMDB, scorer: SentimentScorer) -> pd.DataFrame:
    """One row per (genre, review). Each movie is fetched and scored once, even if it's in several genres."""
    genres = tmdb.genres()
    print(f"{len(genres)} genres: {', '.join(genres)}")
    movie_cache = {}
    rows = []

    for genre_name, genre_id in genres.items():
        movies = tmdb.popular_movies(genre_id, NUM_MOVIES_PER_GENRE)
        n_reviews = 0
        for movie in movies:
            mid = movie["id"]
            if mid not in movie_cache:
                details = tmdb.movie_details(mid)
                reviews = [r for r in tmdb.reviews(mid, NUM_REVIEWS_PER_MOVIE) if r.get("content")]
                stars = scorer.score([r["content"] for r in reviews]) if reviews else []
                scored = [{"review_id": r["id"],
                           "author_rating": r["author_details"].get("rating"),
                           "bert_stars": s} for r, s in zip(reviews, stars)]
                movie_cache[mid] = (details, scored)
            details, scored = movie_cache[mid]
            for r in scored:
                rows.append({"genre": genre_name, "movie_id": mid, "title": details["title"],
                             "budget": details["budget"], "revenue": details["revenue"], **r})
            n_reviews += len(scored)
        print(f"{genre_name:<16} {len(movies):>3} movies  {n_reviews:>4} reviews")

    df = pd.DataFrame(rows)
    df["bert_10"] = df["bert_stars"].apply(stars_to_10)
    return df


# ---------- Analysis ----------

def sentiment_vs_rating(reviews: pd.DataFrame) -> tuple:
    rated = reviews.dropna(subset=["author_rating"])
    r, p = stats.pearsonr(rated["bert_10"], rated["author_rating"])
    print(f"\n[1] {len(rated):,} reviews have a rating. Pearson r = {r:.2f} (p = {p:.1e})")

    counts = rated.groupby("movie_id").size()
    movie_avg = rated.groupby("movie_id")[["bert_10", "author_rating"]].mean()[counts >= 3]
    r_movie, _ = stats.pearsonr(movie_avg["bert_10"], movie_avg["author_rating"])
    print(f"    Movie level ({len(movie_avg)} movies with 3+ rated reviews): r = {r_movie:.2f}")

    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(rated["author_rating"] + rng.uniform(-0.25, 0.25, len(rated)),
               rated["bert_10"] + rng.uniform(-0.25, 0.25, len(rated)), alpha=0.25, s=12)
    ax.plot([1, 10], [1, 10], ls="--", c="gray", lw=1, label="perfect agreement")
    ax.set_xlabel("Reviewer's rating (1–10)")
    ax.set_ylabel("BERT sentiment (rescaled to 1–10)")
    ax.set_title(f"Review sentiment vs. reviewer rating (r = {r:.2f}, n = {len(rated):,})")
    ax.legend()
    save(fig, "1_sentiment_vs_rating.png")
    return r, r_movie


def by_genre(df: pd.DataFrame) -> pd.DataFrame:
    table = (df.groupby("genre")
               .agg(avg_sentiment=("bert_10", "mean"),
                    avg_rating=("author_rating", "mean"),
                    reviews=("review_id", "count"))
               .sort_values("avg_sentiment", ascending=False))
    print("\n[2] Average sentiment and rating by genre (1–10)")
    print(table.round(2).to_string())

    ax = table[["avg_sentiment", "avg_rating"]].sort_values("avg_sentiment").plot.barh(figsize=(8, 8), width=0.8)
    ax.set_xlabel("Average score (1–10)")
    ax.set_ylabel("")
    ax.set_title("Average review sentiment and rating by genre")
    ax.legend(["BERT sentiment", "Reviewer rating"], loc="lower right")
    save(ax.figure, "2_sentiment_by_genre.png")
    return table


def success_vs_failure(reviews: pd.DataFrame) -> tuple:
    movies = (reviews.groupby(["movie_id", "title", "budget", "revenue"])
                     .agg(avg_sentiment=("bert_10", "mean"), avg_rating=("author_rating", "mean"))
                     .reset_index())
    movies = movies[(movies["budget"] > 0) & (movies["revenue"] > 0)].copy()
    movies["outcome"] = np.where(movies["revenue"] > movies["budget"], "Success", "Failure")

    print("\n[3] Box-office success (revenue > budget) vs. failure")
    print(movies.groupby("outcome")[["avg_sentiment", "avg_rating"]].agg(["mean", "count"]).round(2).to_string())

    succ = movies.loc[movies["outcome"] == "Success", "avg_sentiment"]
    fail = movies.loc[movies["outcome"] == "Failure", "avg_sentiment"]
    t, p = stats.ttest_ind(succ, fail, equal_var=False)
    print(f"    Welch t-test on average sentiment: t = {t:.2f}, p = {p:.3f}")

    means = movies.groupby("outcome")[["avg_sentiment", "avg_rating"]].mean().reindex(["Success", "Failure"])
    ax = means.plot.bar(figsize=(6, 5), rot=0)
    ax.set_ylabel("Average score (1–10)")
    ax.set_xlabel("")
    ax.set_title("Reviews of box-office successes vs. failures")
    ax.legend(["BERT sentiment", "Reviewer rating"])
    save(ax.figure, "3_success_vs_failure.png")
    return succ.mean(), fail.mean(), p


def save(fig, name: str):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"    Saved {path}")


# ---------- Main ----------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refresh", action="store_true", help="ignore the cached CSV and re-collect data")
    args = parser.parse_args()

    if os.path.exists(CACHE_PATH) and not args.refresh:
        df = pd.read_csv(CACHE_PATH)
        print(f"Loaded cached results from {CACHE_PATH} (use --refresh to re-collect)")
    else:
        device = pick_device()
        print(f"Using device: {device}")
        df = build_dataset(TMDB(load_api_key()), SentimentScorer(device))
        df.to_csv(CACHE_PATH, index=False)
        print(f"Saved results to {CACHE_PATH}")

    reviews = df.drop_duplicates("review_id")  # a review appears once per genre its movie is in
    print(f"\n{len(reviews):,} unique reviews of {reviews['movie_id'].nunique():,} movies "
          f"across {df['genre'].nunique()} genres")

    r, r_movie = sentiment_vs_rating(reviews)
    genres = by_genre(df)
    succ, fail, p = success_vs_failure(reviews)

    print("\n===== Summary =====")
    print(f"Reviews scored:          {len(reviews):,}")
    print(f"Movies:                  {reviews['movie_id'].nunique():,}")
    print(f"Genres:                  {df['genre'].nunique()}")
    print(f"Sentiment vs. rating r:  {r:.2f} (review level), {r_movie:.2f} (movie level)")
    print(f"Most / least positive:   {genres.index[0]} / {genres.index[-1]}")
    print(f"Success vs. failure:     {succ:.2f} vs. {fail:.2f} sentiment (p = {p:.3f})")


if __name__ == "__main__":
    main()
