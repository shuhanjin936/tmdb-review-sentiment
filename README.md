# TMDB Review Sentiment Analysis 

**Do the words in a movie review match the score the reviewer gave it?**

A Python pipeline that pulls movie reviews from the TMDB API, scores each review's text with a BERT sentiment model, and compares that score with the reviewer's own 1–10 rating, overall, by genre, and for box-office successes vs. failures.

## At a glance

| | |
|---|---|
| **Data** | 1,216 reviews of 192 popular movies across all 19 TMDB genres |
| **Model** | BERT ([`nlptown/bert-base-multilingual-uncased-sentiment`](https://huggingface.co/nlptown/bert-base-multilingual-uncased-sentiment)), 1–5 stars rescaled to 1–10 |
| **Main finding** | Text sentiment tracks reviewer ratings closely: **r = 0.67** across 1,058 rated reviews (r = 0.68 at the movie level) |
| **Twist** | Text sentiment comes out *lower* than the reviewer's rating in **all 19 genres**, by about half a point on average |
| **Box office** | Successes drew slightly warmer reviews than failures (6.78 vs. 6.27), but the difference is **not significant** (p = 0.21) |
| **Stack** | Python, TMDB REST API, Hugging Face Transformers, PyTorch, pandas, matplotlib, SciPy |

![Review sentiment vs. reviewer rating](figures/1_sentiment_vs_rating.png)

## Pipeline

```
TMDB API ──► 19 genres ──► 20 most popular movies each ──► up to 20 reviews each
                                    │                              │
                                    ▼                              ▼
                          budget & revenue (by ID)      BERT scores text (1–5 stars)
                                    │                              │
                                    └──────────► pandas ◄──────────┘
                                                   │
                          correlation · genre averages · Welch t-test · charts
```

Each movie is fetched and scored once, even when it belongs to several genres. Results are cached to `movie_sentiment_results.csv`, so the analysis re-runs in seconds.

## Results

### 1. Sentiment vs. rating
Across the 1,058 reviews that carry a rating, BERT's reading of the text correlates **r = 0.67** with the score the reviewer gave (p < 0.001). Averaging by movie (133 movies with 3+ rated reviews) gives r = 0.68. The words and the numbers mostly agree, but far from perfectly.

### 2. By genre
![Sentiment and rating by genre](figures/2_sentiment_by_genre.png)

| Most positive text | Sentiment | Least positive text | Sentiment |
|---|---|---|---|
| Family | 7.19 | Action | 6.34 |
| Romance | 7.16 | Thriller | 6.36 |
| Drama | 7.15 | Science Fiction | 6.51 |

Feel-good genres draw the warmest language. Action, thrillers, and sci-fi draw the coolest. In every genre, the reviewer's rating is higher than what their writing suggests. TV Movie technically ranks last (6.11), but it has only 11 reviews, so it's left out of the comparison above.

### 3. Box-office success vs. failure
![Successes vs. failures](figures/3_success_vs_failure.png)

| Outcome (revenue vs. budget) | Movies | Avg. sentiment | Avg. rating |
|---|---|---|---|
| Success | 143 | 6.78 | 7.32 |
| Failure | 19 | 6.27 | 7.11 |

Successful movies got somewhat warmer reviews, but a Welch t-test finds the gap isn't significant (t = 1.29, p = 0.21). With only 19 failures among popular movies, this sample can't tell whether review tone relates to box-office performance.

## Limitations
- **Domain mismatch:** the BERT model was trained on product reviews, not film criticism, so it may misread plot summaries or sarcasm as sentiment.
- **Coarse scores:** the model picks one of 5 star levels, so rescaled scores fall on just five values (1, 3.25, 5.5, 7.75, 10). This caps how closely they can match a 10-point rating.
- **Long reviews are truncated:** BERT reads at most 512 tokens.
- **Who writes reviews:** TMDB reviewers are self-selected enthusiasts, and "popular" movies are mostly profitable ones (143 of 162 with financial data).

## How to run

```bash
pip install -r requirements.txt
cp .env.example .env               # then paste your TMDB API key into .env
python tmdb_sentiment.py           # uses the cached CSV if present
python tmdb_sentiment.py --refresh # re-download and re-score everything
```

Get a free API key at [themoviedb.org/settings/api](https://www.themoviedb.org/settings/api). A GPU (CUDA or Apple Silicon) speeds up scoring but isn't required. Charts are saved to `figures/`.

## Files
| File | What it is |
|---|---|
| `tmdb_sentiment.py` | The full pipeline: data collection, scoring, analysis, charts |
| `movie_sentiment_results.csv` | One row per genre × review: IDs, budget, revenue, reviewer rating, BERT score (no review text) |
| `figures/` | The three charts above |
| `requirements.txt` | Python dependencies |
| `.env.example` | Template for your API key (the real `.env` is git-ignored) |

## Credits
This product uses the TMDB API but is not endorsed or certified by TMDB. Movie data from [The Movie Database (TMDB)](https://www.themoviedb.org/).

Author: Shuhan Jin
