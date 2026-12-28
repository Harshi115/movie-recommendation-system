# CineScope — Movie Recommendation System

A movie discovery app built with Python, Streamlit and the TMDB 5000 movie metadata dataset. CineScope recommends films from story, genre, cast, keywords and crew tags without requiring a login or user-rating history.

**Live app:** [Open CineScope](https://movie-recommendation-system-yrehjy4lkuawzedbt2icug.streamlit.app/)

## Features

- Choose one, two or three favorite titles from the 4,800-movie catalog.
- Rank related movies using a sparse TF-IDF index and mean cosine similarity.
- Filter by theme keywords and select how many matches to display.
- See a transparent similarity score and the actual shared tag terms behind each match.
- Discover random movie selections by theme, save movies to a session watchlist and mark them as watched.
- Export recommendations or the watchlist as CSV.
- Optional TMDB or Wikipedia artwork and details, with readable offline fallbacks.
- Responsive Streamlit layout, dark cinema-inspired theme and no new required dependencies.

## Quick start

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL Streamlit prints. The catalog is included in the repo.

### Optional movie metadata

Set a TMDB API key in your environment or in the gitignored file `.streamlit/secrets.toml`:

```toml
TMDB_API_KEY = "your-key-here"
```

Without a key, Wikipedia is queried only for matching film articles. Missing/unavailable artwork gets a local visual fallback. The sidebar can turn off online metadata entirely. Recommendations use the local catalog in every case. Networking is bounded and public metadata is cached; a failed metadata request does not prevent recommendations.

## Recommendation model

1. Load and deduplicate the original dataset: `movie_id`, `title`, and pre-stemmed combined metadata tags.
2. Build a cached sparse, L2-normalized TF-IDF matrix using up to 15,000 unigram/bigram terms.
3. Compute a mean seed profile for the selected movies. Dot products with normalized candidate rows yield mean cosine similarity to the seeds.
4. Exclude all selected titles, filter candidates by optional theme keywords, and rank positive scores.
5. Explain recommendations by the strongest shared weighted tag features.

The theme filter matches metadata keywords rather than official genre classifications. A score measures content similarity, **not accuracy, probability of enjoyment, or a third-party rating**. Shared keyword explanations can contain stems from the original preprocessing.

## Project structure

```
app.py                       Streamlit interface, metadata and watchlist
recommendation.py            sparse content index and ranking
data/movie_dict.pkl          original catalog with movie IDs, titles and tags
tests/test_recommendation.py offline ranking and model regression tests
.streamlit/config.toml       dark cinema theme
legacy/                      prior login/register prototype (not active)
requirements.txt
```

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests cover exclusion of seed titles, stable rankings, multi-title queries, eligibility filters, shared-tag explanations and edge cases. No API key or internet is needed for the tests.

## Deployment and storage

Run `app.py` on Streamlit Community Cloud or with `streamlit run app.py --server.address 0.0.0.0` on a Python host. The watchlist exists in Streamlit session state, not a database; export it before closing the session.

## Credits

Dataset: [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata). Online movie metadata and artwork: [TMDB](https://www.themoviedb.org/) and [Wikipedia](https://en.wikipedia.org/). This product uses the TMDB API but is not endorsed or certified by TMDB.
