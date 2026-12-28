"""Ranking helpers for the movie recommender (no UI or API dependencies)."""

from collections.abc import Sequence


def rank_similar_indices(scores: Sequence[float], selected_index: int, count: int) -> list[int]:
    """Return up to count row indices, excluding the selected movie explicitly.

    Equal scores retain dataset order. The selected movie need not have the
    highest score (for example, when its tag vector is empty).
    """
    if count <= 0:
        return []
    ranked = sorted(
        ((index, score) for index, score in enumerate(scores) if index != selected_index),
        key=lambda item: item[1],
        reverse=True,
    )
    return [index for index, _ in ranked[:count]]


# The application uses a normalized sparse TF-IDF index rather than materializing
# an N x N similarity matrix, so memory grows with the nonzero tag features.
from dataclasses import dataclass
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

THEMES = {
    "Any theme": frozenset(),
    "Action & adventure": frozenset({"action", "adventur", "fight", "mission", "battl"}),
    "Sci-fi & fantasy": frozenset({"sciencefict", "sciencefiction", "fantasi", "alien", "space", "futur", "robot"}),
    "Horror & suspense": frozenset({"horror", "thriller", "ghost", "haunt", "monster", "supernatur"}),
    "Crime & mystery": frozenset({"crime", "mysteri", "murder", "detect", "detective", "heist"}),
    "Romance & feel-good": frozenset({"romanc", "love", "romant", "relationship", "friendship"}),
    "Comedy & family": frozenset({"comedi", "funni", "famili", "anim", "children", "humor"}),
}


@dataclass(frozen=True)
class MovieMatch:
    index: int
    score: float
    shared_terms: tuple[str, ...]


def theme_matches(tags: str, theme: str) -> bool:
    """Match *dataset keywords*, not verified genre classifications."""
    keywords = THEMES.get(theme, frozenset())
    return not keywords or bool(keywords.intersection(re.findall(r"[a-z0-9]+", tags.lower())))


def fit_content_index(tags: Sequence[str]):
    """Fit the vectorizer using the existing stemmed metadata corpus."""
    vectorizer = TfidfVectorizer(
        max_features=15_000, stop_words="english", ngram_range=(1, 2),
        sublinear_tf=True, dtype=np.float32,
    )
    matrix = vectorizer.fit_transform(tags).tocsr()
    return matrix, vectorizer.get_feature_names_out()


def recommend_matches(matrix, features, seed_indices: Sequence[int], count: int = 8,
                      eligible: Sequence[bool] | None = None,
                      minimum_score: float = 0.0, diversity: float = 0.0) -> list[MovieMatch]:
    """Rank by mean cosine similarity to 1+ seed movies; exclude every seed.

    TF-IDF rows are L2-normalized. A sparse mean preference vector therefore
    produces the average cosine similarity to each selected title. No score
    is a probability or a measure of prediction accuracy. Match explanations
    are the most heavily weighted shared features of the candidate and seed
    profile, taken directly from the existing dataset.
    """
    if count <= 0 or matrix.shape[0] == 0:
        return []
    seeds = tuple(dict.fromkeys(int(i) for i in seed_indices))
    if not seeds:
        return []
    if any(i < 0 or i >= matrix.shape[0] for i in seeds):
        raise IndexError("Seed index does not exist in the catalog")
    if eligible is not None and len(eligible) != matrix.shape[0]:
        raise ValueError("Eligibility mask must match catalog size")
    profile = np.asarray(matrix[list(seeds)].mean(axis=0)).ravel()
    scores = np.asarray(matrix @ profile).ravel()
    seed_set = set(seeds)
    candidates = [
        i for i, score in enumerate(scores)
        if i not in seed_set and score > 0 and score >= minimum_score
        and (eligible is None or eligible[i])
    ]
    candidates.sort(key=lambda i: (-float(scores[i]), i))
    # Optional diversity reranking: balance relevance with avoiding near-duplicate
    # results. Scores shown to the user remain the original cosine similarities.
    selected = candidates[:count]
    if diversity and candidates:
        weight = float(np.clip(diversity, 0.0, 1.0))
        pool = np.asarray(candidates[:max(150, count)],dtype=int)
        relevance = scores[pool] / max(float(scores[pool[0]]), 1e-9)
        max_overlap = np.zeros(len(pool),dtype=float)
        available = np.ones(len(pool),dtype=bool)
        selected = []
        for _ in range(min(count,len(pool))):
            priority = (1-weight)*relevance - weight*max_overlap
            priority[~available] = -np.inf
            pos = int(np.argmax(priority))
            chosen = int(pool[pos])
            selected.append(chosen)
            available[pos] = False
            overlap = (matrix[pool] @ matrix[chosen].T).toarray().ravel()
            max_overlap = np.maximum(max_overlap,overlap)
    results = []
    for i in selected:
        row = matrix.getrow(i)
        weights = row.data * profile[row.indices]
        ranked = sorted(
            ((float(w), str(features[j])) for j, w in zip(row.indices, weights) if w > 0),
            key=lambda pair: (-pair[0], pair[1]),
        )
        terms = []
        for _, term in ranked:
            if not any(term in other.split() or other in term.split() for other in terms):
                terms.append(term)
            if len(terms) == 4:
                break
        results.append(MovieMatch(i, float(np.clip(scores[i], 0.0, 1.0)), tuple(terms)))
    return results


def compare_movies(matrix, features, first: int, second: int) -> MovieMatch:
    """Compute a direct pairwise cosine score and highest-weight shared tags."""
    if first < 0 or second < 0 or first >= matrix.shape[0] or second >= matrix.shape[0]:
        raise IndexError("Movie index does not exist")
    a,b = matrix.getrow(first),matrix.getrow(second)
    overlap = a.multiply(b).tocsr()
    order = sorted(zip(overlap.indices,overlap.data),key=lambda pair:(-float(pair[1]),str(features[pair[0]])))
    terms = tuple(str(features[j]) for j,w in order[:6] if w > 0)
    return MovieMatch(second,float(np.clip(overlap.sum(),0.0,1.0)),terms)


def parse_watchlist_rows(rows, known_ids: set[int], titles_by_id: dict[int,str]):
    """Validate imported CSV rows and return local catalog IDs with watched flags."""
    from collections import defaultdict
    ids_by_title = defaultdict(list)
    for mid,title in titles_by_id.items():
        ids_by_title[str(title).casefold().strip()].append(mid)
    result = {}
    skipped = 0
    for row in rows:
        title = str(row.get("Title","")).strip()
        raw = str(row.get("TMDB ID","")).strip()
        match = re.fullmatch(r"(?:https://www\.themoviedb\.org/movie/)?(\d+)(?:\.0)?",raw)
        if not match:
            match = re.fullmatch(r"https://www\.themoviedb\.org/movie/(\d+)/?",str(row.get("TMDB","")).strip())
        mid = int(match.group(1)) if match else None
        if mid is None:
            found = ids_by_title.get(title.casefold(),[])
            mid = found[0] if len(found)==1 else None
        if mid not in known_ids:
            skipped += 1
            continue
        result[mid] = str(row.get("Status","")).strip().casefold()=="watched"
    return result,skipped
