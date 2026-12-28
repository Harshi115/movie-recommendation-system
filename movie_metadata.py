"""Movie metadata adapters; independent of Streamlit for offline tests."""
from __future__ import annotations

import re
from urllib.parse import quote, urlparse

import requests

TMDB_BASE = "https://image.tmdb.org/t/p/w500"
WIKI_AGENT = "CineScope/2.1 (https://github.com/Harshi115/movie-recommendation-system; contact via GitHub issues)"

def fetch_tmdb(movie_id: int, key: str) -> dict:
    if not key:
        return {}
    try:
        response = requests.get(
            f"https://api.themoviedb.org/3/movie/{movie_id}",
            params={"api_key":key,"language":"en-US"},timeout=(3,5),
        )
        response.raise_for_status()
        data = response.json()
        return {
            "poster": TMDB_BASE + data["poster_path"] if data.get("poster_path") else None,
            "overview": data.get("overview"),"rating": data.get("vote_average"),
            "year": (data.get("release_date") or "")[:4], "runtime": data.get("runtime"),
            "genres": ", ".join(g["name"] for g in data.get("genres",[]) if g.get("name")),
            "source": "TMDB", "url":f"https://www.themoviedb.org/movie/{movie_id}",
        }
    except (requests.RequestException, ValueError, TypeError, KeyError):
        return {}


def normalize_title(title: str) -> str:
    title = re.sub(r"\s*\((?:\d{4}\s+)?(?:[a-z][\w-]*\s+){0,4}(?:film|movie)\)\s*$","",title,flags=re.I)
    return re.sub(r"[^\w]+","",title.casefold())


def wiki_image(value) -> str | None:
    """Accept only Wikimedia-hosted image URLs returned by the metadata API."""
    if not isinstance(value,str):
        return None
    try:
        url=urlparse(value)
        if url.scheme=="https" and url.hostname in {"upload.wikimedia.org","commons.wikimedia.org"} and not url.username and not url.password:
            return value
    except ValueError:
        pass
    return None


def wiki_summary(article: str, title: str) -> dict:
    """Second keyless artwork path: the exact film article's REST summary."""
    try:
        result=requests.get(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote(article.replace(' ','_'),safe='')}",
            headers={"User-Agent":WIKI_AGENT},timeout=(3,5),
        )
        result.raise_for_status()
        data=result.json()
        extract=data.get("extract","")
        if normalize_title(data.get("title",""))!=normalize_title(title):
            return {}
        if data.get("type")=="disambiguation" or not re.search(r"\b(film|movie|cinema)\b",extract,flags=re.I):
            return {}
        poster=wiki_image(data.get("thumbnail",{}).get("source")) or wiki_image(data.get("originalimage",{}).get("source"))
        return {"poster":poster,"overview":extract,"source":"Wikipedia","url":data.get("content_urls",{}).get("desktop",{}).get("page")}
    except (requests.RequestException, ValueError, TypeError, KeyError):
        return {}


def fetch_wikipedia(title: str) -> dict:
    """Use matching film articles, trying both MediaWiki page images and REST summaries."""
    try:
        response = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action":"query","generator":"search","gsrsearch":f'intitle:"{title}" film',
                "gsrlimit":8,"prop":"pageimages|extracts|info","piprop":"thumbnail|original",
                "pithumbsize":500,"pilicense":"any","exintro":1,"explaintext":1,"exsentences":3,
                "inprop":"url","format":"json","formatversion":2,
            },
            headers={"User-Agent":WIKI_AGENT},timeout=(3,5),
        )
        response.raise_for_status()
        for item in response.json().get("query",{}).get("pages",[]):
            article=item.get("title","")
            if normalize_title(article) != normalize_title(title):
                continue
            summary=item.get("extract","")
            if not re.search(r"\b(film|movie|cinema)\b",summary,flags=re.I):
                continue
            poster=wiki_image(item.get("thumbnail",{}).get("source")) or wiki_image(item.get("original",{}).get("source"))
            details={"poster":poster,"overview":summary,"source":"Wikipedia","url":item.get("fullurl")}
            if not poster:
                extra=wiki_summary(article,title)
                if extra.get("poster"):
                    details["poster"]=extra["poster"]
                if not details["overview"] and extra.get("overview"):
                    details["overview"]=extra["overview"]
            return details
    except (requests.RequestException, ValueError, TypeError, KeyError):
        pass
    return wiki_summary(title,title)


def fetch_details(movie_id: int, title: str, api_key: str) -> dict:
    tmdb = fetch_tmdb(movie_id, api_key)
    if tmdb.get("poster"):
        return tmdb
    wiki = fetch_wikipedia(title)
    if tmdb:
        # Retain TMDB metadata; do not present ambiguous results as factual.
        if wiki.get("poster"):
            tmdb["poster"] = wiki["poster"]
            tmdb["art_source"] = "Wikipedia"
        return tmdb
    return wiki


