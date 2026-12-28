"""CineScope: content-based movie discovery with optional online metadata."""
from __future__ import annotations

import html
import os
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from recommendation import THEMES, fit_content_index, recommend_matches, theme_matches

st.set_page_config(page_title="CineScope | Movie discovery", page_icon="🎬", layout="wide", initial_sidebar_state="collapsed")
DATA_PATH = Path(__file__).parent / "data" / "movie_dict.pkl"
TMDB_BASE = "https://image.tmdb.org/t/p/w500"
WIKI_AGENT = "CineScope/2.0 (https://github.com/Harshi115/movie-recommendation-system; contact via GitHub issues)"

CSS = """
<style>
[data-testid="stAppViewContainer"]{background:radial-gradient(ellipse at 88% 0%,#342448 0,transparent 36%),#100e1c;color:#f4f0ff}
[data-testid="stHeader"]{background:rgba(16,14,28,.9)}
[data-testid="stSidebar"]{background:#171425}
[data-testid="stMainBlockContainer"],.block-container{max-width:1240px;padding-top:3rem;padding-bottom:3rem}
h1,h2,h3{letter-spacing:-.035em}
[data-testid="stMarkdownContainer"] p{color:#cbc3df}
.cine-hero{position:relative;overflow:hidden;display:flex;justify-content:space-between;align-items:center;gap:24px;padding:38px 36px;margin:0 0 24px;background:radial-gradient(ellipse at 85% 35%,#674073 0,transparent 49%),linear-gradient(115deg,#28213f,#24172e 72%);border:1px solid #463453;border-radius:21px}
.cine-hero h1{font-size:clamp(2.2rem,5.3vw,4rem);line-height:1.06;margin:0 0 13px;color:#fff}
.cine-hero p{font-size:1.04rem;max-width:550px;margin:0;color:#ddcfe9!important;line-height:1.6}
.cine-kicker{font-size:.77rem;letter-spacing:.14em;font-weight:750;text-transform:uppercase;color:#f6b78c;margin-bottom:12px}
.cine-metrics{display:flex;gap:9px;flex-wrap:wrap;margin-top:22px}
.cine-metrics span{border:1px solid #76557c;border-radius:999px;padding:7px 12px;color:#f6eafc;font-size:.8rem}
.film-mark{width:164px;height:190px;flex-shrink:0;position:relative;transform:rotate(12deg);background:linear-gradient(135deg,#c87592,#754cab 72%);border:9px solid #30223c;border-radius:19px;box-shadow:18px 19px 0 #1e172d,0 24px 48px #100d1988;display:grid;place-items:center}
.film-mark:before,.film-mark:after{content:"";position:absolute;top:4px;bottom:4px;width:10px;background:repeating-linear-gradient(180deg,#342640 0 11px,transparent 11px 22px);border-radius:3px}
.film-mark:before{left:3px}.film-mark:after{right:3px}.film-mark span{font-size:60px;color:#ffebdb;text-shadow:0 4px 15px #422458;transform:rotate(-12deg)}
[data-testid="stVerticalBlockBorderWrapper"]{border-color:#3b314e!important}
[data-testid="stContainer"]{border-color:#3b314e!important}
[data-testid="stImage"] img{width:100%;aspect-ratio:2/3;object-fit:cover;border-radius:11px}
.poster-fallback{aspect-ratio:2/3;border-radius:11px;display:flex;flex-direction:column;justify-content:flex-end;padding:18px;position:relative;overflow:hidden;background:radial-gradient(circle at 76% 20%,var(--end),transparent 47%),linear-gradient(155deg,var(--start),#1a1428);border:1px solid #55445d;box-sizing:border-box}
.poster-fallback:before{content:"";position:absolute;width:82%;height:53%;border:1px solid #ffffff48;border-radius:50%;top:6%;left:9%;transform:rotate(-28deg)}
.poster-fallback:after{content:"";position:absolute;width:52%;aspect-ratio:1;border-radius:50%;border:1px solid #ffffff40;top:17%;left:24%}
.poster-fallback small{position:relative;font-size:10px;color:#eee4f0;text-transform:uppercase;letter-spacing:.13em}
.poster-fallback strong{position:relative;color:#fff;font-size:clamp(1.05rem,1.8vw,1.55rem);line-height:1.2;overflow-wrap:anywhere;text-shadow:0 2px 7px #161021;margin:7px 0}
.movie-score{font-size:.77rem;color:#f8bf9e;background:#452b3d;display:inline-block;padding:5px 9px;border-radius:6px;margin-bottom:3px;font-weight:700}
.movie-heading{font-size:1.05rem;line-height:1.35;font-weight:750;margin:.2rem 0;min-height:2.7em;color:#fff;overflow-wrap:anywhere}
[data-testid="stButton"] button,[data-testid="stFormSubmitButton"] button{border-radius:9px;font-weight:650}
button[data-testid="stBaseButton-primary"],button[data-testid="stBaseButton-primaryFormSubmit"],button[kind="primary"],button[kind="primaryFormSubmit"]{color:#241528!important}
button[data-testid="stBaseButton-primary"] p,button[data-testid="stBaseButton-primaryFormSubmit"] p,button[kind="primary"] p,button[kind="primaryFormSubmit"] p{color:#241528!important;font-weight:750}
div[data-testid="stRadio"] [role="radiogroup"]{gap:12px}
[data-testid="stMetricValue"]{color:#f6b78c}
@media(max-width:768px){.cine-hero{padding:24px 20px}.film-mark{display:none}.cine-hero h1{font-size:2.12rem}.block-container{padding-top:2rem}.movie-heading{min-height:0}}
</style>
"""


def get_api_key() -> str:
    """Environment first; absence of a secrets.toml file is normal."""
    if os.environ.get("TMDB_API_KEY"):
        return os.environ["TMDB_API_KEY"]
    try:
        return str(st.secrets.get("TMDB_API_KEY", ""))
    except Exception:
        return ""


@st.cache_data(show_spinner=False)
def load_movies():
    movies = pd.DataFrame(pd.read_pickle(DATA_PATH))
    movies = movies.dropna(subset=["movie_id", "title", "tags"]).drop_duplicates(subset="movie_id").reset_index(drop=True)
    movies["movie_id"] = movies["movie_id"].astype(int)
    movies["tags"] = movies["tags"].astype(str)
    return movies


@st.cache_resource(show_spinner=False)
def load_index(tags: tuple[str, ...]):
    return fit_content_index(tags)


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
    title = re.sub(r"\s*\((?:\d{4}\s+)?(?:film|movie)\)\s*$","",title,flags=re.I)
    return re.sub(r"[^\w]+","",title.casefold())


def fetch_wikipedia(title: str) -> dict:
    """Use only matching film articles. Never substitute a similarly named movie."""
    try:
        response = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action":"query","generator":"search","gsrsearch":f'intitle:"{title}" film',
                "gsrlimit":4,"prop":"pageimages|extracts|info","piprop":"thumbnail",
                "pithumbsize":500,"pilicense":"any","exintro":1,"explaintext":1,"exsentences":3,
                "inprop":"url","format":"json","formatversion":2,
            },
            headers={"User-Agent":WIKI_AGENT},timeout=(3,5),
        )
        response.raise_for_status()
        for item in response.json().get("query",{}).get("pages",[]):
            if normalize_title(item.get("title","")) != normalize_title(title):
                continue
            summary = item.get("extract","")
            if not re.search(r"\b(film|movie|cinema)\b", summary, flags=re.I):
                continue
            return {"poster":item.get("thumbnail",{}).get("source"),"overview":summary,
                    "source":"Wikipedia","url":item.get("fullurl")}
    except (requests.RequestException, ValueError, TypeError, KeyError):
        pass
    return {}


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


@st.cache_data(ttl=12*3600,show_spinner=False)
def fetch_batch(items: tuple[tuple[int,str],...], api_key: str):
    with ThreadPoolExecutor(max_workers=4) as pool:
        details = list(pool.map(lambda item:fetch_details(item[0],item[1],api_key),items))
    return {item[0]:info for item,info in zip(items,details)}


def set_watchlist(mid: int):
    saved = st.session_state.watchlist
    if mid in saved:
        del saved[mid]
    else:
        saved[mid] = False


def toggle_watched(mid: int):
    if mid in st.session_state.watchlist:
        st.session_state.watchlist[mid] = not st.session_state.watchlist[mid]


def use_as_seed(mid: int):
    st.session_state.picked = [mid]
    st.session_state.query = ((mid,),st.session_state.num_results,"Any theme")
    st.session_state.rec_theme = "Any theme"
    st.session_state.view = "Find similar"


def movie_art(movie_id: int, title: str, details: dict):
    if details.get("poster"):
        st.image(details["poster"],use_container_width=True)
    else:
        palette=[("#442c67","#a25377"),("#143b4a","#367c8b"),("#412b50","#b46d4d"),("#292f58","#7556a8")]
        start,end=palette[movie_id%len(palette)]
        st.markdown(f'<div class="poster-fallback" style="--start:{start};--end:{end}"><small>Artwork unavailable</small><strong>{html.escape(title)}</strong></div>',unsafe_allow_html=True)


def render_card(row, details: dict, prefix: str, match=None, watch_page=False):
    mid,title=int(row.movie_id),str(row.title)
    with st.container(border=True):
        movie_art(mid,title,details)
        if match:
            st.markdown(f'<span class="movie-score">{match.score*100:.1f}% cosine similarity</span>',unsafe_allow_html=True)
        st.markdown(f'<div class="movie-heading">{html.escape(title)}</div>',unsafe_allow_html=True)
        meta=[]
        if details.get("year"):meta.append(details["year"])
        if details.get("rating") is not None:meta.append(f'★ {details["rating"]:.1f}/10')
        if details.get("runtime"):meta.append(f'{details["runtime"]} min')
        if meta:st.caption(" · ".join(meta))
        if details.get("genres"):st.caption(details["genres"])
        if match or details.get("overview"):
            with st.expander("Why this match?" if match else "Movie overview"):
                if match:
                    if match.shared_terms:
                        st.write("Shared dataset keywords: "+", ".join(match.shared_terms))
                    st.caption("Cosine similarity of TF-IDF tags; not a predicted rating.")
                if details.get("overview"):st.write(details["overview"])
        saved=mid in st.session_state.watchlist
        st.button("✓ Saved · remove" if saved else "＋ Add to watchlist",key=f"{prefix}-save-{mid}",
                  on_click=set_watchlist,args=(mid,),use_container_width=True)
        if watch_page and saved:
            watched=st.session_state.watchlist[mid]
            st.button("✓ Watched · undo" if watched else "Mark watched",key=f"{prefix}-watched-{mid}",
                      on_click=toggle_watched,args=(mid,),use_container_width=True)
        st.button("Find similar",key=f"{prefix}-seed-{mid}",on_click=use_as_seed,args=(mid,),use_container_width=True)
        source=details.get("source") or "TMDB"
        st.markdown(f"[Details on {source}]({details.get('url') or f'https://www.themoviedb.org/movie/{mid}'})")
        if details.get("art_source"):st.caption("Artwork: "+details["art_source"])


def render_grid(movies,indices,api_key,prefix,matches=None,watch_page=False):
    if not indices:
        st.info("No movies match this selection. Try a different theme or title.")
        return
    items=tuple((int(movies.iloc[i].movie_id),str(movies.iloc[i].title)) for i in indices)
    details=fetch_batch(items,api_key) if st.session_state.online else {}
    for start in range(0,len(indices),4):
        columns=st.columns(4)
        for offset,i in enumerate(indices[start:start+4]):
            with columns[offset]:
                row=movies.iloc[i]
                match=matches[start+offset] if matches is not None else None
                render_card(row,details.get(int(row.movie_id),{}),prefix,match,watch_page)


def main():
    st.markdown(CSS,unsafe_allow_html=True)
    try:
        movies=load_movies()
    except (OSError,ValueError,KeyError) as exc:
        st.error("The local movie dataset is unavailable or invalid. Check data/movie_dict.pkl.")
        st.stop()
    if movies.empty:
        st.error("The movie catalog is empty.")
        st.stop()
    id_to_index={int(mid):i for i,mid in enumerate(movies.movie_id)}
    titles=dict(zip(movies.movie_id,movies.title))
    duplicates=Counter(titles.values())
    def title_for(mid):
        title=titles.get(mid,str(mid))
        return title if duplicates[title]==1 else f"{title} (TMDB {mid})"
    options=sorted(titles,key=lambda mid:title_for(mid).casefold())
    default_ids=tuple(int(mid) for mid,title in titles.items() if title in {"Inception","Interstellar"}) or (int(movies.iloc[0].movie_id),)
    st.session_state.setdefault("query",(default_ids[:2],8,"Any theme"))
    current_seeds,current_count,current_theme=st.session_state.query
    for key,value in {
        "view":"Find similar","picked":list(current_seeds),
        "num_results":current_count,"rec_theme":current_theme,"watchlist":{},"discover_theme":"Any theme",
        "discover_ids":[],"online":True,
    }.items():
        st.session_state.setdefault(key,value)

    api_key=get_api_key()
    st.markdown(f'''
    <div class="cine-hero"><div><div class="cine-kicker">CineScope · Movie discovery</div>
    <h1>Find your next favorite film.</h1><p>Choose movies you love, discover similar stories, and build a watchlist that is yours.</p>
    <div class="cine-metrics"><span>{len(movies):,} movies</span><span>TF-IDF + cosine similarity</span><span>No account required</span></div></div>
    <div class="film-mark" aria-hidden="true"><span>▶</span></div></div>
    ''',unsafe_allow_html=True)
    st.radio("Navigate CineScope",["Find similar","Discover","Watchlist"],horizontal=True,key="view",label_visibility="collapsed")
    with st.sidebar:
        st.header("CineScope")
        st.toggle("Load online artwork & details",key="online",help="Turn off external metadata requests for a faster, fully local recommendation experience.")
        st.caption("TMDB metadata enabled." if api_key else "Wikipedia metadata when available. A TMDB API key is optional.")
        st.metric("Watchlist",len(st.session_state.watchlist))
        st.markdown("[Project source](https://github.com/Harshi115/movie-recommendation-system)")
    view=st.session_state.view
    if view=="Find similar":
        st.subheader("What's your taste?")
        with st.form("movie-preferences"):
            c1,c2,c3=st.columns([2.1,1,1])
            with c1:
                picked=st.multiselect("Choose up to 3 favorite movies",options,format_func=title_for,max_selections=3,key="picked")
            with c2:
                theme=st.selectbox("Theme preference",list(THEMES),key="rec_theme",help="Matches the original stemmed dataset keywords, not verified genres.")
            with c3:
                number=st.slider("Number of matches",4,12,step=4,key="num_results")
            submit=st.form_submit_button("Find my matches",type="primary",use_container_width=True)
        if submit:
            if picked:st.session_state.query=(tuple(int(mid) for mid in picked),number,theme)
            else:
                st.session_state.query=((),number,theme)
        seeds,number,theme=st.session_state.query
        if not seeds:
            st.info("Choose at least one movie to discover matches.")
        else:
            with st.spinner("Finding movies with similar stories…"):
                matrix,features=load_index(tuple(movies.tags))
                eligible=[theme_matches(tags,theme) for tags in movies.tags] if theme!="Any theme" else None
                matches=recommend_matches(matrix,features,[id_to_index[mid] for mid in seeds if mid in id_to_index],number,eligible)
            st.subheader("Your recommendations")
            st.caption("Based on "+", ".join(title_for(mid) for mid in seeds)+(f" · {theme}" if theme!="Any theme" else "")+" · ranked by mean cosine similarity")
            render_grid(movies,[m.index for m in matches],api_key,"rec",matches)
            if matches:
                export=pd.DataFrame([{"Title":movies.iloc[m.index].title,"Cosine similarity":round(m.score,4),"Shared tags":", ".join(m.shared_terms)} for m in matches])
                st.download_button("Download recommendations (CSV)",export.to_csv(index=False),"cinescope-recommendations.csv","text/csv")
    elif view=="Discover":
        st.subheader("Discover something unexpected")
        st.write("Explore a theme or let chance pick a title from the local movie catalog.")
        selected=st.selectbox("Theme keywords",list(THEMES),key="discover_theme")
        if st.button("Surprise me",type="primary",use_container_width=True) or not st.session_state.discover_ids:
            pool=[int(row.movie_id) for row in movies.itertuples() if theme_matches(row.tags,selected)]
            st.session_state.discover_ids=random.sample(pool,min(len(pool),8))
            st.session_state.discover_active_theme=selected
        st.caption(f"Discovery picks · {st.session_state.get('discover_active_theme','Any theme')}")
        render_grid(movies,[id_to_index[mid] for mid in st.session_state.discover_ids if mid in id_to_index],api_key,"discover")
    else:
        st.subheader("Your watchlist")
        watchlist=st.session_state.watchlist
        st.caption("Saved during this browser session. Export your list to keep a copy.")
        c1,c2,c3=st.columns(3)
        c1.metric("Saved",len(watchlist));c2.metric("To watch",sum(not watched for watched in watchlist.values()));c3.metric("Watched",sum(watchlist.values()))
        selection=st.radio("Show",["All","To watch","Watched"],horizontal=True)
        ids=[mid for mid,watched in watchlist.items() if selection=="All" or (selection=="Watched" and watched) or (selection=="To watch" and not watched)]
        if not watchlist:
            st.info("Add a movie to your watchlist from the recommendations or discovery page.")
        else:
            render_grid(movies,[id_to_index[mid] for mid in ids if mid in id_to_index],api_key,"watch",watch_page=True)
            export=pd.DataFrame([{"Title":title_for(mid),"Status":"Watched" if watched else "To watch","TMDB":f"https://www.themoviedb.org/movie/{mid}"} for mid,watched in watchlist.items()])
            st.download_button("Export watchlist (CSV)",export.to_csv(index=False),"cinescope-watchlist.csv","text/csv")
    st.divider()
    st.caption("Movie metadata: TMDB and Wikipedia when available. Original TMDB 5000 dataset via Kaggle. This product uses the TMDB API but is not endorsed or certified by TMDB.")


if __name__=="__main__":
    main()
