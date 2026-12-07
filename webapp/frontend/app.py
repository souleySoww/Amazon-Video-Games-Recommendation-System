"""Streamlit frontend for the Amazon Video Games recommender.

Product-like UI over the FastAPI service: a responsive card grid with cover images, a model
badge per section, direct catalogue search, click-to-explore "similar items", and a session
"likes / cart" that drives a live content-based row. It surfaces the four required behaviours
— popularity, personalized (Two-Tower + LightGBM), item-to-item similarity, "because you liked".

Likes / cart are **client-side only**: the "Recommandé d'après vos likes" row is built in the
browser by aggregating the existing ``/similar`` endpoint over the session's liked items, so
the interaction is relevant without any backend change.
"""

from __future__ import annotations

import html
import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Video Games Recommender", page_icon="🎮", layout="wide")

for _key in ("likes", "cart"):
    st.session_state.setdefault(_key, {})  # item_idx -> item dict (insertion-ordered)
st.session_state.setdefault("focus", None)

_CSS = """
<style>
.block-container {max-width: 1320px; padding-top: 2rem;}
.badge {display:inline-block; color:#fff; padding:3px 11px; border-radius:999px;
        font-size:0.78rem; font-weight:600; margin:2px 0 12px;}
.card {border:1px solid #e5e7eb; border-radius:14px; overflow:hidden; background:#fff;
       box-shadow:0 1px 2px rgba(0,0,0,.05); transition:transform .12s ease;}
.card:hover {transform:translateY(-3px); box-shadow:0 8px 22px rgba(0,0,0,.13);}
.media {aspect-ratio:1/1; background:#f3f4f6; display:flex;
        align-items:center; justify-content:center; overflow:hidden;}
.cover {width:100%; height:100%; object-fit:cover; display:block;}
.cover.ph {font-size:2.7rem;}
.title {font-weight:600; font-size:0.86rem; line-height:1.25; margin:9px 11px 3px;
        height:2.5em; overflow:hidden; display:-webkit-box;
        -webkit-line-clamp:2; -webkit-box-orient:vertical;}
.meta {display:flex; justify-content:space-between; gap:8px;
       margin:0 11px 11px; font-size:0.76rem; color:#6b7280;}
.price {color:#059669; font-weight:700; white-space:nowrap;}
div[data-testid="stButton"] button {border-radius:9px; font-size:0.82rem; padding:2px 6px;}
@media (prefers-color-scheme: dark) {
  .card {background:#1b1f27; border-color:#2b313b;}
  .media {background:#232833;}
  .meta {color:#9aa4b2;}
}
</style>
"""
st.markdown(_CSS, unsafe_allow_html=True)

_BADGE = {
    "Two-tower + LightGBM": "#6d28d9",
    "Two-tower retrieval": "#2563eb",
    "Item embedding similarity": "#0e7490",
    "Vos likes": "#be123c",
    "Popular": "#b45309",
    "Search": "#475569",
}


def api_get(path: str, **params):
    r = requests.get(f"{API_URL}{path}", params=params, timeout=30)
    r.raise_for_status()
    return r.json(), float(r.headers.get("X-Response-Time-ms", 0.0))


@st.cache_data(show_spinner=False)
def similar_items(item_idx: int, k: int = 20) -> list[dict]:
    """Cached item-to-item similarity (static per item) for the client-side aggregation."""
    return api_get(f"/similar/{item_idx}", k=k)[0]["items"]


def recommend_from_likes(seed_idxs: list[int], exclude: set[int], topn: int) -> list[dict]:
    """Aggregate ``/similar`` over the session's liked/cart items (rank-weighted, deduped)."""
    score: dict[int, float] = {}
    meta: dict[int, dict] = {}
    for s in seed_idxs:
        try:
            sims = similar_items(int(s), 20)
        except requests.RequestException:
            continue
        for rank, it in enumerate(sims):
            j = it["item_idx"]
            if j in exclude:
                continue
            score[j] = score.get(j, 0.0) + (20 - rank)
            meta[j] = it
    order = sorted(score, key=score.get, reverse=True)[:topn]
    return [meta[j] for j in order]


def badge(model: str, ms: float | None = None) -> None:
    color = next((c for key, c in _BADGE.items() if key in model), "#475569")
    label = f"🏷️ {model}" + (f"  ·  {ms:.0f} ms" if ms is not None else "")
    st.markdown(
        f"<span class='badge' style='background:{color}'>{html.escape(label)}</span>",
        unsafe_allow_html=True,
    )


def _card_html(it: dict) -> str:
    title = html.escape(it.get("title") or f"item {it['item_idx']}")
    cat = html.escape(it.get("main_category") or "")
    price = it.get("price")
    price_s = f"${price:.2f}" if price else ""
    img = it.get("image_url")
    if img:
        media = (
            f"<img src='{html.escape(img, quote=True)}' class='cover' "
            "onerror=\"this.style.display='none';"
            "this.nextElementSibling.style.display='flex'\"/>"
            "<div class='cover ph' style='display:none'>🎮</div>"
        )
    else:
        media = "<div class='cover ph'>🎮</div>"
    return (
        f"<div class='card'><div class='media'>{media}</div>"
        f"<div class='title'>{title}</div>"
        f"<div class='meta'><span>{cat}</span>"
        f"<span class='price'>{price_s}</span></div></div>"
    )


def _toggle(store_key: str, it: dict) -> None:
    store = st.session_state[store_key]
    j = it["item_idx"]
    if j in store:
        del store[j]
    else:
        store[j] = it


def grid(items: list[dict], cols: int = 6, key: str = "", similar_btn: bool = True) -> None:
    if not items:
        st.info("Aucun article à afficher.")
        return
    columns = st.columns(cols)
    for i, it in enumerate(items):
        idx = it["item_idx"]
        with columns[i % cols]:
            st.markdown(_card_html(it), unsafe_allow_html=True)
            liked = idx in st.session_state["likes"]
            incart = idx in st.session_state["cart"]
            a, b, c = st.columns(3)
            if a.button("❤️" if liked else "🤍", key=f"{key}-l-{i}-{idx}", width="stretch"):
                _toggle("likes", it)
                st.rerun()
            if b.button("✅" if incart else "🛒", key=f"{key}-c-{i}-{idx}", width="stretch"):
                _toggle("cart", it)
                st.rerun()
            if similar_btn and c.button("🔍", key=f"{key}-s-{i}-{idx}", width="stretch"):
                st.session_state["focus"] = it
                st.rerun()


# ---- sidebar: session + controls --------------------------------------------------
st.sidebar.title("🎮 Démo RecSys")
try:
    users = api_get("/users/sample", limit=30)[0]["user_idx"]
except (requests.RequestException, KeyError, IndexError) as exc:
    st.sidebar.error(f"API injoignable : {exc}")
    st.stop()

mode = st.sidebar.radio("Session", ["Déconnecté", "Connecté"])
user = st.sidebar.selectbox("Utilisateur (activité récente)", users) if mode == "Connecté" else None
temp = st.sidebar.slider("Variété (température)", 0.0, 3.0, 1.0, 0.1)
k = st.sidebar.slider("Nombre d'articles", 6, 24, 12, step=2)
ncols = st.sidebar.select_slider("Cartes par ligne", options=[4, 5, 6], value=6)
if st.sidebar.button("🔄 Mélanger", width="stretch"):
    st.rerun()

likes, cart = st.session_state["likes"], st.session_state["cart"]
st.sidebar.markdown(f"**❤️ {len(likes)} likes  ·  🛒 {len(cart)} panier**")
if (likes or cart) and st.sidebar.button("🧹 Vider likes & panier", width="stretch"):
    likes.clear()
    cart.clear()
    st.rerun()

with st.sidebar.expander(f"🛒 Panier ({len(cart)})", expanded=bool(cart)):
    if not cart:
        st.caption("Panier vide — ajoutez des articles avec 🛒.")
    else:
        total = 0.0
        for it in list(cart.values()):
            price = it.get("price") or 0.0
            total += price
            title = (it.get("title") or f"item {it['item_idx']}")[:26]
            price_s = f"${price:.2f}" if price else "—"
            if st.button(f"✖ {title} · {price_s}", key=f"crm-{it['item_idx']}", width="stretch"):
                del cart[it["item_idx"]]
                st.rerun()
        st.markdown(f"**Total : ${total:.2f}**  ·  {len(cart)} article(s)")

with st.sidebar.expander("Latence par endpoint"):
    st.json(api_get("/metrics")[0])

# ---- main -------------------------------------------------------------------------
st.title("Amazon Video Games — Recommandations")

# Live, relevant row driven by this session's likes / cart (client-side, via /similar).
seeds = {**likes, **cart}
if seeds:
    st.subheader("🎁 Recommandé d'après vos likes & panier")
    badge("Vos likes → Item embedding similarity")
    st.caption(f"Agrégé depuis {len(seeds)} article(s) que vous avez aimés / mis au panier.")
    recs = recommend_from_likes(list(seeds)[-6:], exclude=set(seeds), topn=k)
    grid(recs, cols=ncols, key="relevant")
    st.divider()

if user is None:
    st.subheader("🔥 Tendances")
    data, ms = api_get("/popular", k=k)
    badge(data["model"], ms)
    grid(data["items"], cols=ncols, key="pop")
else:
    st.subheader("✨ Pour vous")
    data, ms = api_get(f"/recommend/{user}", k=k, temperature=temp)
    badge(data["model"], ms)
    grid(data["items"], cols=ncols, key="reco")

    data, ms = api_get(f"/because-you-liked/{user}", k=k)
    seed = data.get("seed")
    seed_t = (seed.get("title") if seed else "") or ""
    st.subheader("❤️ Parce que vous avez aimé" + (f" — {seed_t[:50]}" if seed_t else ""))
    badge(data["model"], ms)
    if seed:
        st.caption("Article de référence — cliquez 🔍 pour ses similaires :")
        grid([seed], cols=ncols, key="seed")
    grid(data["items"], cols=ncols, key="byl")

# ---- catalogue search: choose any item directly -----------------------------------
st.divider()
st.subheader("🔎 Explorer le catalogue")
query = st.text_input("Rechercher un jeu par titre", placeholder="Mario, Zelda, manette…")
if query:
    res, ms = api_get("/items/search", q=query, k=k)
    badge(res["model"], ms)
    grid(res["items"], cols=ncols, key="search")

# ---- focused item -> similar items ------------------------------------------------
focus = st.session_state.get("focus")
if focus:
    st.divider()
    ftitle = (focus.get("title") or f"item {focus['item_idx']}")[:60]
    head, clear = st.columns([5, 1])
    head.subheader(f"🎯 Similaires à « {ftitle} »")
    if clear.button("✖ Effacer", width="stretch"):
        st.session_state["focus"] = None
        st.rerun()
    grid([focus], cols=ncols, key="focus", similar_btn=False)
    sim, ms = api_get(f"/similar/{focus['item_idx']}", k=k)
    badge(sim["model"], ms)
    grid(sim["items"], cols=ncols, key="sim")
