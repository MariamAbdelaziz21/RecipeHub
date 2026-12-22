import html
import os
import pickle
import re

import joblib
import nltk
import numpy as np
import pandas as pd
import scipy.sparse as sp
import streamlit as st

APP_DIR = os.path.dirname(os.path.abspath(__file__))

nltk.download("stopwords", quiet=True)
from search_engine import boolean_search, preprocess  # noqa: E402

st.set_page_config(page_title="RecipeHub", page_icon="🍳", layout="wide")

METHODS = ["TF-IDF", "Semantic", "Boolean", "Hybrid"]
RESULT_SIZES = [5, 10, 20, 30, 50]

# ---------------------------------------------------------------- data
@st.cache_data(show_spinner=False)
def load_recipes():
    df = pd.read_csv(os.path.join(APP_DIR, "recipes.csv")).fillna("")
    df["category"] = df["category"].astype(str)
    return df


@st.cache_resource(show_spinner="Loading search engine...")
def load_search_files():
    vectorizer = joblib.load(os.path.join(APP_DIR, "tfidf_vectorizer.joblib"))
    tfidf_matrix = sp.load_npz(os.path.join(APP_DIR, "tfidf_matrix.npz")).tocsr()
    with open(os.path.join(APP_DIR, "boolean_index.pkl"), "rb") as f:
        bdata = pickle.load(f)
    emb = np.load(os.path.join(APP_DIR, "embeddings.npy")).astype("float32")
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return vectorizer, tfidf_matrix, bdata["index"], bdata["all_doc_ids"], emb


@st.cache_resource(show_spinner="Loading the semantic model (first time only)...")
def load_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("all-MiniLM-L6-v2")


recipes = load_recipes()
vectorizer, tfidf_matrix, boolean_index, all_doc_ids, embeddings = load_search_files()

if not (len(recipes) == tfidf_matrix.shape[0] == len(embeddings)):
    st.error("recipes.csv and the search files do not have the same number of rows.")
    st.stop()

CATEGORIES = ["All Categories"] + sorted(recipes["category"].unique().tolist())
CAT_VALUES = recipes["category"].values

# ---------------------------------------------------------------- search
def _mask(scores, category):
    if category and category != "All Categories":
        scores = np.where(CAT_VALUES == category, scores, -np.inf)
    return scores


def _top(scores, k, positive_only=False):
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return [
        (int(i), float(scores[i]))
        for i in idx
        if np.isfinite(scores[i]) and (scores[i] > 0 or not positive_only)
    ]


def run_tfidf(query, k, category):
    tokens = preprocess(query)
    if not tokens:
        return []
    q = vectorizer.transform([" ".join(tokens)])
    scores = (tfidf_matrix @ q.T).toarray().ravel()
    return _top(_mask(scores, category), k, positive_only=True)


def run_semantic(query, k, category):
    q = load_model().encode([query], normalize_embeddings=True)[0].astype("float32")
    return _top(_mask(embeddings @ q, category), k)


def run_boolean(query, k, category):
    # real operators if the user typed them, otherwise AND between the words
    if re.search(r"\b(AND|OR|NOT)\b", query):
        bq = query
    else:
        tokens = preprocess(query)
        if not tokens:
            return []
        bq = " AND ".join(tokens)
    ids = boolean_search(bq, boolean_index, all_doc_ids)
    out = []
    for d in ids:
        if 0 <= d < len(recipes) and (
            category == "All Categories" or CAT_VALUES[d] == category
        ):
            out.append((int(d), None))
            if len(out) == k:
                break
    return out


def run_hybrid(query, k, category, w_tfidf=0.5, w_sem=0.5, pool=50, rrf_k=60):
    t = run_tfidf(query, pool, category)
    s = run_semantic(query, pool, category)
    fused = {}
    for rank, (d, _) in enumerate(t, 1):
        fused[d] = fused.get(d, 0) + w_tfidf / (rrf_k + rank)
    for rank, (d, _) in enumerate(s, 1):
        fused[d] = fused.get(d, 0) + w_sem / (rrf_k + rank)
    ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:k]
    return [(d, sc * 100) for d, sc in ranked]


def search(query, method, k, category):
    fn = {"TF-IDF": run_tfidf, "Semantic": run_semantic,
          "Boolean": run_boolean, "Hybrid": run_hybrid}[method]
    return fn(query, k, category)


# ---------------------------------------------------------------- state
S = st.session_state
for key, val in {
    "page": "home", "results": [], "last_query": "", "last_method": "TF-IDF",
    "selected": None, "back": "results", "favs": [], "error": "",
}.items():
    S.setdefault(key, val)


def go(page, **kw):
    S.page = page
    for k, v in kw.items():
        S[k] = v


def open_recipe(doc_id, back):
    S.selected = int(doc_id)
    S.back = back
    S.page = "detail"


def toggle_fav(doc_id):
    if doc_id in S.favs:
        S.favs.remove(doc_id)
    else:
        S.favs.append(doc_id)


# ---------------------------------------------------------------- style
ACTIVE = {"home": "home", "results": "home", "detail": "home",
          "about": "about", "favorites": "fav"}[S.page]

st.markdown(
    f"""
<style>
:root {{ --orange:#F97316; --orange2:#FB923C; --brown:#3B1608; --cream:#FFF4E8; --soft:#FFE6CF; }}
#MainMenu, footer, header[data-testid="stHeader"] {{ display:none; }}
.stApp {{ background: linear-gradient(180deg,#FFF8F0 0%,#FFEFDD 100%); color:var(--brown); }}
.block-container {{ max-width: 1000px; padding-top: 1.2rem; padding-bottom: 3rem; }}
h1,h2,h3,p,label,span,div {{ color: var(--brown); }}

/* nav */
.logo {{ font-size:2.1rem; font-weight:800; color:var(--brown); letter-spacing:-1px; line-height:1.1; }}
.logo b {{ color:var(--orange); }}
.logo .hat {{ font-size:2.2rem; margin-right:6px; }}
.st-key-nav_home button, .st-key-nav_about button, .st-key-nav_fav button {{
  background:transparent; border:none; border-radius:0; box-shadow:none;
  font-weight:600; padding:.2rem .4rem; }}
.st-key-nav_{ACTIVE} button {{ border-bottom:3px solid var(--orange); }}
.st-key-nav_{ACTIVE} button p {{ color:var(--orange) !important; }}
.st-key-nav_fav button p {{ color:var(--orange) !important; font-size:1.15rem; }}
.st-key-nav_home button:hover, .st-key-nav_about button:hover, .st-key-nav_fav button:hover
  {{ background:rgba(249,115,22,.10); }}

/* hero */
.hero-title {{ font-size:3rem; font-weight:800; line-height:1.05; margin:1.6rem 0 0 0; }}
.hero-title i {{ color:var(--orange); font-size:3.8rem; }}
.hero-sub {{ font-size:1.1rem; margin:.8rem 0 1rem 0; }}
.plate {{ position:relative; overflow:hidden; width:100%; aspect-ratio:1/1; max-width:380px; margin:0 auto; border-radius:50%;
  background:radial-gradient(circle at 35% 30%,#FFF 0%,#FFE3C4 70%); background-size:cover;
  background-position:center; display:flex; align-items:center; justify-content:center;
  font-size:7rem; box-shadow:0 18px 40px rgba(249,115,22,.30); border:10px solid #fff; }}

/* search panel (form) */
[data-testid="stForm"] {{ background:rgba(255,255,255,.75); border:1px solid #FFD9B3;
  border-radius:26px; padding:1.4rem 1.6rem; box-shadow:0 10px 30px rgba(249,115,22,.12); }}
[data-testid="stTextInput"] input {{ border-radius:14px; background:#FFF8F1 !important;
  color:#3B1608 !important; -webkit-text-fill-color:#3B1608; caret-color:#F97316; padding:.8rem 1rem; }}
[data-testid="stTextInput"] input::placeholder {{ color:#9A6B50 !important; -webkit-text-fill-color:#9A6B50; opacity:1; }}
[data-testid="stTextInput"] > div, [data-testid="stTextInput"] div[data-baseweb] {{ background:#FFF8F1 !important; border-radius:14px; }}
div[data-baseweb="select"] > div {{ border-radius:14px; background:#FFF8F1 !important; }}
div[data-baseweb="select"] * {{ color:#3B1608 !important; -webkit-text-fill-color:#3B1608; }}
div[data-baseweb="popover"] li, div[data-baseweb="popover"] ul {{ background:#FFF8F1 !important; color:#3B1608 !important; }}
div[role="radiogroup"] {{ gap:.5rem; }}
div[role="radiogroup"] label {{ background:#FFE9D2; border-radius:999px; padding:.35rem 1.1rem;
  cursor:pointer; border:1px solid #FFD2A8; }}
div[role="radiogroup"] label > div:first-child:not([data-testid="stMarkdownContainer"]), div[role="radiogroup"] label > span {{ display:none !important; }}
div[role="radiogroup"] label:has(input:checked) {{ background:var(--orange); border-color:var(--orange); }}
div[role="radiogroup"] label:has(input:checked) p {{ color:#fff !important; font-weight:700; }}
button[kind="primary"], button[kind="primaryFormSubmit"] {{
  background:linear-gradient(90deg,#F97316,#FB8A2E); border:none; border-radius:999px;
  color:#fff; font-weight:700; padding:.55rem 1.4rem; }}
button[kind="primary"] p, button[kind="primaryFormSubmit"] p {{ color:#fff !important; }}
button[kind="primary"]:hover, button[kind="primaryFormSubmit"]:hover {{ filter:brightness(1.06); }}

/* results */
.result-bar {{ background:#FFE6CF; border-radius:20px; padding:1rem 1.4rem; display:flex;
  justify-content:space-between; align-items:center; margin:.6rem 0 1rem 0; }}
.result-bar .t {{ font-size:1.35rem; font-weight:700; }}
.pill {{ background:#FFD0A1; border-radius:999px; padding:.1rem .7rem; color:#C2410C;
  font-weight:600; font-size:.85rem; }}
.found b {{ color:var(--orange); font-size:1.2rem; }}
[class*="st-key-card_"] {{ background:#fff; border-radius:20px; border:1px solid #FFE1C2 !important;
  box-shadow:0 6px 18px rgba(249,115,22,.10); padding:.5rem; margin-bottom:.4rem; }}
.thumb {{ position:relative; overflow:hidden; width:100%; height:120px; border-radius:16px; display:flex; align-items:center; justify-content:center; font-size:2.6rem; }}
.thumb.big {{ height:360px; font-size:6rem; }}
.card-title {{ font-size:1.25rem; font-weight:700; margin:0; }}
.card-cat {{ color:#7C4A2D; font-size:.9rem; margin:.2rem 0; }}
.card-desc {{ color:#6B4A3A; font-size:.92rem; }}
[class*="st-key-view_"] button, [class*="st-key-back_"] button {{
  background:var(--orange); border:none; border-radius:999px; color:#fff; font-weight:600; }}
[class*="st-key-view_"] button p, [class*="st-key-back_"] button p {{ color:#fff !important; }}
[class*="st-key-fav_"] button {{ border-radius:999px; border:1px solid #FFB877; background:#fff; }}

/* detail */
.chips {{ display:flex; flex-wrap:wrap; gap:.5rem; margin:.5rem 0 1rem 0; }}
.chip {{ background:#FFF1E2; border:1px solid #FFD9B3; border-radius:12px; padding:.35rem .8rem;
  font-size:.9rem; font-weight:500; }}
.sec {{ color:var(--orange); font-size:1.25rem; font-weight:700; margin:.6rem 0; }}
.ing li {{ margin-bottom:.35rem; }}
.ing li::marker {{ color:var(--orange); }}
.steps {{ list-style:none; counter-reset:s; padding-left:0; }}
.steps li {{ counter-increment:s; margin-bottom:.7rem; padding-left:2rem; position:relative; }}
.steps li::before {{ content:counter(s) "."; position:absolute; left:0; color:var(--orange); font-weight:700; }}
.panel {{ background:rgba(255,255,255,.8); border-radius:22px; padding:1.2rem 1.5rem; border:1px solid #FFE1C2; }}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- helpers
def esc(x):
    return html.escape(str(x))


FOOD_ICONS = [
    (("sushi",), "🍣"), (("pizza",), "🍕"), (("burger",), "🍔"),
    (("taco", "burrito", "enchilada", "quesadilla", "fajita"), "🌮"),
    (("sandwich", "wrap", "sub ", "panini"), "🥪"),
    (("pasta", "spaghetti", "lasagna", "lasagne", "macaroni", "noodle", "linguine",
      "fettuccine", "penne", "ravioli", "ziti", "mac and"), "🍝"),
    (("ice cream", "gelato", "sorbet"), "🍨"), (("chocolate", "fudge", "brownie"), "🍫"),
    (("cookie", "biscotti"), "🍪"), (("cupcake", "muffin"), "🧁"), (("pie", "tart", "cobbler"), "🥧"),
    (("cake", "cheesecake", "pudding", "dessert", "custard", "mousse"), "🍰"),
    (("pancake", "waffle", "crepe", "french toast"), "🥞"),
    (("egg", "omelet", "omelette", "frittata", "breakfast", "quiche"), "🍳"),
    (("bread", "loaf", "biscuit", "roll", "bun", "bagel", "dough", "scone"), "🍞"),
    (("soup", "stew", "chili", "chowder", "broth", "curry", "gumbo"), "🍲"),
    (("salad", "slaw"), "🥗"),
    (("shrimp", "prawn", "crab", "lobster"), "🦐"), (("fish", "salmon", "tuna", "cod", "seafood", "tilapia"), "🐟"),
    (("chicken", "turkey", "wings", "poultry", "duck"), "🍗"),
    (("beef", "steak", "meatball", "meatloaf", "pork", "ham", "bacon", "lamb", "ribs", "sausage",
      "kebab", "meat", "veal"), "🥩"),
    (("rice", "risotto", "pilaf", "biryani"), "🍚"),
    (("potato", "fries", "mash"), "🥔"), (("mushroom",), "🍄"),
    (("bean", "lentil", "chickpea", "hummus"), "🫘"),
    (("cheese", "fondue"), "🧀"),
    (("smoothie", "juice", "cocktail", "drink", "beverage", "punch", "lemonade", "tea", "coffee", "shake"), "🥤"),
    (("sauce", "dip", "dressing", "salsa", "gravy", "marinade", "jam", "syrup"), "🥣"),
    (("apple", "banana", "berry", "strawberry", "fruit", "peach", "lemon", "orange"), "🍎"),
    (("broccoli", "carrot", "vegetable", "veggie", "spinach", "zucchini", "cabbage", "corn"), "🥦"),
    (("candy", "snack", "popcorn", "pretzel"), "🍿"),
]
TINTS = [("#FFE3C4", "#FFC48A"), ("#FFE9D2", "#FFB877"), ("#FFEFD5", "#FFD08A"),
         ("#FFE1D6", "#FFB199"), ("#FDEBC8", "#F9C46B"), ("#FFE6E0", "#FFAFA0")]


def food_icon(name, category=""):
    text = f" {name} {category} ".lower()
    for words, icon in FOOD_ICONS:
        if any(w in text for w in words):
            return icon
    return "🍽️"


def tint(icon):
    c1, c2 = TINTS[sum(ord(ch) for ch in icon) % len(TINTS)]
    return f"linear-gradient(135deg,{c1},{c2})"


def thumb(url, emoji="🍽️", big=False, cls=None):
    layer = ""
    if url:
        safe = (str(url).replace("'", "%27").replace('"', "%22")
                .replace("(", "%28").replace(")", "%29"))
        layer = ('<div style="position:absolute;inset:0;border-radius:inherit;'
                 f"background:url('{safe}') center/cover no-repeat;\"></div>")
    cls = cls or ("thumb big" if big else "thumb")
    return f'<div class="{cls}" style="background:{tint(emoji)}">{emoji}{layer}</div>'


def split_ingredients(text):
    return [x.strip() for x in str(text).split(",") if x.strip()]


def split_steps(text):
    text = str(text).strip()
    if re.search(r"(?im)^step\s*\d+\s*$", text):
        parts = re.split(r"(?im)^step\s*\d+\s*$", text)
        return [re.sub(r"\s+", " ", p).strip() for p in parts if p.strip()]
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if len(lines) > 1:
        return lines
    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
    return [s.strip() for s in sents if s.strip()]


def preview(ingredients, n=110):
    s = "Made with " + ", ".join(split_ingredients(ingredients)[:8])
    return s if len(s) <= n else s[: n - 1].rstrip(", ") + "…"


# ---------------------------------------------------------------- nav
def nav():
    c1, c2, c3, c4 = st.columns([4, 1, 1, 0.8], vertical_alignment="center")
    c1.markdown('<div class="logo"><span class="hat">👨‍🍳</span>Recipe<b>Hub</b></div>',
                unsafe_allow_html=True)
    c2.button("🏠 Home", key="nav_home", on_click=go, args=("home",), use_container_width=True)
    c3.button("About", key="nav_about", on_click=go, args=("about",), use_container_width=True)
    c4.button(f"♥ {len(S.favs)}" if S.favs else "♥", key="nav_fav",
              on_click=go, args=("favorites",), use_container_width=True)


# ---------------------------------------------------------------- pages
def page_home():
    left, right = st.columns([1.15, 1], vertical_alignment="center")
    with left:
        st.markdown(
            '<div class="hero-title">Find Your Perfect<br><i>Recipe</i> ♡</div>'
            '<div class="hero-sub">Search thousands of delicious recipes<br>with multiple search methods!</div>',
            unsafe_allow_html=True,
        )
    with right:
        hero_img = ""
        m = recipes[(recipes["image_url"] != "") &
                    recipes["name"].str.contains("pasta|spaghetti", case=False, regex=True)]
        if len(m):
            hero_img = m.iloc[0]["image_url"]
        st.markdown(thumb(hero_img, "🍝", cls="plate"), unsafe_allow_html=True)

    with st.form("search_form"):
        q = st.text_input("Search", placeholder="🔍  Search for a recipe... (e.g. chicken pasta)",
                          label_visibility="collapsed", key="q_input")
        mc1, mc2 = st.columns([1, 4], vertical_alignment="center")
        mc1.markdown("**Search Method:**")
        method = mc2.radio("Method", METHODS, horizontal=True, label_visibility="collapsed",
                           key="method_input", index=3)
        c1, c2, c3, c4 = st.columns([0.9, 2, 0.8, 1.2], vertical_alignment="center")
        c1.markdown("**Category:**")
        category = c2.selectbox("Category", CATEGORIES, label_visibility="collapsed", key="cat_input")
        c3.markdown("**Results:**")
        k = c4.selectbox("Results", RESULT_SIZES, index=1, label_visibility="collapsed", key="k_input")
        submitted = st.form_submit_button("🔍  Search Recipes", type="primary", use_container_width=True)

    if submitted:
        if not q.strip():
            st.warning("Please type what you're craving first 🙂")
            return
        try:
            with st.spinner("Searching recipes..."):
                S.results = search(q.strip(), method, k, category)
            S.error = ""
        except Exception as e:  # e.g. semantic model could not be downloaded
            S.results, S.error = [], f"{method} search failed: {e}"
        S.last_query, S.last_method = q.strip(), method
        S.page = "results"
        st.rerun()


def recipe_card(doc_id, prefix):
    r = recipes.iloc[doc_id]
    with st.container(key=f"card_{prefix}_{doc_id}"):
        c1, c2, c3 = st.columns([1.5, 5, 1.6], vertical_alignment="center")
        c1.markdown(thumb(r["image_url"], food_icon(r["name"], r["category"])), unsafe_allow_html=True)
        area = f" · {esc(r['area'])}" if r["area"] else ""
        c2.markdown(
            f'<p class="card-title">{esc(r["name"])}</p>'
            f'<p class="card-cat">🍴 {esc(r["category"])}{area}</p>'
            f'<p class="card-desc">{esc(preview(r["ingredients"]))}</p>',
            unsafe_allow_html=True,
        )
        c3.button("→  View Recipe", key=f"view_{prefix}_{doc_id}",
                  on_click=open_recipe, args=(doc_id, prefix), use_container_width=True)


def page_results():
    n = len(S.results)
    st.markdown(
        f'<div class="result-bar"><div><div class="t">🔍 Search for: "{esc(S.last_query)}"</div>'
        f'<div style="margin-top:.3rem">Using: <span class="pill">{esc(S.last_method)} Search</span></div></div>'
        f'<div class="found">Found: <b>{n}</b> recipes</div></div>',
        unsafe_allow_html=True,
    )
    if S.error:
        st.error(S.error)
    elif not S.results:
        st.info("No matching recipes. Try other words"
                + (", or use the Boolean operators AND / OR / NOT." if S.last_method == "Boolean" else "."))
    for doc_id, _ in S.results:
        recipe_card(doc_id, "results")


def page_detail():
    r = recipes.iloc[S.selected]
    back_label = "← Back to Favorites" if S.back == "favorites" else "← Back to Results"
    c_img, c_info = st.columns([1.1, 1.6])
    with c_img:
        st.markdown(thumb(r["image_url"], food_icon(r["name"], r["category"]), big=True), unsafe_allow_html=True)
    with c_info:
        st.markdown(f"## {esc(r['name'])}")
        ings = split_ingredients(r["ingredients"])
        chips = [f"🍴 {esc(r['category'])}"]
        if r["area"]:
            chips.append(f"🌍 {esc(r['area'])}")
        chips.append(f"🧺 {len(ings)} ingredients")
        st.markdown('<div class="chips">' + "".join(f'<span class="chip">{c}</span>' for c in chips)
                    + "</div>", unsafe_allow_html=True)
        saved = S.selected in S.favs
        st.button("♥ Saved" if saved else "♡ Save recipe", key=f"fav_{S.selected}",
                  on_click=toggle_fav, args=(S.selected,))

    st.write("")
    c_ing, c_ins = st.columns([1, 1.6])
    with c_ing:
        st.markdown('<div class="panel"><div class="sec">🧺 Ingredients</div><ul class="ing">'
                    + "".join(f"<li>{esc(i)}</li>" for i in ings) + "</ul></div>",
                    unsafe_allow_html=True)
    with c_ins:
        steps = split_steps(r["instructions"])
        st.markdown('<div class="panel"><div class="sec">👩‍🍳 Instructions</div><ol class="steps">'
                    + "".join(f"<li>{esc(s)}</li>" for s in steps) + "</ol></div>",
                    unsafe_allow_html=True)
    st.write("")
    st.button(back_label, key="back_btn", on_click=go, args=(S.back,))


def page_favorites():
    st.markdown("## ♥ Your favorite recipes")
    if not S.favs:
        st.info("Nothing here yet. Open a recipe and press “Save recipe”.")
        return
    for doc_id in S.favs:
        recipe_card(doc_id, "favorites")


def page_about():
    st.markdown("## About RecipeHub")
    st.markdown(
        f"""
<div class="panel">
RecipeHub is an Information Retrieval project that searches <b>{len(recipes):,}</b> recipes
(TheMealDB + Food.com) with four different methods:
<ul>
<li><b>TF-IDF</b> – ranks recipes by exact (stemmed) word weights, great for ingredient names.</li>
<li><b>Semantic</b> – sentence embeddings (all-MiniLM-L6-v2) that match meaning, e.g. “something spicy”.</li>
<li><b>Boolean</b> – an inverted index. Type <code>chicken AND rice AND NOT garlic</code>, or just words (they are ANDed).</li>
<li><b>Hybrid</b> – fuses TF-IDF and Semantic with Reciprocal Rank Fusion. In our evaluation it gave the best overall ranking quality.</li>
</ul>
</div>
""",
        unsafe_allow_html=True,
    )


nav()
{"home": page_home, "results": page_results, "detail": page_detail,
 "favorites": page_favorites, "about": page_about}[S.page]()
