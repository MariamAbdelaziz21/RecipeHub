# RecipeHub: Recipe Search Engine

An Information Retrieval project that searches 50,000 recipes from **Food.com** and **TheMealDB**, built with Python and Streamlit. Every recipe in the dataset has an image link.

![RecipeHub home page](screenshot.png)

## Search methods

| Method | How it works |
|---|---|
| Boolean | AND / OR / NOT queries on an inverted index |
| TF-IDF | Ranks recipes by cosine similarity of term weights |
| Semantic | Compares meaning using `all-MiniLM-L6-v2` embeddings |
| Hybrid | Combines TF-IDF and Semantic with Reciprocal Rank Fusion |

## Pipeline

1. Data cleaning: missing values, duplicates and unusable recipes.
2. Text preprocessing: tokenization, stop word removal and Snowball stemming.
3. Indexing: inverted index, TF-IDF matrix and sentence embeddings.
4. Evaluation of the ranked search methods.
5. Streamlit web app.

## Evaluation

Average over 5 test queries:

| Method | P@5 | P@10 | MAP@10 | MRR@10 | NDCG@10 |
|---|---|---|---|---|---|
| Semantic | 0.76 | 0.74 | **0.3416** | **0.9000** | **0.7183** |
| Hybrid | 0.76 | 0.74 | 0.2956 | 0.8000 | 0.6218 |
| TF-IDF | 0.68 | 0.70 | 0.2711 | 0.8667 | 0.5748 |

Semantic search performed best in this test. Relevance labels were generated with keyword-based rules and only 5 queries were used, so the results should be read with caution.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project files

| File | Content |
|---|---|
| `app.py` | Streamlit app |
| `search_engine.py` | Preprocessing and Boolean search |
| `recipes.csv` | Recipe data |
| `embeddings.npy` | Sentence embeddings |
| `tfidf_vectorizer.joblib`, `tfidf_matrix.npz` | TF-IDF model and matrix |
| `boolean_index.pkl` | Inverted index |
