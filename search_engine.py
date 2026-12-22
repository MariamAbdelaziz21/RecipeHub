import re
import unicodedata
import pickle
from collections import defaultdict
from functools import lru_cache

import nltk
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer

nltk.download("stopwords", quiet=True)

STOP = set(stopwords.words("english"))
stemmer = SnowballStemmer("english")


@lru_cache(maxsize=None)
def stem_word(word):
    return stemmer.stem(word)


def preprocess(text, stem=True, remove_stop=True):
    if not isinstance(text, str):
        return []
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    tokens = re.findall(r"[a-z]+", text.lower())
    if remove_stop:
        tokens = [t for t in tokens if t not in STOP]
    if stem:
        tokens = [stem_word(t) for t in tokens]
    return tokens


def build_index(doc_ids, token_lists):
    index = defaultdict(list)
    for doc_id, tokens in zip(doc_ids, token_lists):
        for token in set(tokens):
            index[token].append(int(doc_id))
    return {term: sorted(p) for term, p in index.items()}


# ===== من هنا الصقي الكود اللي بعتيه (intersect ... boolean_search) من غير أي تعديل =====
def intersect(a, b):
    i = j = 0; out = []
    while i < len(a) and j < len(b):
        if a[i] == b[j]: out.append(a[i]); i += 1; j += 1
        elif a[i] < b[j]: i += 1
        else: j += 1
    return out

def union(a, b):
    i = j = 0; out = []
    while i < len(a) and j < len(b):
        if a[i] == b[j]: out.append(a[i]); i += 1; j += 1
        elif a[i] < b[j]: out.append(a[i]); i += 1
        else: out.append(b[j]); j += 1
    return out + a[i:] + b[j:]

def and_not(a, b):
    i = j = 0; out = []
    while i < len(a) and j < len(b):
        if a[i] == b[j]: i += 1; j += 1
        elif a[i] < b[j]: out.append(a[i]); i += 1
        else: j += 1
    return out + a[i:]

def and_query(terms, index):               # rarest-term-first
    terms = list(dict.fromkeys(terms))
    if not terms or any(t not in index for t in terms): return []
    terms.sort(key=lambda t: len(index[t]))
    res = sorted(index[terms[0]])
    for t in terms[1:]:
        res = intersect(res, sorted(index[t]))
        if not res: break
    return res

def eval_group(group, index, all_doc_ids):

    pos = []
    neg = []
    negate = False

    for word in group.split():

        if word == "AND":
            continue

        if word == "NOT":
            negate = True
            continue

        tokens = preprocess(word)

        if negate:
            neg.extend(tokens)
        else:
            pos.extend(tokens)

        negate = False

    if pos:
        res = and_query(pos, index)

    elif neg:
        res = sorted(all_doc_ids)

    else:
        return []

    for term in dict.fromkeys(neg):

        if term in index:
            res = and_not(
                res,
                sorted(index[term])
            )

    return res

def boolean_search(query, index, all_doc_ids):

    result = []

    groups = re.split(
        r"\s+OR\s+",
        query.strip()
    )

    for group in groups:

        group_result = eval_group(
            group,
            index,
            all_doc_ids
        )

        result = union(result, group_result)

    return result
def calculate_df(index):
    return {term: len(p) for term, p in index.items()}


def save_index(index, all_doc_ids, filename="inverted_index.pkl"):
    data = {"index": index, "all_doc_ids": sorted(set(all_doc_ids)), "df": calculate_df(index)}
    with open(filename, "wb") as f:
        pickle.dump(data, f)


def load_index(filename="inverted_index.pkl"):
    with open(filename, "rb") as f:
        data = pickle.load(f)
    return data["index"], data["all_doc_ids"], data["df"]


