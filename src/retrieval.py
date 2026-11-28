"""Phase 5: hybrid retrieval = RRF fusion + clause-type boost + neighbor expansion."""
import re
from indexing import PolicyIndex

RRF_K = 60       # standard RRF constant
POOL = 20        # candidates taken from each retriever
BOOST = 0.005  

QUESTION_TYPES = {
    "claim_process": r"\b(claims?|cashless|reimburse\w*|documents?|intimat\w*|settle\w*)\b",
    "waiting_period": r"\b(waiting|wait period|cooling)\b",
    "premium": r"\b(premium|price|cost|discount|loading|co-?pay\w*|grace)\b",
    "definition": r"\b(what is|meaning of|define|definition)\b",
    "terms_conditions": r"\b(free look|cancel\w*|renew\w*|grievance|portab\w*|migrat\w*)\b",
    "coverage": r"\b(covered|cover|coverage|benefits?|includes?|included|eligible|pay for)\b",
}
# types that should be boosted together for a given question type
EXPAND_TYPES = {
    "coverage": {"coverage", "exclusion"},
    "waiting_period": {"waiting_period", "exclusion"},
}


def detect_types(question):
    q = question.lower()
    wanted = set()
    for label, pattern in QUESTION_TYPES.items():
        if re.search(pattern, q):
            wanted |= EXPAND_TYPES.get(label, {label})
    return wanted


def rrf(rankings, k=RRF_K):
    scores = {}
    for ranking in rankings:
        for rank, (idx, _) in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return scores

def is_continuation(chunk):
    body = chunk["text"][len(chunk["heading"]):].strip()
    return bool(body) and body[0].islower()      # starts mid-sentence / list item


def expand(index, hit_ids, max_total=9):
    """Attach only chunks that continue a hit under the same heading."""
    chosen, seen = list(hit_ids), set(hit_ids)
    n = len(index.chunks)
    for i in hit_ids[:3]:
        c = index.chunks[i]
        cand = []
        if is_continuation(c):                                   # hit starts mid-clause -> previous chunk
            cand.append(i - 1)
        if i + 1 < n and is_continuation(index.chunks[i + 1]):   # next chunk continues the hit
            cand.append(i + 1)
        for j in cand:
            if 0 <= j < n and j not in seen and index.chunks[j]["heading"] == c["heading"]:
                chosen.append(j)
                seen.add(j)
    return chosen[:max_total]


def retrieve(index, question, top_k=5, pool=POOL, expand_neighbors=True):
    dense = index.dense_search(question, pool)
    sparse = [(i, s) for i, s in index.bm25_search(question, pool) if s > 0]
    scores = rrf([dense, sparse])

    wanted = detect_types(question)
    for i in scores:
        if index.chunks[i].get("clause_type") in wanted:   # primary tag only
            scores[i] += BOOST

    hits = sorted(scores, key=scores.get, reverse=True)[:top_k]
    ids = expand(index, hits) if expand_neighbors else hits

    results = []
    for i in ids:
        is_hit = i in hits
        results.append({
            **index.chunks[i],
            "id": i,
            "is_hit": is_hit,
            "rank": hits.index(i) + 1 if is_hit else None,
            "score": scores[i] if is_hit else None,
        })
    return results


TESTS = [
    "Is dental treatment covered?",
    "waiting period for pre-existing diseases",
    "how long is the free look period",
    "documents needed to submit a claim",
    "Excl01",
    "Is air ambulance covered?",
]

if __name__ == "__main__":
    index = PolicyIndex.load()
    for q in TESTS:
        print(f"\nQ: {q}   boost={sorted(detect_types(q)) or '-'}")
        for r in retrieve(index, q):
            tag = f"{r['rank']:>2} {r['score']:.4f}" if r["is_hit"] else " +       "
            opt = " OPT" if r.get("is_optional") else ""
            body = r["text"][len(r["heading"]):].strip()[:70].replace("\n", " ")
            print(f"  {tag} p.{r['page']:<3} [{r['clause_type']}]{opt} {r['heading'][:30]} | {body}")