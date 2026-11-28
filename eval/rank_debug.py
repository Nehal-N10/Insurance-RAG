"""Why did retrieval miss? For each question, shows where the chunk holding the gold
evidence ranks in each stage of the pipeline.

Run from the eval/ folder:
    python rank_debug.py t01 t07 t09
"""
import json
import sys

sys.path.insert(0, "../src")
import indexing                              # noqa: E402
import qa                                    # noqa: E402
import retrieval                             # noqa: E402
from indexing import PolicyIndex             # noqa: E402


def plabel(c):
    pages = c.get("pages") or [c["page"]]
    return f"{pages[0]}" if len(pages) == 1 else f"{pages[0]}-{pages[-1]}"


def snippet(chunk, n=70):
    body = chunk["text"][len(chunk["heading"]):].strip().replace("\n", " ")
    return body[:n]


def main():
    ids = sys.argv[1:]
    if not ids:
        sys.exit("usage: python rank_debug.py t01 t07 ...")
    with open("gold.json", encoding="utf-8") as f:
        gold = {g["id"]: g for g in json.load(f)}

    index = PolicyIndex.load()
    n = len(index.chunks)

    for gid in ids:
        g = gold[gid]
        q = g["question"]
        anchors = [qa.norm(a) for a in g.get("evidence", []) if qa.norm(a)]
        print("\n" + "=" * 70)
        print(f"{gid}: {q}")
        print(f"gold pages {g['gold_pages']} | evidence {g.get('evidence')}")
        q_tokens = indexing.tokenize(q)
        print(f"query tokens used by BM25: {q_tokens}")

        # full rankings from each retriever
        dense_full = index.dense_search(q, n)
        sparse_full = index.bm25_search(q, n)
        d_rank = {i: r for r, (i, _) in enumerate(dense_full, 1)}
        b_rank = {i: r for r, (i, _) in enumerate(sparse_full, 1)}
        b_score = {i: s for i, s in sparse_full}

        # replicate the pipeline's candidate pool + fusion + boost
        dense_pool = index.dense_search(q, retrieval.POOL)
        sparse_pool = [(i, s) for i, s in index.bm25_search(q, retrieval.POOL) if s > 0]
        scores = retrieval.rrf([dense_pool, sparse_pool])
        wanted = retrieval.detect_types(q)
        for i in scores:
            if index.chunks[i].get("clause_type") in wanted:
                scores[i] += retrieval.BOOST
        order = sorted(scores, key=scores.get, reverse=True)
        f_rank = {i: r for r, i in enumerate(order, 1)}
        in_dense = {i for i, _ in dense_pool}
        in_sparse = {i for i, _ in sparse_pool}

        targets = [i for i, c in enumerate(index.chunks)
                   if anchors and any(a in qa.norm(c["text"]) for a in anchors)]
        if not targets:
            print("!! No chunk contains the evidence text. Either the anchor is not in the parsed "
                  "text (OCR/parsing difference) or the gold needs fixing.")
            targets = [i for i, c in enumerate(index.chunks)
                       if set(c.get("pages") or [c["page"]]) & set(g["gold_pages"])]
            print(f"   showing all chunks on gold pages instead ({len(targets)})")

        print(f"question-type boost: {sorted(wanted) or '-'} | pool size {retrieval.POOL} per retriever")
        for i in targets:
            c = index.chunks[i]
            shared = sorted(set(q_tokens) & set(indexing.tokenize(c["text"])))
            bm = (f"{b_rank[i]}/{n} (score {b_score[i]:.2f})" if b_score[i] > 0
                  else f"no keyword overlap (rank {b_rank[i]}/{n})")
            print(f"\n  chunk #{i} | p.{plabel(c)} | [{c.get('clause_type')}] {c['heading'][:40]}")
            print(f"    \"{snippet(c)}...\"")
            print(f"    dense rank : {d_rank[i]}/{n}  {'(in pool)' if i in in_dense else '(outside pool)'}")
            print(f"    BM25 rank  : {bm}  {'(in pool)' if i in in_sparse else '(outside pool)'}")
            print(f"    shared query words with this chunk: {shared or 'none'}")
            fr = f_rank.get(i)
            print(f"    after fusion + boost: " + (f"rank {fr}" if fr else "not a candidate")
                  + ("  -> TOP 5" if fr and fr <= 5 else "  -> missed top 5"))

        print("\n  top-5 actually returned:")
        for r in retrieval.retrieve(index, q):
            if r["is_hit"]:
                print(f"    {r['rank']}. p.{plabel(r)} [{r.get('clause_type')}] {r['heading'][:35]} | {snippet(r, 50)}")


if __name__ == "__main__":
    main()