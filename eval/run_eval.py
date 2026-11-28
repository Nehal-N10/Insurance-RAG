"""Phase 7: evaluate the pipeline against a hand-checked gold set.

Run from the eval/ folder (it imports from ../src):
    python run_eval.py --retrieval-only --split all --tag baseline   # fast, no LLM
    python run_eval.py --split test                                  # full run, default model
    python run_eval.py --split test --model qwen2.5:7b               # model comparison
    python run_eval.py --split dev --limit 3                         # quick smoke test

Splits: "dev"  = the 8 questions used while building qa.py (tuned on, report separately)
        "test" = 24 questions never used for tuning (the numbers for the report)

Retrieval is scored two ways:
  by page   : a top hit sits on a gold page (lenient: a page holds several clauses)
  by clause : a top hit's text contains the gold "evidence" phrase (strict)

--tag NAME adds _NAME to the results file so a later run does not overwrite a baseline.
"""
import argparse
import json
import re
import sys
import time
from collections import Counter

sys.path.insert(0, "../src")
import qa                                   # noqa: E402
from indexing import PolicyIndex            # noqa: E402
from retrieval import retrieve              # noqa: E402

VERDICTS = ["Covered", "Not covered", "Conditional", "Information", "Not addressed"]
SHORT = {"Covered": "Cov", "Not covered": "NotCov", "Conditional": "Cond",
         "Information": "Info", "Not addressed": "NotAddr"}


def direction(verdict):
    """Covered and Conditional both mean 'the policy pays at least in some circumstances'."""
    return "Pays" if verdict in ("Covered", "Conditional") else verdict


def pct(n, d):
    return f"{n}/{d} ({100 * n / d:.0f}%)" if d else "n/a"


def load_gold(path, split):
    with open(path, encoding="utf-8") as f:
        gold = json.load(f)
    bad = [g["id"] for g in gold if g["gold_verdict"] not in VERDICTS]
    if bad:
        sys.exit(f"Invalid gold_verdict in: {bad}")
    return [g for g in gold if split == "all" or g["split"] == split]


def has_evidence(chunks, anchors):
    """True if any chunk's text contains any evidence phrase (compared on lowercase alphanumeric words)."""
    texts = [qa.norm(c["text"]) for c in chunks]
    return any(a in t for a in anchors for t in texts)


def evaluate_item(index, g, top_k, retrieval_only):
    t0 = time.time()
    if retrieval_only:
        results = retrieve(index, g["question"], top_k=top_k)
        _, used = qa.build_context(results)          # exactly what the model would be shown
        res = None
    else:
        res = qa.answer(index, g["question"], top_k=top_k)
        used = res["used"]

    gold_pages = set(g["gold_pages"])
    anchors = [qa.norm(a) for a in g.get("evidence", []) if qa.norm(a)]
    hits = [r for r in used if r.get("is_hit")]
    hit_pages = {p for r in hits for p in (r.get("pages") or [r["page"]])}      # every page a chunk spans
    ctx_pages = {p for r in used for p in (r.get("pages") or [r["page"]])}
    row = {
        "id": g["id"], "split": g["split"], "question": g["question"],
        "gold_verdict": g["gold_verdict"], "gold_pages": g["gold_pages"],
        "hit_pages": sorted(hit_pages), "context_pages": sorted(ctx_pages),
        "retrieval_hit": bool(gold_pages & hit_pages) if gold_pages else None,
        "context_hit": bool(gold_pages & ctx_pages) if gold_pages else None,
        "clause_hit": has_evidence(hits, anchors) if anchors else None,
        "clause_context_hit": has_evidence(used, anchors) if anchors else None,
    }
    if res is not None:
        pred = res["verdict"]
        quote_pages = set(res["quote_pages"])
        if gold_pages:
            evidence_ok = bool(quote_pages & gold_pages)    # no quote, or quote from the wrong page -> False
        else:
            evidence_ok = None                              # nothing to cite for Not addressed questions
        verdict_ok = pred == g["gold_verdict"]
        row.update({
            "pred_verdict": pred,
            "verdict_ok": verdict_ok,
            "direction_ok": direction(pred) == direction(g["gold_verdict"]),
            "grounded": res["verified"],
            "retried": bool(res["retried"]),
            "evidence_ok": evidence_ok,
            "strict_ok": bool(verdict_ok and res["verified"] and evidence_ok is not False),
            "quote": res["quote"], "quote_pages": sorted(quote_pages),
            "explanation": res["explanation"], "issues": res["issues"],
        })
    row["seconds"] = round(time.time() - t0, 1)
    return row


def summarize(rows, retrieval_only):
    pg = [r for r in rows if r["gold_pages"]]
    cl = [r for r in rows if r["clause_hit"] is not None]
    print("\n" + "=" * 64)
    print(f"RETRIEVAL  ({len(pg)} questions have a gold answer in the policy)")
    print(f"  by page   : top-5 hits {pct(sum(r['retrieval_hit'] for r in pg), len(pg))}"
          f" | model context {pct(sum(r['context_hit'] for r in pg), len(pg))}")
    print(f"  by clause : top-5 hits {pct(sum(r['clause_hit'] for r in cl), len(cl))}"
          f" | model context {pct(sum(r['clause_context_hit'] for r in cl), len(cl))}")
    for r in cl:
        if not r["clause_hit"]:
            where = "rescued into context by neighbor expansion" if r["clause_context_hit"] else "NOT in the model's context"
            print(f"    {r['id']}: gold p.{r['gold_pages']} | top-5 pages {r['hit_pages']} | {where}\n"
                  f"        {r['question']}")
    if retrieval_only:
        return

    n = len(rows)
    print(f"\nANSWERS  ({n} questions)")
    print(f"  verdict accuracy (exact)               : {pct(sum(r['verdict_ok'] for r in rows), n)}")
    print(f"  direction accuracy (Covered+Conditional merged): {pct(sum(r['direction_ok'] for r in rows), n)}")
    print(f"  grounded (quote is real text)          : {pct(sum(r['grounded'] for r in rows), n)}")
    ev = [r for r in rows if r["evidence_ok"] is not None]
    print(f"  evidence from a gold page              : {pct(sum(r['evidence_ok'] for r in ev), len(ev))}")
    print(f"  STRICT: right verdict + grounded + right page: {pct(sum(r['strict_ok'] for r in rows), n)}")
    grounded_wrong = [r for r in rows if r["grounded"] and not r["verdict_ok"]]
    print(f"  grounded but WRONG verdict             : {pct(len(grounded_wrong), n)}")
    print(f"  needed a retry                         : {pct(sum(r['retried'] for r in rows), n)}")
    print(f"  avg seconds per question               : {sum(r['seconds'] for r in rows) / n:.0f}")

    print("\nBY GOLD VERDICT")
    for v in VERDICTS:
        sub = [r for r in rows if r["gold_verdict"] == v]
        if sub:
            print(f"  {v:<14} {pct(sum(r['verdict_ok'] for r in sub), len(sub))}")

    print("\nCONFUSION  (rows = gold, columns = predicted)")
    cols = VERDICTS + ["other"]
    print("  " + " " * 8 + "".join(f"{SHORT.get(c, c):>9}" for c in cols))
    for g in VERDICTS:
        sub = [r for r in rows if r["gold_verdict"] == g]
        if not sub:
            continue
        cnt = Counter(r["pred_verdict"] if r["pred_verdict"] in VERDICTS else "other" for r in sub)
        print(f"  {SHORT[g]:<8}" + "".join(f"{cnt.get(c, 0):>9}" for c in cols))

    wrong = [r for r in rows if not r["strict_ok"]]
    print(f"\nFAILURES  ({len(wrong)})")
    for r in wrong:
        why = []
        if not r["verdict_ok"]:
            why.append(f"verdict {r['pred_verdict']} (gold {r['gold_verdict']})")
        if not r["grounded"]:
            why.append("ungrounded: " + "; ".join(r["issues"]))
        if r["evidence_ok"] is False:
            why.append(f"evidence p.{r['quote_pages'] or '-'} (gold {r['gold_pages']})")
        print(f"  {r['id']}  {r['question']}\n      " + " | ".join(why))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="gold.json")
    ap.add_argument("--split", default="test", choices=["dev", "test", "all"])
    ap.add_argument("--model", default=None, help="Ollama model name, e.g. qwen2.5:7b")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for the results file, e.g. baseline")
    args = ap.parse_args()

    if args.model:
        qa.MODEL = args.model
    gold = load_gold(args.gold, args.split)
    if args.limit:
        gold = gold[:args.limit]

    index = PolicyIndex.load()
    mode = "retrieval-only" if args.retrieval_only else qa.MODEL
    print(f"Evaluating {len(gold)} questions | split={args.split} | {mode}")

    rows = []
    for i, g in enumerate(gold, 1):
        row = evaluate_item(index, g, args.top_k, args.retrieval_only)
        rows.append(row)
        if args.retrieval_only:
            def mark(v):
                return "n/a " if v is None else ("hit " if v else "MISS")
            print(f"[{i}/{len(gold)}] {row['id']} page={mark(row['retrieval_hit'])} "
                  f"clause={mark(row['clause_hit'])} gold={row['gold_pages']} hits={row['hit_pages']}")
        else:
            mark = "ok " if row["strict_ok"] else "BAD"
            print(f"[{i}/{len(gold)}] {row['id']} {mark} {row['pred_verdict']} (gold {row['gold_verdict']}) "
                  f"{row['seconds']:.0f}s")

    summarize(rows, args.retrieval_only)

    name = "retrieval" if args.retrieval_only else re.sub(r"[^A-Za-z0-9._-]", "_", qa.MODEL)
    suffix = f"_{args.tag}" if args.tag else ""
    out = f"results_{name}_{args.split}{suffix}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()