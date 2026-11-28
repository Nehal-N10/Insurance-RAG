"""Phase 6: grounded answer generation with snap-to-source quotes and one repair retry."""
import json
import re
import sys
from difflib import SequenceMatcher

import ollama

from indexing import PolicyIndex
from retrieval import retrieve

MODEL = "llama3"
MAX_CONTEXT_CHARS = 9000   # keeps the prompt inside the context window
NUM_CTX = 6144             # Ollama's default window is small; long prompts get cut silently without this
MIN_QUOTE_MATCH = 0.9      # share of the model's quote words that must match the retrieved text
VERDICTS = ["Covered", "Not covered", "Conditional", "Information", "Not addressed"]
VERDICT_LOOKUP = {v.lower(): v for v in VERDICTS}
COVERAGE_VERDICTS = {"Covered", "Not covered", "Conditional"}

COVERAGE_Q = re.compile(
    r"\b(cover(?:ed|age|s)?|pay|paid|reimburs\w*|eligible|included|excluded|allowed)\b", re.I)

QTYPE_COVERAGE = ("This is a COVERAGE question: answer with Covered, Not covered, "
                  "Conditional or Not addressed.")
QTYPE_FACT = ("This is a FACTUAL question, not a coverage question. If an excerpt directly states the "
              "exact answer, the verdict is Information: state it and quote it. If no excerpt states "
              "what was asked, the verdict is Not addressed. Related but different information does "
              "NOT count (for example: asked for the premium of a 40-year-old, but the excerpts only "
              "explain how premiums are charged -> Not addressed). Never use Covered, Not covered "
              "or Conditional.")

PROMPT = """You answer questions about ONE health insurance policy, using ONLY the policy
excerpts below. Each excerpt is labeled [page | section | type].

Rules:
1. Use only the excerpts. Never use outside knowledge. Some excerpts may be irrelevant: ignore them.
2. Excerpt types matter. Text in an "exclusion" excerpt describes what is NOT payable, even when it
   lists treatments or conditions: never read it as a benefit. Phrases like "shall not apply if..."
   inside an exclusion are exceptions, i.e. conditions.
3. For "is X covered?" questions, weigh together: the benefit that pays for it, any exclusion or
   waiting period that applies, and whether the benefit is OPTIONAL (excerpt marked OPTIONAL, or the
   text says "if opted"). If a base benefit and an OPTIONAL add-on both exist for the same thing,
   mention both.
4. Choose exactly one verdict:
   - Covered: a benefit pays for it and no applicable exclusion or condition appears in the excerpts.
   - Not covered: an exclusion or "not payable" clause applies.
   - Conditional: covered only under conditions (optional cover must be bought, waiting period,
     limit, co-payment, specific circumstances). State the conditions.
   - Information: a factual question that is not about coverage (a period, a procedure). Answer it.
   - Not addressed: the excerpts do not contain the answer.
5. If the excerpts do not contain the answer, the verdict MUST be Not addressed with an empty
   quote. Never use Information for that.
6. "quote": copied EXACTLY, word for word, from ONE excerpt: one sentence or clause, 6 to 25 words.
   Never join pieces from different places. Use "" only for Not addressed.
7. "analysis" comes first: one short line per relevant excerpt giving its page, whether it is a
   benefit, exclusion, condition or definition, and what it says about the question.

Excerpts:
<<CONTEXT>>

Question: <<QUESTION>>
<<QTYPE>>
<<FEEDBACK>>
Reply with JSON only, in this shape:
{"analysis": "...", "verdict": "...", "explanation": "1-3 plain sentences", "quote": "..."}"""


# ---------- context + generation ----------
def is_coverage_question(question):
    return bool(COVERAGE_Q.search(question))


def build_context(results, max_chars=MAX_CONTEXT_CHARS):
    """Hits come first in `results`, neighbors last, so the cap drops neighbors first."""
    parts, used, size = [], [], 0
    for r in results:
        body = r["text"][len(r["heading"]):].strip()
        opt = " | OPTIONAL" if r.get("is_optional") else ""
        block = f"[p.{r['page']} | {r['heading'][:60]} | {r.get('clause_type')}{opt}]\n{body}"
        if parts and size + len(block) > max_chars:
            break
        parts.append(block)
        used.append(r)
        size += len(block)
    return "\n\n".join(parts), used


def generate(question, context, coverage_q, feedback=""):
    prompt = (PROMPT.replace("<<CONTEXT>>", context)
                    .replace("<<QUESTION>>", question)
                    .replace("<<QTYPE>>", QTYPE_COVERAGE if coverage_q else QTYPE_FACT)
                    .replace("<<FEEDBACK>>", feedback))
    out = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        format="json",
        options={"temperature": 0, "num_ctx": NUM_CTX},
    )
    return out["message"]["content"]


def parse_json(raw):
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    return None


# ---------- grounding checks ----------
def norm(s):
    """Lowercase, alphanumeric words only: ignores OCR spacing/punctuation differences."""
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


def numbers_in(text):
    return set(re.findall(r"\d+", text))


def word_spans(text):
    """(lowercase word, start, end) for every alphanumeric word. Uses the same word rule as norm(),
    so a quote and its source text break into identical words (30-day -> 30, day; 5.1.15 -> 5, 1, 15)."""
    return [(m.group(0).lower(), m.start(), m.end()) for m in re.finditer(r"[A-Za-z0-9]+", text)]


def pages_for_span(chunk, start, end):
    """Pages that the chunk text between two character offsets came from (a chunk can cross a page break)."""
    segs = chunk.get("segments")
    if not segs:
        return [chunk["page"]]
    pages = [p for p, s, e in segs if s < end and e > start]
    if not pages:                                   # span sits on the heading line: use the next segment
        later = [p for p, s, e in segs if s >= start]
        pages = [later[0] if later else segs[-1][0]]
    return sorted(set(pages))


def snap_quote(quote, used, min_ratio=MIN_QUOTE_MATCH):
    """Find the span in the retrieved text that best matches the model's quote.
    Returns (verbatim_span, match_ratio, pages), or (None, best_ratio, []) if no span matches well.
    `pages` are the page(s) the span's text came from."""
    q = norm(quote).split()
    if len(q) < 4:
        return None, 0.0, []
    best_ratio, best_span, best_pages = 0.0, None, []
    for r in used:
        text = r["text"]
        words = word_spans(text)
        c = [w[0] for w in words]
        sm = SequenceMatcher(None, q, c, autojunk=False)
        blocks = [b for b in sm.get_matching_blocks() if b.size > 0]
        if not blocks:
            continue
        start, end = blocks[0].b, blocks[-1].b + blocks[-1].size
        if end - start > 1.5 * len(q) + 3:       # matches scattered across the chunk: not a quote
            continue
        ratio = sum(b.size for b in blocks) / len(q)
        if ratio > best_ratio:
            a, b = words[start][1], words[end - 1][2]
            while a > 0 and not text[a - 1].isspace() and not text[a - 1].isalnum():
                a -= 1                           # keep an opening bracket or quote mark
            while b < len(text) and not text[b].isspace() and not text[b].isalnum():
                b += 1                           # keep closing punctuation such as the final full stop
            best_ratio = ratio
            best_span = " ".join(text[a:b].split())
            best_pages = pages_for_span(r, a, b)
    if best_ratio >= min_ratio:
        return best_span, best_ratio, best_pages
    return None, best_ratio, []


def verify(verdict, quote, used, explanation, question, coverage_q):
    """Returns (issues, quote_to_show, evidence_pages, match_ratio).
    Grounded means the quote is real text from the retrieved chunks. It does NOT mean the verdict is right."""
    issues, span, pages, match = [], quote, [], None
    if verdict is None:
        issues.append("invalid verdict")
    elif verdict in COVERAGE_VERDICTS and not coverage_q:
        issues.append(f"'{verdict}' is a coverage verdict but this is a factual question: use Information")
    elif verdict != "Not addressed":
        if len(norm(quote).split()) < 4:
            issues.append("missing or too-short quote")
        else:
            found, match, pages = snap_quote(quote, used)
            if found is None:
                issues.append(f"quote not found in retrieved text ({match:.0%} best match)")
            else:
                span = found                      # always show the verbatim source text
    allowed = (numbers_in(" ".join(r["text"] for r in used)) | numbers_in(question)
               | {str(r["page"]) for r in used})   # page labels are allowed in explanations
    bad_nums = sorted(numbers_in(f"{explanation} {span}") - allowed, key=int)
    if bad_nums:
        issues.append(f"numbers not found in retrieved text: {bad_nums}")
    return issues, span, pages, match


def run_once(question, context, used, coverage_q, feedback=""):
    raw = generate(question, context, coverage_q, feedback)
    ans = parse_json(raw)
    base = {"question": question, "used": used}
    if not isinstance(ans, dict):
        return {**base, "verdict": None, "analysis": "", "explanation": raw[:200], "quote": "",
                "quote_pages": [], "match": None,
                "issues": ["model did not return valid JSON"], "verified": False}

    verdict = VERDICT_LOOKUP.get(str(ans.get("verdict", "")).strip().lower())
    quote = str(ans.get("quote") or "").strip()
    explanation = str(ans.get("explanation", "")).strip()
    issues, span, pages, match = verify(verdict, quote, used, explanation, question, coverage_q)
    return {**base, "verdict": verdict or ans.get("verdict"),
            "analysis": str(ans.get("analysis", "")).strip(),
            "explanation": explanation, "quote": span,
            "quote_pages": pages, "match": match,
            "issues": issues, "verified": not issues}


def answer(index, question, top_k=5, retries=1):
    coverage_q = is_coverage_question(question)
    results = retrieve(index, question, top_k=top_k)
    context, used = build_context(results)
    res = run_once(question, context, used, coverage_q)

    tries = 0
    while not res["verified"] and tries < retries:
        feedback = ("Your previous answer failed a check: " + "; ".join(res["issues"]) + ". Fix it. "
                    "If the excerpts do not contain the answer, use verdict Not addressed "
                    "with an empty quote.\n")
        res = run_once(question, context, used, coverage_q, feedback)
        tries += 1
    res["retried"] = tries
    return res


# ---------- display + CLI ----------
def show(r, debug=False):
    status = "GROUNDED" if r["verified"] else "UNGROUNDED"
    retry = " (after retry)" if r.get("retried") else ""
    print(f"\nQ: {r['question']}")
    print(f"  [{status}{retry}] {r['verdict']}")
    print(f"  {r['explanation']}")
    if r["analysis"]:
        print(f"  analysis: {r['analysis'][:300]}")
    if r["quote"]:
        m = f", {r['match']:.0%} match" if r["match"] is not None else ""
        print(f"  quote: \"{r['quote']}\"  (p.{r['quote_pages'] or '?'}{m})")
    print(f"  chunks given to model: {len(r['used'])}")
    for issue in r["issues"]:
        print(f"  ! {issue}")
    if debug:
        print("  retrieved:")
        for c in r["used"]:
            print(f"    p.{c['page']:<3} [{c.get('clause_type')}] {c['heading'][:40]}")


TESTS = [
    "Is dental treatment covered?",
    "waiting period for pre-existing diseases",
    "how long is the free look period",
    "documents needed to submit a claim",
    "Is air ambulance covered?",
    "What is the claim settlement ratio of the company?",
    "Will they pay if I'm hospitalized after a car accident?",
    "is maternity covered?",
]

if __name__ == "__main__":
    debug = "--debug" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    index = PolicyIndex.load()
    questions = [" ".join(args)] if args else TESTS

    verified = retried = 0
    for q in questions:
        r = answer(index, q)
        show(r, debug)
        verified += r["verified"]
        retried += bool(r["retried"])
    print(f"\nGrounded {verified}/{len(questions)} | needed retry: {retried}")