import json
import sys
import ollama

MODEL = "llama3"
IN_PATH = "../data/sample_policy_chunks.json"
OUT_PATH = "../data/sample_policy_tagged.json"

LABELS = {
    "coverage": "a benefit the policy PAYS for or provides: benefits, sum insured, limits, covered treatments",
    "exclusion": "text whose MAIN purpose is listing what is NOT payable or excluded",
    "waiting_period": "waiting periods before cover starts (pre-existing, specific disease, initial wait)",
    "definition": "meaning of a defined term",
    "claim_process": "how to file a claim: intimation, cashless, reimbursement, documents, settlement timelines",
    "premium": "premium amounts, payment, discounts, loading, grace period, co-payment",
    "rider_addon": "OPTIONAL add-on covers bought for extra premium",
    "terms_conditions": "general legal terms: free look, cancellation, grievance, renewal, assignment",
    "reference_list": "long annexure lists: illness definitions, ombudsman addresses, item lists",
    "other": "none of the above",
}

PROMPT = """You classify sections of an insurance policy.

Categories:
{label_list}

Rules:
- Judge the section's MAIN PURPOSE, not words it contains. A definition of an illness that
  mentions "exclusions" is still reference_list, not exclusion.
- A list of treatments under a benefit heading is coverage, not exclusion.
- Give the best label first. Add a second label ONLY if the section clearly serves two purposes.

Examples:
"4.4 Home Care: treatment at home that would normally need hospitalization..." -> coverage
"We will not pay for: cosmetic surgery, dental..." -> exclusion
"Notify us within 48 hours of admission and submit these documents..." -> claim_process

Heading: {heading}
Text:
\"\"\"{text}\"\"\"

Reply with 1 or 2 category names, lowercase, comma separated. Nothing else."""


def parse_labels(response: str):
    resp = response.strip().lower()
    hits = sorted((resp.find(l), l) for l in LABELS if l in resp)
    labels = [l for _, l in hits][:2]
    return labels or ["other"]


def tag_chunk(chunk, model=MODEL):
    out = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": build_prompt(chunk)}],
        options={"temperature": 0},
    )
    return parse_labels(out["message"]["content"])

def build_prompt(chunk):
    label_list = "\n".join(f"- {k}: {v}" for k, v in LABELS.items())
    return PROMPT.format(
        label_list=label_list,
        heading=chunk["heading"],
        text=chunk["text"][:1000],
    )


def save(chunks):
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)


def run(limit=None):
    try:
        with open(OUT_PATH, encoding="utf-8") as f:
            chunks = json.load(f)
        print("Resuming from cached tags")
    except FileNotFoundError:
        with open(IN_PATH, encoding="utf-8") as f:
            chunks = json.load(f)

    if "--retag" in sys.argv:
        for c in chunks:
            c.pop("clause_type", None)
            c.pop("clause_types", None)

    todo = [c for c in chunks if "clause_type" not in c]
    if limit:
        todo = todo[:limit]

    for i, c in enumerate(todo, 1):
        labels = tag_chunk(c)
        c["clause_types"] = labels
        c["clause_type"] = labels[0]
        print(f"[{i}/{len(todo)}] p.{c['page']} {', '.join(labels):<28} | {c['heading'][:50]}")
        if i % 20 == 0:
            save(chunks)
    save(chunks)
    return chunks


def report(chunks):
    from collections import Counter
    tagged = [c for c in chunks if "clause_type" in c]
    print("\nDistribution:", Counter(c["clause_type"] for c in tagged))
    for label in LABELS:
        sample = [c for c in tagged if c["clause_type"] == label][:2]
        for c in sample:
            print(f"\n[{label}] p.{c['page']} | {c['heading']}")
            print(c["text"][:200].replace("\n", " "))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    limit = int(args[0]) if args else None
    report(run(limit))