"""
Parses a policy PDF into structured elements (headings, paragraphs, tables)
instead of raw text, so downstream chunking can be layout-aware.
"""

from unstructured.partition.pdf import partition_pdf
import json, os

def save_records(recs, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(recs, f, indent=2, ensure_ascii=False)

def load_records(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def parse_policy_pdf(pdf_path: str):
    """
    Returns a list of elements, each with .text and .category
    (e.g. 'Title', 'NarrativeText', 'Table', 'ListItem').
    """
    elements = partition_pdf(
        filename=pdf_path,
        strategy="hi_res",       # better for scanned/table-heavy policies
        infer_table_structure=True,
    )
    return elements


def elements_to_records(elements, policy_id: str, insurer: str):
    """
    Converts raw elements into a list of dicts ready for chunking/tagging.
    Keeps page number and category as metadata.
    """
    records = []
    SKIP_CATEGORIES = {"Header", "Footer", "PageNumber", "Image"}
    for el in elements:
        text = str(el).strip()
        if not text or el.category in SKIP_CATEGORIES:
            continue
        rec = {
            "text": text,
            "category": el.category,
            "page": getattr(el.metadata, "page_number", None),
            "policy_id": policy_id,
            "insurer": insurer,
        }
        if el.category == "Table":
            rec["table_html"] = getattr(el.metadata, "text_as_html", None)
        records.append(rec)
    return records

if __name__ == "__main__":
    from collections import Counter
    els = parse_policy_pdf("../data/sample_policy.pdf")
    recs = elements_to_records(els, policy_id="sample_policy", insurer="Niva Bupa")
    save_records(recs, "../data/sample_policy_records.json")
    print(f"Parsed {len(recs)} elements")
    print(Counter(r["category"] for r in recs))

    for cat in ["Title"]:
        print(f"\n--- {cat} samples ---")
        for r in [r for r in recs if r["category"] == cat][:25]:
            print(r["page"], "|", r["text"][:100])