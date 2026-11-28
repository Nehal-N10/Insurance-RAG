"""Phase 2: adaptive chunking.

Groups elements under the nearest real heading. Every chunk also records which page each part of
its text came from (`segments`), because a chunk can run across a page break and a citation must
point at the right page.
"""
import json
import re
from collections import defaultdict

NUMBERED = re.compile(r"^\d+(\.\d+)*\.?\s")


# ---------- cleaning ----------
def is_real_heading(text: str) -> bool:
    m = NUMBERED.match(text)
    if m:
        depth = m.group(0).strip().rstrip(".").count(".") + 1
        return depth <= 2          # "4.2." ok, "2.1.23." not a heading
    return len(text) <= 60 and not text.endswith(".") and not text.lower().startswith("note")


def clean_records(records):
    pages_by_text = defaultdict(set)
    for r in records:
        pages_by_text[r["text"]].add(r["page"])

    n_pages = len({r["page"] for r in records})
    threshold = max(3, int(0.3 * n_pages))
    repeated = {t for t, p in pages_by_text.items() if len(p) >= threshold and len(t) >= 15}

    cleaned = []
    for r in records:
        if r["text"] in repeated:
            continue
        if r["category"] == "Title" and not is_real_heading(r["text"]):
            r = {**r, "category": "NarrativeText"}
        cleaned.append(r)
    return cleaned


# ---------- chunking ----------
def _make(pieces, heading, meta, kind, table_html=None):
    """pieces = [(page, text), ...]. Chunk text = heading, newline, then the pieces joined by newlines.
    `segments` = [page, start, end] character ranges of that text, one per piece."""
    body = "\n".join(t for _, t in pieces)
    segments, pos = [], len(heading) + 1
    for page, t in pieces:
        segments.append([page if page is not None else meta["page"], pos, pos + len(t)])
        pos += len(t) + 1
    c = {
        "text": f"{heading}\n{body}".strip(),
        "heading": heading,
        "kind": kind,
        "page": meta["page"],
        "pages": sorted({s[0] for s in segments if s[0] is not None}),
        "segments": segments,
        "policy_id": meta["policy_id"],
        "insurer": meta["insurer"],
    }
    if table_html:
        c["table_html"] = table_html
    return c


def _split_long(text, max_chars):
    parts, cur = [], ""
    for w in text.split():
        if len(cur) + len(w) + 1 > max_chars:
            parts.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        parts.append(cur)
    return parts


def chunk_by_headings(records, max_chars=1200):
    chunks, heading, buf, meta = [], "General", [], None   # buf holds (page, text) pieces

    def flush():
        nonlocal buf, meta
        if buf:
            chunks.append(_make(buf, heading, meta, "text"))
        buf, meta = [], None

    for r in records:
        if r["category"] == "Title":
            flush()
            heading = r["text"]
            continue

        if r["category"] == "Table":
            flush()
            parts = _split_long(r["text"], max_chars)
            for part in parts:
                html = r.get("table_html") if len(parts) == 1 else None
                chunks.append(_make([(r["page"], part)], heading, r, "table", html))
            continue

        if buf and len("\n".join(t for _, t in buf)) + len(r["text"]) > max_chars:
            flush()
        if meta is None:
            meta = r
        buf.append((r["page"], r["text"]))

    flush()
    return chunks


def merge_small(chunks, min_chars=150, max_chars=1200):
    out = []
    for c in chunks:
        prev = out[-1] if out else None
        if (prev and c["kind"] == "text" and prev["kind"] == "text"
                and prev["heading"] == c["heading"]
                and len(prev["text"]) < min_chars
                and len(prev["text"]) + len(c["text"]) <= max_chars):
            body = c["text"][len(c["heading"]):].strip()
            # c's body started at offset len(heading)+1 in c; it now starts at len(prev text)+1
            shift = len(prev["text"]) - len(c["heading"])
            prev["text"] += "\n" + body
            prev["segments"] += [[p, s + shift, e + shift] for p, s, e in c["segments"]]
            prev["pages"] = sorted(set(prev["pages"]) | set(c["pages"]))
        else:
            out.append(c)
    return out


def fallback_chunking(records, size=800, overlap=150):
    """Used only if a document produced zero headings (no structure detected)."""
    full = "\n".join(r["text"] for r in records)
    spans, pos = [], 0
    for r in records:
        spans.append((r["page"], pos, pos + len(r["text"])))
        pos += len(r["text"]) + 1

    base = len("Unstructured") + 1
    chunks, start = [], 0
    while start < len(full):
        end = min(start + size, len(full))
        segs = [[p, base + max(s, start) - start, base + min(e, end) - start]
                for p, s, e in spans if s < end and e > start]
        chunks.append({
            "text": f"Unstructured\n{full[start:end]}".strip(),
            "heading": "Unstructured",
            "kind": "text",
            "page": segs[0][0] if segs else records[0]["page"],
            "pages": sorted({s[0] for s in segs}),
            "segments": segs,
            "policy_id": records[0]["policy_id"],
            "insurer": records[0]["insurer"],
        })
        start += size - overlap
    return chunks


def adaptive_chunk(records):
    if any(r["category"] == "Title" for r in records):
        return merge_small(chunk_by_headings(records))
    return fallback_chunking(records)


if __name__ == "__main__":
    with open("../data/sample_policy_records.json", encoding="utf-8") as f:
        recs = json.load(f)

    recs = clean_records(recs)
    print(f"After cleaning: {len(recs)} records")

    chunks = adaptive_chunk(recs)
    with open("../data/sample_policy_chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)

    lens = [len(c["text"]) for c in chunks]
    print(f"Chunks: {len(chunks)} | avg {sum(lens)//len(lens)} chars | min {min(lens)} | max {max(lens)}")
    print(f"Table chunks: {sum(c['kind'] == 'table' for c in chunks)}")
    print(f"Chunks that run across a page break: {sum(len(c['pages']) > 1 for c in chunks)}")

    small = [c for c in chunks if len(c["text"]) < 100]
    print(f"\nChunks under 100 chars: {len(small)}")
    for c in small[:10]:
        print(f"p.{c['page']} | {c['kind']} | {c['text']!r}")