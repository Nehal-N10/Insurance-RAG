"""One-off: add page spans (`pages`, `segments`) to the already-tagged chunks.

Rebuilds the chunks from the saved parse and checks that every chunk's text is identical to the
tagged version, so the tags (and everything else) stay untouched. If anything differs it stops
without writing. A backup is saved next to the file first.

Run from src/:   python migrate_pages.py
"""
import json
import shutil
import sys

from chunking import adaptive_chunk, clean_records

RECORDS = "../data/sample_policy_records.json"
TAGGED = "../data/sample_policy_tagged.json"


def migrate(records_path=RECORDS, tagged_path=TAGGED):
    with open(records_path, encoding="utf-8") as f:
        rebuilt = adaptive_chunk(clean_records(json.load(f)))
    with open(tagged_path, encoding="utf-8") as f:
        tagged = json.load(f)

    if len(rebuilt) != len(tagged):
        sys.exit(f"Chunk count differs: rebuilt {len(rebuilt)} vs tagged {len(tagged)}. Nothing written.")
    for i, (n, o) in enumerate(zip(rebuilt, tagged)):
        if n["text"] != o["text"] or n["page"] != o["page"]:
            sys.exit(f"Chunk {i} differs (p.{o['page']}), nothing written.\n"
                     f"  tagged : {o['text'][:80]!r}\n  rebuilt: {n['text'][:80]!r}")

    shutil.copy(tagged_path, tagged_path + ".bak")
    for n, o in zip(rebuilt, tagged):
        o["pages"], o["segments"] = n["pages"], n["segments"]
    with open(tagged_path, "w", encoding="utf-8") as f:
        json.dump(tagged, f, indent=2, ensure_ascii=False)

    multi = sum(len(o["pages"]) > 1 for o in tagged)
    print(f"Added page spans to {len(tagged)} chunks ({multi} run across a page break). Tags unchanged.")
    print(f"Backup: {tagged_path}.bak")


if __name__ == "__main__":
    migrate()