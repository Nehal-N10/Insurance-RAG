"""Phase 8: Streamlit app.

    streamlit run src/app.py

Pick a policy (the bundled sample, or upload your own PDF), ask a question, and get a verdict with the
exact clause and page it came from. Everything runs on this computer: Ollama for the language model
and a local embedding model for search.
"""
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

import streamlit as st

import ollama
import qa
import tagging
from chunking import adaptive_chunk, clean_records
from indexing import PolicyIndex, add_flags

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SAMPLE_DIR = DATA_DIR / "index"            # the pre-built sample policy index
POLICIES_DIR = DATA_DIR / "policies"       # one sub-folder per uploaded policy, named by file hash
SAMPLE_LABEL = "Sample: Niva Bupa ReAssure 3.0"
FALLBACK_MODELS = ["llama3", "qwen2.5:7b"]
EXAMPLES = ["Is dental treatment covered?", "How long is the free look period?", "Is maternity covered?"]

# verdict -> (Streamlit message type, icon, what it means)
VERDICT_STYLE = {
    "Covered": ("success", "✅", "The policy pays for this."),
    "Not covered": ("error", "⛔", "An exclusion applies."),
    "Conditional": ("warning", "⚠️", "Covered only under conditions. Read the quoted clause."),
    "Information": ("info", "ℹ️", "A factual answer taken from the policy."),
    "Not addressed": ("info", "❔", "The policy text does not answer this."),
}
DISCLAIMER = ("This is a study project, not insurance or legal advice. Answers come from a local language model "
              "and can be wrong: read the quoted clause yourself and confirm with your insurer.")


# ---------- small helpers ----------
def file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:12]


def pages_label(pages) -> str:
    pages = sorted(set(p for p in pages if p is not None))
    if not pages:
        return ""
    return f"p.{pages[0]}" if len(pages) == 1 else f"pp.{pages[0]}–{pages[-1]}"


def md_escape(text) -> str:
    """Stop policy text or model output from being read as Markdown or LaTeX ($ starts a formula)."""
    text = re.sub(r"([\\`*_{}\[\]()#+!|<>~$])", r"\\\1", text or "")
    return re.sub(r"^(\d+)\.", r"\1\\.", text)


def installed_models():
    """(names of installed Ollama models, whether Ollama is reachable)."""
    try:
        resp = ollama.list()
        items = resp["models"] if isinstance(resp, dict) else resp.models
        names = []
        for m in items:
            name = (m.get("model") or m.get("name")) if isinstance(m, dict) else getattr(m, "model", None)
            if name:
                names.append(name)
        return sorted(set(names)), True
    except Exception:
        return [], False


def has_model(models, wanted) -> bool:
    return any(m.split(":")[0] == wanted.split(":")[0] for m in models)


def policy_label(folder: Path) -> str:
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    return f"{meta['name']} ({meta.get('pages', '?')} pages) · {folder.name}"


def list_policies() -> dict:
    """label -> index directory, sample first."""
    options = {}
    if (SAMPLE_DIR / "chunks.json").exists():
        options[SAMPLE_LABEL] = SAMPLE_DIR
    if POLICIES_DIR.exists():
        for meta_path in sorted(POLICIES_DIR.glob("*/meta.json")):
            folder = meta_path.parent
            if (folder / "index" / "chunks.json").exists():
                options[policy_label(folder)] = folder / "index"
    return options


@st.cache_resource(show_spinner="Loading the policy index...")
def load_index(directory: str):
    return PolicyIndex.load(directory)


# ---------- processing an uploaded PDF ----------
def process_pdf(pdf_bytes, filename, insurer="", status=lambda msg: None, progress=lambda frac: None):
    """parse -> clean -> chunk -> tag -> index, saved under data/policies/<hash>/.
    Returns (index_directory, was_cached). A half-finished build never leaves a folder behind."""
    digest = file_hash(pdf_bytes)
    final = POLICIES_DIR / digest
    if (final / "index" / "chunks.json").exists():
        return final / "index", True

    from ingest import elements_to_records, parse_policy_pdf      # slow import, only needed here

    POLICIES_DIR.mkdir(parents=True, exist_ok=True)
    work = POLICIES_DIR / f"{digest}.tmp"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    try:
        pdf_path = work / "policy.pdf"
        pdf_path.write_bytes(pdf_bytes)

        status("Reading the PDF (layout analysis and OCR; this is the slowest step)...")
        elements = parse_policy_pdf(str(pdf_path))
        records = clean_records(elements_to_records(elements, policy_id=digest, insurer=insurer or "Unknown"))
        if not records:
            raise ValueError("no readable text was found in this PDF")

        status("Splitting the policy into clauses...")
        chunks = adaptive_chunk(records)

        status(f"Labelling {len(chunks)} clauses with the language model...")
        for i, c in enumerate(chunks, 1):
            labels = tagging.tag_chunk(c)
            c["clause_types"], c["clause_type"] = labels, labels[0]
            progress(i / len(chunks))

        status("Building the search index...")
        index = PolicyIndex(add_flags(chunks))
        index.save(str(work / "index"))

        meta = {"name": filename, "insurer": insurer or "Unknown",
                "pages": max((r["page"] for r in records if r["page"]), default=0),
                "chunks": len(chunks), "created": time.strftime("%Y-%m-%d %H:%M")}
        (work / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        pdf_path.unlink()                      # keep the extracted text and index, not a copy of the PDF
        os.replace(work, final)
    except Exception:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return final / "index", False


def upload_panel(models):
    upload = st.file_uploader("Policy PDF", type=["pdf"], key="policy_pdf")
    insurer = st.text_input("Insurer (optional)", key="insurer_name")
    st.caption("Everything is processed on this computer and nothing is uploaded. A new policy takes a while "
               "(PDF analysis plus labelling every clause with the language model, roughly 10-20 minutes for a "
               "long policy). It is saved afterwards, so opening it again is instant.")
    if upload is None:
        return
    data = upload.getvalue()
    cached = (POLICIES_DIR / file_hash(data) / "index" / "chunks.json").exists()
    if not st.button("Open policy" if cached else "Process policy", type="primary"):
        return
    if not cached and not has_model(models, tagging.MODEL):
        st.error(f"Labelling needs the `{tagging.MODEL}` model. Run `ollama pull {tagging.MODEL}` and try again.")
        return

    status_box, bar = st.empty(), st.progress(0.0)
    try:
        index_dir, _ = process_pdf(data, upload.name, insurer, status_box.info, bar.progress)
    except Exception as e:                                         # surface the reason instead of a stack trace
        bar.empty()
        status_box.error(f"Could not process this PDF: {e}")
        return
    st.session_state["_select_next"] = policy_label(index_dir.parent)
    st.rerun()


# ---------- showing an answer ----------
def render_answer(r):
    style = VERDICT_STYLE.get(r["verdict"])
    if style is None:
        st.error("The model did not return a usable answer. Try again, or pick a different model.")
        for issue in r["issues"]:
            st.caption(f"• {issue}")
        return
    kind, icon, meaning = style
    getattr(st, kind)(f"**{r['verdict']}**: {meaning}", icon=icon)
    if r["explanation"]:
        st.markdown(md_escape(r["explanation"]))
    if r["quote"]:
        st.markdown("> " + md_escape(r["quote"]))
        where = pages_label(r["quote_pages"])
        if r["verified"]:
            st.caption(f"✔ Quote found in the policy text" + (f", {where}" if where else ""))
    if not r["verified"]:
        st.warning("I could not confirm this answer against the policy text, so treat it with extra caution.")
        with st.expander("Why not?"):
            for issue in r["issues"]:
                st.write(f"• {issue}")
    if r["verdict"] == "Not addressed":
        st.caption("Try rephrasing the question, or check the policy schedule or the insurer's website.")
    with st.expander(f"Clauses the model read ({len(r['used'])})"):
        for c in r["used"]:
            flags = (" · optional cover" if c.get("is_optional") else "") + (" · top match" if c.get("is_hit") else "")
            st.markdown(f"**{pages_label(c['pages'])} · {md_escape(c['heading'])}** · `{c.get('clause_type')}`{flags}")
            st.text(c["text"][len(c["heading"]):].strip()[:700])


def slim(res):
    """Keep only what the page needs to redraw an answer."""
    out = {k: res[k] for k in ("verdict", "explanation", "quote", "quote_pages", "match",
                               "verified", "issues", "retried")}
    out["used"] = [{"pages": c.get("pages") or [c["page"]], "heading": c["heading"], "text": c["text"],
                    "clause_type": c.get("clause_type"), "is_optional": c.get("is_optional", False),
                    "is_hit": c.get("is_hit", False)} for c in res["used"]]
    return out


# ---------- page ----------
def main():
    st.set_page_config(page_title="Insurance Policy Assistant", page_icon="🛡️", layout="wide")
    st.title("Insurance Policy Assistant")
    st.caption("Ask a question about a health insurance policy. Answers quote the policy and give the page. "
               "Everything runs on your computer.")

    models, ollama_ok = installed_models()
    if not ollama_ok:
        st.error("Ollama is not reachable. Open the Ollama app (or run `ollama serve` in a terminal), then reload this page.")
        st.stop()
    if not models:
        st.error("No Ollama models are installed. Run `ollama pull llama3`, then reload this page.")
        st.stop()

    policies = list_policies()
    if "_select_next" in st.session_state:                  # set by the upload panel before it reran the page
        st.session_state["policy_choice"] = st.session_state.pop("_select_next")

    with st.sidebar:
        st.header("Settings")
        default = next((i for i, m in enumerate(models) if m.startswith("llama3")), 0)
        model = st.selectbox("Answer model", models, index=default,
                             help="Evaluated with llama3 and qwen2.5:7b. Other models are untested.")
        label = st.selectbox("Policy", list(policies), key="policy_choice") if policies else None
        if st.button("Clear conversation"):
            st.session_state["chat"] = {"policy": label, "messages": []}
            st.rerun()

    with st.expander("Add your own policy PDF", expanded=not policies):
        upload_panel(models)

    if label is None:
        st.info("No policy is loaded yet. Add a PDF above.")
        st.stop()

    index = load_index(str(policies[label]))
    qa.MODEL = model
    with st.sidebar:
        pages = [p for c in index.chunks for p in (c.get("pages") or [c["page"]]) if p]
        st.caption(f"{len(index.chunks)} clauses indexed" + (f" · {max(pages)} pages" if pages else ""))

    chat = st.session_state.get("chat")
    if not chat or chat["policy"] != label:
        chat = st.session_state["chat"] = {"policy": label, "messages": []}
    messages = chat["messages"]

    for m in messages:
        with st.chat_message(m["role"]):
            if m["role"] == "user":
                st.markdown(md_escape(m["content"]))
            else:
                render_answer(m["result"])

    question = st.chat_input("Ask a question about this policy")
    question = question or st.session_state.pop("pending_question", None)
    if not messages and not question:
        st.write("Try one of these:")
        for col, ex in zip(st.columns(len(EXAMPLES)), EXAMPLES):
            if col.button(ex):
                st.session_state["pending_question"] = ex
                st.rerun()

    if question:
        messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(md_escape(question))
        with st.chat_message("assistant"):
            try:
                with st.spinner("Reading the policy..."):
                    result = slim(qa.answer(index, question))
            except Exception as e:
                st.error(f"Something went wrong while answering: {e}")
                messages.pop()
            else:
                render_answer(result)
                messages.append({"role": "assistant", "result": result})

    st.divider()
    st.caption(DISCLAIMER)


if __name__ == "__main__":
    main()