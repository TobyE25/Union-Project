#!/usr/bin/env python3
"""
app.py — Streamlit web interface for the GenAI PDF pipeline.

Run with:
    streamlit run app.py
"""

import io
import re
import sys
import time
import queue
import pathlib
import tempfile
import threading
import traceback

import streamlit as st
import pandas as pd

# ── make ai_conversion importable ────────────────────────────────────────────
_here = pathlib.Path(__file__).parent
sys.path.insert(0, str(_here / "ai_conversion"))

from openai import OpenAI
from genai_pipeline import (
    pdf_to_images, image_to_b64, _try_parse_json,
    tables_to_dfs, save_combined_docx,
    NEBIUS_BASE_URL, DEFAULT_MODEL,
    EXTRACT_PROMPT, STAMP_RETRY_PROMPT, CONTINUATION_HINT,
)

# ── Constants ─────────────────────────────────────────────────────────────────

MODELS = [
    "Qwen/Qwen2.5-VL-72B-Instruct",
    "google/gemma-3-27b-it-fast",
    "google/gemma-3-27b-it",
]

MODEL_NOTES = {
    "Qwen/Qwen2.5-VL-72B-Instruct": "Best accuracy for tables — ~2 min/page",
    "google/gemma-3-27b-it-fast":   "Good balance of speed and accuracy",
    "google/gemma-3-27b-it":        "Standard Gemma — slightly slower than Fast",
}

# ── Background pipeline ───────────────────────────────────────────────────────

def _llm_call(client, model, b64, prompt, log, max_retries=6):
    """Streaming LLM call with 529 retry and live char-count updates."""
    messages = [
        {
            "role": "system",
            "content": "You are a precise document extraction assistant. "
                       "Return valid JSON only — never add markdown or explanation.",
        },
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text", "text": prompt},
            ],
        },
    ]
    for attempt in range(max_retries):
        try:
            chunks, n_chars, last_update = [], 0, 0
            with client.chat.completions.create(
                model=model, messages=messages,
                max_tokens=4096, temperature=0.0, stream=True,
            ) as stream:
                for chunk in stream:
                    delta = chunk.choices[0].delta.content or ""
                    chunks.append(delta)
                    n_chars += len(delta)
                    if n_chars - last_update >= 500:
                        log(f"    … {n_chars:,} chars received")
                        last_update = n_chars
            return "".join(chunks).strip()
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if status == 529:
                wait = 15 * (2 ** attempt)
                log(f"    ⚠ Nebius overloaded (529) — waiting {wait}s "
                    f"(attempt {attempt + 1}/{max_retries})")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("Nebius still returning 529 after all retries — try again later")


def run_pipeline(pdf_bytes, filename, api_key, model, dpi, log_q, result_q):
    """Full extraction pipeline; runs in a background thread."""

    def log(msg):
        log_q.put(msg)

    try:
        stem   = pathlib.Path(filename).stem
        client = OpenAI(api_key=api_key, base_url=NEBIUS_BASE_URL, timeout=2000.0)

        # Write PDF bytes to a temp file so pdf_to_images can read it
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(pdf_bytes)
            tmp_pdf = pathlib.Path(f.name)

        log(f"Rendering '{filename}' at {dpi} DPI …")
        images = pdf_to_images(tmp_pdf, dpi=dpi)
        tmp_pdf.unlink(missing_ok=True)
        n_pages = len(images)
        log(f"Found {n_pages} page(s) — sending to {model}")

        page_data_list  = []
        raw_extractions = []
        last_headers    = None

        for i, img in enumerate(images, start=1):
            log(f"\n── Page {i} / {n_pages} " + "─" * 35)
            log("  Encoding image …")
            b64 = image_to_b64(img)

            # Inject previous page's column headers as context
            prompt = EXTRACT_PROMPT
            if last_headers:
                hint   = CONTINUATION_HINT.format(
                    headers=", ".join(f'"{h}"' for h in last_headers)
                )
                prompt = hint + prompt

            log("  Sending to API …")
            try:
                raw  = _llm_call(client, model, b64, prompt, log)
                data = _try_parse_json(raw)

                if data is None:
                    log("  JSON parse failed — retrying with stamp-aware prompt …")
                    raw2 = _llm_call(client, model, b64, STAMP_RETRY_PROMPT, log)
                    data = _try_parse_json(raw2)
                    raw  = raw + "\n\n--- RETRY ---\n\n" + (raw2 or "")
                    log("  Retry succeeded" if data else "  Retry also failed — saving raw text")

                if data is None:
                    data = {
                        "page_type": "text",
                        "continued_from_previous_page": False,
                        "tables": [], "text_blocks": [raw],
                    }

                n_tables = len(data.get("tables", []))
                n_text   = len(data.get("text_blocks", []))
                cont     = data.get("continued_from_previous_page", False)
                log(f"  ✓ type={data.get('page_type','?')}  "
                    f"tables={n_tables}  text_blocks={n_text}  "
                    f"continued={cont}")

                # Track last table's headers for next page context
                for tbl in reversed(data.get("tables", [])):
                    if tbl.get("headers"):
                        last_headers = tbl["headers"]
                        break

            except Exception as exc:
                log(f"  ✗ ERROR: {exc}")
                data = {
                    "page_type": "text", "tables": [],
                    "text_blocks": [f"[extraction failed: {exc}]"],
                }
                raw = str(exc)

            page_data_list.append((i, data))
            raw_extractions.append(f"=== Page {i} ===\n{raw}")

        log("\n── Saving outputs " + "─" * 42)
        output_files = {}

        # ── Raw TXT ──────────────────────────────────────────────────────────
        raw_bytes = "\n\n".join(raw_extractions).encode("utf-8")
        output_files["raw"] = (f"{stem}_raw.txt", raw_bytes, "text/plain")
        log(f"  ✓ {stem}_raw.txt")

        # ── Excel ─────────────────────────────────────────────────────────────
        tables = tables_to_dfs(page_data_list)
        if tables:
            buf = io.BytesIO()
            with pd.ExcelWriter(buf, engine="openpyxl") as writer:
                for page_num, t_idx, title, df in tables:
                    sheet = re.sub(r"[\\/*?:\[\]]", "",
                                   f"P{page_num}_T{t_idx}_{title}")[:31]
                    df.to_excel(writer, sheet_name=sheet, index=False)
            output_files["xlsx"] = (
                f"{stem}_tables.xlsx",
                buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
            log(f"  ✓ {stem}_tables.xlsx ({len(tables)} sheet(s))")
        else:
            log("  No tables found — Excel not generated")

        # ── DOCX ──────────────────────────────────────────────────────────────
        has_content = any(
            data.get("text_blocks") or data.get("tables")
            for _, data in page_data_list
        )
        if has_content:
            with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as f:
                docx_tmp = pathlib.Path(f.name)
            save_combined_docx(page_data_list, docx_tmp)
            docx_bytes_data = docx_tmp.read_bytes()
            docx_tmp.unlink(missing_ok=True)
            output_files["docx"] = (
                f"{stem}_combined.docx",
                docx_bytes_data,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
            log(f"  ✓ {stem}_combined.docx")

        log("\n✅  All done!")
        result_q.put({"status": "done", "files": output_files})

    except Exception as exc:
        log(f"\n❌  FATAL ERROR: {exc}\n{traceback.format_exc()}")
        result_q.put({"status": "error", "error": str(exc)})


# ── Streamlit UI ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Scanned PDF Processor",
    page_icon="📄",
    layout="wide",
)

st.title("📄 Scanned PDF Processor")
st.caption(
    "Upload a scanned PDF — AI reads every page and extracts tables "
    "into Excel and text into Word."
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    api_key = st.text_input(
        "Nebius AI API Key",
        type="password",
        placeholder="sk-…",
        help="Get your key at studio.nebius.ai",
    )
    if api_key:
        st.success("API key set ✓")
    else:
        st.warning("Enter your Nebius AI API key to get started")

    st.divider()

    model = st.selectbox(
        "Model",
        options=MODELS,
        index=0,
    )
    st.caption(MODEL_NOTES.get(model, ""))

    st.divider()

    dpi = st.select_slider(
        "Scan quality (DPI)",
        options=[100, 150, 200, 300],
        value=150,
        help="Higher = better accuracy but slower and costs more tokens.",
    )
    st.caption({
        100: "Fast — lower quality",
        150: "Recommended for most documents",
        200: "Higher quality — noticeably slower",
        300: "Maximum — use for very small print",
    }.get(dpi, ""))

    st.divider()
    st.markdown("""
**How it works**
1. Upload a scanned PDF
2. Each page is sent to the AI vision model
3. Tables → Excel spreadsheet
4. Text → Word document
5. Download your files
""")

# ── Main area ─────────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Upload a scanned PDF",
    type=["pdf"],
    help="Payroll tables, membership records, contracts — any scanned document",
)

if uploaded and not api_key:
    st.warning("👈 Please enter your Nebius AI API key in the sidebar to continue.")

elif uploaded and api_key:
    st.info(f"**{uploaded.name}** — ready to process")

    if st.button("▶ Run extraction", type="primary", use_container_width=False):

        log_q    = queue.Queue()
        result_q = queue.Queue()

        thread = threading.Thread(
            target=run_pipeline,
            args=(
                uploaded.getbuffer().tobytes(),
                uploaded.name,
                api_key,
                model,
                dpi,
                log_q,
                result_q,
            ),
            daemon=True,
        )
        thread.start()

        # ── Live progress log ─────────────────────────────────────────────────
        st.subheader("Live progress")
        log_box = st.empty()
        logs    = []

        while thread.is_alive() or not log_q.empty():
            changed = False
            while not log_q.empty():
                logs.append(log_q.get_nowait())
                changed = True
            if changed:
                log_box.code("\n".join(logs), language=None)
            time.sleep(0.3)

        # Final drain
        while not log_q.empty():
            logs.append(log_q.get_nowait())
        log_box.code("\n".join(logs), language=None)

        result = result_q.get()

        # ── Results ───────────────────────────────────────────────────────────
        if result["status"] == "done":
            st.success("✅ Extraction complete!")
            st.subheader("📥 Download files")

            files = result["files"]
            icons  = {"xlsx": "📊", "docx": "📝", "raw": "🔍"}
            labels = {
                "xlsx": "Excel spreadsheet (.xlsx)",
                "docx": "Word document (.docx)",
                "raw":  "Raw AI output (.txt)",
            }

            cols = st.columns(max(len(files), 1))
            for col, (key, (fname, data, mime)) in zip(cols, files.items()):
                with col:
                    st.download_button(
                        label=f"{icons.get(key, '📄')} {labels.get(key, fname)}",
                        data=data,
                        file_name=fname,
                        mime=mime,
                        use_container_width=True,
                    )
        else:
            st.error(f"❌ Processing failed: {result['error']}")
            st.info("Check the log above for details. Common causes: invalid API key, "
                    "Nebius overloaded (try again in a few minutes), unsupported PDF format.")
