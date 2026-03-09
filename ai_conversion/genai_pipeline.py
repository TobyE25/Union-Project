#!/usr/bin/env python3
"""
genai_pipeline.py — GenAI-powered PDF → structured data pipeline via Nebius AI.

Sends each PDF page as an image to a vision LLM which simultaneously:
  • performs OCR
  • understands table structure
  • returns clean structured JSON

Output per PDF:
  outputs/<stem>/<stem>_tables_ai_only.xlsx   — all extracted tables (one sheet per table)
  outputs/<stem>/<stem>_text_ai_only.docx     — narrative / free text
  outputs/<stem>/<stem>_raw_ai_only.txt       — raw LLM extractions (useful for debugging)

Dependencies:
    pip install openai pymupdf Pillow pandas openpyxl python-docx

No Tesseract required.

Usage:
    # Set your Nebius AI key first (get it from studio.nebius.ai):
    set NEBIUS_API_KEY=your_key_here          (Windows)
    export NEBIUS_API_KEY=your_key_here       (Linux/Mac)

    python genai_pipeline.py SCAN0000.PDF
    python genai_pipeline.py SCAN0000.PDF SCAN0001.PDF
    python genai_pipeline.py SCAN0001.PDF --dpi 100 --out-dir outputs/genai/

    # Override model or API key inline:
    python genai_pipeline.py doc.pdf --model Qwen/Qwen2.5-VL-72B-Instruct
    python genai_pipeline.py doc.pdf --api-key sk-...
"""

import os
import sys
import re
import json
import base64
import argparse
import pathlib
import io
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

# Load .env file automatically (looks in cwd and parent directories)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed; rely on env vars being set manually

import pandas as pd
from PIL import Image
from tqdm import tqdm

# ── PDF rendering ─────────────────────────────────────────────────────────────
try:
    import fitz          # pymupdf — no poppler needed on Windows
    HAS_PYMUPDF = True
except ImportError:
    HAS_PYMUPDF = False

try:
    from pdf2image import convert_from_path
    HAS_PDF2IMAGE = True
except ImportError:
    HAS_PDF2IMAGE = False

# ── OpenAI-compatible client (works with Nebius AI) ───────────────────────────
try:
    from openai import OpenAI
except ImportError:
    print("ERROR: openai package not installed.  Run: pip install openai")
    sys.exit(1)

# ── Optional DOCX output ──────────────────────────────────────────────────────
try:
    from docx import Document
    from docx.shared import Pt
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False
    print("NOTE: python-docx not installed — .docx output disabled.  Run: pip install python-docx")


# =============================================================================
# Configuration
# =============================================================================

NEBIUS_BASE_URL = "https://api.studio.nebius.ai/v1/"

# Project layout — used to mirror source_data/ structure under ai_outputs/
_SCRIPT_DIR   = pathlib.Path(__file__).parent.resolve()
_PROJECT_ROOT = _SCRIPT_DIR.parent
_SOURCE_ROOT  = _PROJECT_ROOT / "source_data"
_AI_OUT_ROOT  = _PROJECT_ROOT / "ai_outputs"

# Best vision model on Nebius AI for document understanding.
# Alternatives (also vision-capable, cheaper but less accurate):
#   "google/gemma-3-27b-it"         ($0.10/1M in)
#   "nvidia/Nemotron-Nano-V2-12b"   ($0.07/1M in)
DEFAULT_MODEL = "Qwen/Qwen2.5-VL-72B-Instruct"

# Prompt sent with every page image.
# Instructs the model to return structured JSON only.
EXTRACT_PROMPT = """\
Analyse this scanned document page. Extract content to your best judgement and return ONLY valid JSON — \
no markdown code fences, no explanation, nothing outside the JSON object.

Required structure:
{
  "page_type": "table" | "text" | "mixed",
  "continued_from_previous_page": true | false,
  "tables": [
    {
      "title": "Table title if visible above it, otherwise null",
      "headers": ["Column A", "Column B", "..."],
      "rows": [
        ["value1", "value2", "..."],
        "..."
      ]
    }
  ],
  "text_blocks": [
    "First paragraph or heading",
    "Second paragraph",
    "..."
  ]
}

Rules:
1. Copy all printed text and numbers EXACTLY as printed — do not correct spelling. \
Exception: REMOVE thousands-separator commas from all numbers (write 1329.29 not 1,329.29; write 111592.02 not 111,592.02). \
2. Empty or unreadable cells → use "" (empty string). \
3. If the page contains BOTH tables and narrative text, set page_type to "mixed" and populate both arrays. \
4. There are no lines in column headers — only the text that appears in the top row of the table. So for example the first row in employee column is "AC11 CHISINGA CHIPAW" then under "DEPT" fill out the next department column which would be "ACCTS" for the first row.  \
5. Column headers go in "headers" — these are ONLY the printed label row at the very top of the table. 
Never treat a data row as a header, even if it appears first. Many tables are multiple pages long with the header only on the first page. \
6. COLUMN ALIGNMENT: Every cell value must be placed in the column it visually aligns with. \
Count columns carefully left-to-right. If a row has fewer values than there are columns, \
pad the missing positions with "" — do NOT shift values left to fill gaps.
7. text_blocks should hold any heading, paragraph, footer, or label that is NOT inside a table. \
NEVER put table data rows into text_blocks. If a line contains an employee ID, row number, or \
values that visually align with table columns, it MUST go into rows[], not text_blocks.
8. If the page is blank or only contains a page number, return \
{"page_type":"text","continued_from_previous_page":false,"tables":[],"text_blocks":[]}.
9. STAMPS & OVERLAYS: If a rubber stamp, handwritten mark, or physical overlay partially obscures the page, \
ignore it entirely and extract the printed content beneath and around it. \
CRITICAL — a stamp must NEVER affect column alignment, cause values to shift left/right, \
merge two columns into one cell, or cause rows to be omitted. \
Treat each column position as fixed: if a stamp covers part of a row, \
use "" for unreadable cells but keep all other cells in their correct column positions.
10. CONTINUATION: Set "continued_from_previous_page" to true if this page's table has no column header row \
at the top — i.e. it begins directly with data rows that continue from the previous page.
11. There may be total lines at the bottom of the table (e.g DEDUCTION TOTAL or COMPANY TOTALS), usally total lines are in bold text, could you try to put this in at the bottom of the table as a special line. \
12. Use your best judgment to get the right info out of the page, but always return valid JSON in the specified structure. \
Set to false if this page starts a new table with its own header row.
13. MULTI-LINE CELLS: Some cells visually span multiple printed lines within the same row — \
for example a "Male" or "Female" column cell that contains a total number on one line followed \
by "Age groups" and percentage breakdowns on subsequent lines \
(e.g. "Total No. 1125\\nAge groups\\n20 - 35 (40%)\\n36 - 55 (35%)\\n56 - 65 (25%)"). \
Combine ALL lines that belong to the same cell into a SINGLE string value, \
using "\\n" as a separator between sub-lines. \
Do NOT create a new table row for each printed sub-line — the entire multi-line content \
is ONE cell value in ONE row. The row boundary is defined by the leftmost column (e.g. company name) \
changing to a new entry, not by a new printed line appearing.
"""

# Retry prompt used when the first attempt fails to return valid JSON
# (e.g. because a stamp confused the model)
STAMP_RETRY_PROMPT = """\
The previous extraction attempt returned invalid JSON. Try again on this page.

IMPORTANT: This page may have a rubber stamp, handwritten annotation, or physical mark overlaid on it. \
IGNORE any stamps or marks completely — extract only the underlying printed/typed text.

Return ONLY valid JSON — no markdown, no explanation — using this structure:
{
  "page_type": "table" | "text" | "mixed",
  "continued_from_previous_page": true | false,
  "tables": [{"title": null, "headers": [...], "rows": [[...]]}],
  "text_blocks": [...]
}

If you genuinely cannot read the page at all, return exactly:
{"page_type":"text","continued_from_previous_page":false,"tables":[],"text_blocks":["[page unreadable due to overlay]"]}
"""


# Prepended to the main prompt when the previous page contained a table.
# Gives the model the exact column names so it can handle headerless continuation pages.
CONTINUATION_HINT = """\
CONTEXT FROM PREVIOUS PAGE: The previous page contained a table with these columns:
  {headers}
If this page continues that table (i.e. no column header row is visible at the top — \
the page begins directly with data rows), use those column names and set \
"continued_from_previous_page": true. Every data row on this page belongs in rows[] \
using that column order — do NOT put data rows into text_blocks.
If this page starts a fresh table with its own visible header row, ignore the above \
and set "continued_from_previous_page": false.

"""


# =============================================================================
# Step 1 — PDF → list of PIL Images
# =============================================================================

def pdf_to_images(pdf_path, dpi=300):
    """
    Render each page of pdf_path as a PIL Image.
    150 DPI is a good balance of quality vs. API token cost for vision models.
    Use 300 DPI for very small text or dense tables.
    """
    if HAS_PYMUPDF:
        doc  = fitz.open(str(pdf_path))
        zoom = dpi / 72
        mat  = fitz.Matrix(zoom, zoom)
        imgs = []
        for page in doc:
            pix = page.get_pixmap(matrix=mat, alpha=False)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            imgs.append(img)
        return imgs

    if HAS_PDF2IMAGE:
        return convert_from_path(str(pdf_path), dpi=dpi)

    raise RuntimeError(
        "No PDF rendering backend found.\n"
        "  pip install pymupdf        (recommended — no extra system deps)\n"
        "  pip install pdf2image      (also requires poppler)"
    )


# =============================================================================
# Step 2 — PIL Image → base64 JPEG string
# =============================================================================

def image_to_b64(img, quality=95, max_side=2000):
    """
    Encode a PIL Image as a base64 JPEG string for the API.
    Downscales if either dimension exceeds max_side to control token cost.
    """
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        img   = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# =============================================================================
# Step 3 — Send one page to the vision LLM and parse the JSON response
# =============================================================================

def _try_parse_json(raw):
    """Attempt to extract a valid JSON dict from a raw string. Returns dict or None."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Strip markdown fences the model may have added (```json ... ```)
    cleaned = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.MULTILINE)
    cleaned = re.sub(r"\s*```$",          "", cleaned, flags=re.MULTILINE).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Last resort — find the outermost {...} block
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass

    return None


def _call_llm(client, model, b64, prompt, page_label="page", max_retries=6):
    """
    Send one image + prompt to the vision LLM and return the raw response string.
    Uses streaming so a live character counter shows progress within each page.
    Retries automatically on 529 (server overload) with exponential backoff.
    """
    messages = [
        {
            "role": "system",
            "content": "You are a precise document extraction assistant. "
                       "Return valid JSON only — never add markdown or explanation.",
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                },
                {
                    "type": "text",
                    "text": prompt,
                },
            ],
        },
    ]
    for attempt in range(max_retries):
        try:
            chunks = []
            tqdm.write(f"  {page_label}: sending request ...")
            with tqdm(desc=f"  {page_label} receiving",
                      unit=" chars", leave=False, dynamic_ncols=True) as pbar:
                with client.chat.completions.create(
                    model=model, messages=messages,
                    max_tokens=4096, temperature=0.0, stream=True,
                ) as stream:
                    for chunk in stream:
                        delta = chunk.choices[0].delta.content or ""
                        chunks.append(delta)
                        pbar.update(len(delta))
            return "".join(chunks).strip()
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if status == 529:
                wait = 15 * (2 ** attempt)   # 15s, 30s, 60s, 120s, 240s, 480s
                tqdm.write(f"  {page_label}: 529 overload — waiting {wait}s before retry {attempt + 1}/{max_retries} ...")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError(f"Nebius returned 529 on all {max_retries} attempts — server overloaded")


def extract_page(client, model, img, page_num, prev_headers=None):
    """
    Send a page image to the Nebius AI vision model and return a parsed dict:
      {
        "page_type": "table" | "text" | "mixed",
        "continued_from_previous_page": true | false,
        "tables":     [ {"title": ..., "headers": [...], "rows": [[...], ...]} ],
        "text_blocks": [ "...", ... ]
      }
    prev_headers: column headers from the last table on the previous page. When
    provided, a hint is prepended to the prompt so the model knows the column
    structure in case this page is a headerless continuation.
    Falls back to a stamp-aware retry prompt if the first attempt returns invalid JSON.
    """
    b64 = image_to_b64(img)

    prompt = EXTRACT_PROMPT
    if prev_headers:
        hint   = CONTINUATION_HINT.format(headers=", ".join(f'"{h}"' for h in prev_headers))
        prompt = hint + prompt

    label = f"Page {page_num}"

    # ── First attempt ─────────────────────────────────────────────────────────
    raw  = _call_llm(client, model, b64, prompt, page_label=label)
    data = _try_parse_json(raw)
    if data is not None:
        return data, raw

    # ── Retry with stamp-aware prompt ─────────────────────────────────────────
    tqdm.write(f"  {label}: JSON parse failed — retrying with stamp-aware prompt")
    raw2  = _call_llm(client, model, b64, STAMP_RETRY_PROMPT, page_label=f"{label} retry")
    data2 = _try_parse_json(raw2)
    if data2 is not None:
        tqdm.write(f"  Page {page_num}: retry succeeded")
        return data2, raw + "\n\n--- RETRY ---\n\n" + raw2

    # ── Give up — preserve raw text so nothing is lost ────────────────────────
    tqdm.write(f"  Page {page_num}: could not parse JSON after retry — saving raw text")
    return (
        {"page_type": "text", "continued_from_previous_page": False,
         "tables": [], "text_blocks": [raw]},
        raw + "\n\n--- RETRY ---\n\n" + raw2,
    )


# =============================================================================
# Step 4 — Convert extracted data to DataFrames and save outputs
# =============================================================================

_THOUSANDS_COMMA = re.compile(r'(?<=\d),(?=\d{3}(?:[.,]|$))')

def _clean_cell(v):
    """Strip thousands-separator commas from numeric strings (1,329.29 → 1329.29)."""
    if isinstance(v, str):
        return _THOUSANDS_COMMA.sub("", v)
    return v


def _make_df(tbl, page_num, t_idx):
    """Build a normalised DataFrame from a raw table dict."""
    headers = tbl.get("headers") or []
    rows    = tbl.get("rows")    or []
    if not rows:
        return None, None
    n_cols  = max(len(headers), max((len(r) for r in rows), default=0))
    headers = headers + [""] * (n_cols - len(headers))
    rows    = [[_clean_cell(v) for v in list(r)] + [""] * (n_cols - len(r)) for r in rows]
    df      = pd.DataFrame(rows, columns=headers if headers else None)
    title   = tbl.get("title") or f"P{page_num}_T{t_idx}"
    return df, title


def tables_to_dfs(page_data_list):
    """
    Collect all tables from all pages and merge continuation pages.

    When a page is marked continued_from_previous_page=True its first table is
    appended to the last accumulated table (provided column counts match).
    Subsequent tables on that page — and any page not marked as a continuation —
    start a new sheet entry.

    Returns list of (start_page_num, sheet_idx, title, DataFrame).
    """
    # Build a flat list of (page_num, is_continuation, title, df)
    flat = []
    for page_num, data in page_data_list:
        page_is_continuation = data.get("continued_from_previous_page", False)
        for t_idx, tbl in enumerate(data.get("tables", []), start=1):
            df, title = _make_df(tbl, page_num, t_idx)
            if df is None:
                continue
            # Only the first table on a continuation page inherits the flag
            is_cont = page_is_continuation and t_idx == 1
            flat.append((page_num, is_cont, title, df))

    if not flat:
        return []

    # Merge consecutive continuation tables
    merged = []  # list of (start_page, title, df)
    for page_num, is_cont, title, df in flat:
        if is_cont and merged:
            prev_page, prev_title, prev_df = merged[-1]
            if len(df.columns) == len(prev_df.columns):
                # Drop repeated header row if the model included it in the data
                if list(df.columns) and list(df.iloc[0]) == list(prev_df.columns):
                    df = df.iloc[1:].reset_index(drop=True)
                # Use positional column alignment to handle duplicate column names
                orig_cols        = list(prev_df.columns)
                prev_df.columns  = range(len(orig_cols))
                df.columns       = range(len(orig_cols))
                merged_df        = pd.concat([prev_df, df], ignore_index=True)
                merged_df.columns = orig_cols
                merged[-1]       = (prev_page, prev_title, merged_df)
                continue
        merged.append((page_num, title, df))

    return [(page_num, idx + 1, title, df)
            for idx, (page_num, title, df) in enumerate(merged)]


def save_xlsx(tables, out_path):
    """Write all tables to an Excel workbook, one sheet per table."""
    with pd.ExcelWriter(str(out_path), engine="openpyxl") as writer:
        for page_num, t_idx, title, df in tables:
            # Sheet names max 31 chars, no special chars
            raw_name   = f"P{page_num}_T{t_idx}_{title}"
            sheet_name = re.sub(r"[\\/*?:\[\]]", "", raw_name)[:31]
            df.to_excel(writer, sheet_name=sheet_name, index=False)


def _merge_table_dicts(page_data_list):
    """
    Merge continuation table dicts across pages (mirrors tables_to_dfs logic).
    Returns dict mapping start_page_num -> list of merged table dicts.
    The first table on a continuation page is appended to the previous table's
    rows; subsequent tables on that page start new entries.
    """
    flat = []
    for page_num, data in page_data_list:
        page_is_continuation = data.get("continued_from_previous_page", False)
        for t_idx, tbl in enumerate(data.get("tables", []), start=1):
            if not tbl.get("rows") and not tbl.get("headers"):
                continue
            is_cont = page_is_continuation and t_idx == 1
            flat.append((page_num, is_cont, tbl))

    if not flat:
        return {}

    merged = []  # list of (start_page, merged_tbl_dict)
    for page_num, is_cont, tbl in flat:
        if is_cont and merged:
            prev_page, prev_tbl = merged[-1]
            prev_n = max(len(prev_tbl.get("headers") or []),
                         max((len(r) for r in prev_tbl.get("rows") or []), default=0))
            curr_n = max(len(tbl.get("headers") or []),
                         max((len(r) for r in tbl.get("rows") or []), default=0))
            if prev_n == curr_n or prev_n == 0 or curr_n == 0:
                new_rows = list(tbl.get("rows") or [])
                # Drop repeated header row if the model echoed it as data
                prev_headers = prev_tbl.get("headers") or []
                if new_rows and prev_headers and list(new_rows[0]) == list(prev_headers):
                    new_rows = new_rows[1:]
                prev_tbl["rows"] = (prev_tbl.get("rows") or []) + new_rows
                continue  # extend merged[-1], don't start a new entry
        merged.append((page_num, tbl))

    result = {}
    for start_page, tbl in merged:
        result.setdefault(start_page, []).append(tbl)
    return result


def save_combined_docx(page_data_list, out_path):
    """
    Write a single Word document with text and tables interleaved in page order.
    Multi-page tables are merged into one Word table (written at the page where
    they start); text blocks from every page still appear under their page heading.
    """
    if not HAS_DOCX:
        return
    doc = Document()

    # Pre-merge continuation tables so each logical table appears once
    merged_tables_by_page = _merge_table_dicts(page_data_list)

    for page_num, data in page_data_list:
        text_blocks = data.get("text_blocks", [])
        page_tables = merged_tables_by_page.get(page_num, [])
        if not text_blocks and not page_tables:
            continue

        doc.add_heading(f"Page {page_num}", level=1)

        # ── text blocks ───────────────────────────────────────────────────────
        for block in text_blocks:
            text = block.strip()
            if not text:
                continue
            if len(text) < 80 and text[-1:] not in ".,:;":
                doc.add_heading(text, level=2)
            else:
                p = doc.add_paragraph(text)
                for run in p.runs:
                    run.font.size = Pt(11)

        # ── merged tables (full span, not just this page's portion) ──────────
        for tbl in page_tables:
            title   = tbl.get("title")
            headers = tbl.get("headers") or []
            rows    = tbl.get("rows")    or []
            if not headers and not rows:
                continue

            if title:
                doc.add_heading(title, level=2)

            n_cols = max(
                len(headers),
                max((len(r) for r in rows), default=0),
            )
            if n_cols == 0:
                continue

            word_tbl = doc.add_table(rows=1 + len(rows), cols=n_cols)
            word_tbl.style = "Table Grid"

            # Header row — bold
            for col_i, h in enumerate(headers[:n_cols]):
                cell = word_tbl.rows[0].cells[col_i]
                cell.text = str(h)
                for run in cell.paragraphs[0].runs:
                    run.bold = True

            # Data rows
            for row_i, row in enumerate(rows, start=1):
                for col_i, val in enumerate(row[:n_cols]):
                    word_tbl.rows[row_i].cells[col_i].text = str(val) if val is not None else ""

            doc.add_paragraph()  # breathing room after each table

    doc.save(str(out_path))


# =============================================================================
# Main per-PDF processing
# =============================================================================

def process_pdf(pdf_path, client, model, dpi=150, workers=1, out_dir=None):
    pdf_path = pathlib.Path(pdf_path).resolve()
    stem     = pdf_path.stem
    if out_dir is not None:
        out_dir = pathlib.Path(out_dir) / f"{stem}_ai_processed"
    else:
        # Mirror source_data/ structure under ai_outputs/ at project root.
        # e.g.  source_data/Tables/foo.PDF  →  ai_outputs/Tables/foo_ai_processed/
        # Falls back to next to the PDF if it isn't under source_data/.
        try:
            rel     = pdf_path.relative_to(_SOURCE_ROOT)
            out_dir = _AI_OUT_ROOT / rel.parent / f"{stem}_ai_processed"
        except ValueError:
            out_dir = pdf_path.parent / f"{stem}_ai_processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  {pdf_path.name}  [model: {model}]")
    print(f"{'='*60}")

    # Render pages
    print(f"  Rendering at {dpi} DPI ...")
    images = pdf_to_images(pdf_path, dpi=dpi)
    n_pages = len(images)
    print(f"  {n_pages} page(s)  [workers: {workers}]")

    raw_by_page  = {}   # page_num -> raw string
    data_by_page = {}   # page_num -> parsed dict

    if workers == 1:
        # Sequential — header context flows page-to-page
        last_headers = None
        for i, img in enumerate(tqdm(images, desc="  Pages", unit="pg"), start=1):
            try:
                data, raw = extract_page(client, model, img, i, prev_headers=last_headers)
                n_tables = len(data.get("tables", []))
                n_text   = len(data.get("text_blocks", []))
                tqdm.write(f"  Page {i}: type={data.get('page_type','?')}  tables={n_tables}  text_blocks={n_text}")
                for tbl in reversed(data.get("tables", [])):
                    if tbl.get("headers"):
                        last_headers = tbl["headers"]
                        break
            except Exception as exc:
                tqdm.write(f"  Page {i}: ERROR: {exc}")
                data = {"page_type": "text", "tables": [], "text_blocks": [f"[extraction failed: {exc}]"]}
                raw  = str(exc)
            data_by_page[i] = data
            raw_by_page[i]  = raw
    else:
        # Parallel — pages sent concurrently; header context not available
        print("  (parallel mode: per-page header context disabled)")
        pbar = tqdm(total=n_pages, desc="  Pages", unit="pg")

        def _task(args):
            i, img = args
            return i, extract_page(client, model, img, i, prev_headers=None)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_task, (i, img)): i
                       for i, img in enumerate(images, start=1)}
            for fut in as_completed(futures):
                i = futures[fut]
                try:
                    _, (data, raw) = fut.result()
                    n_tables = len(data.get("tables", []))
                    n_text   = len(data.get("text_blocks", []))
                    tqdm.write(f"  Page {i}: type={data.get('page_type','?')}  tables={n_tables}  text_blocks={n_text}")
                except Exception as exc:
                    tqdm.write(f"  Page {i}: ERROR: {exc}")
                    data = {"page_type": "text", "tables": [], "text_blocks": [f"[extraction failed: {exc}]"]}
                    raw  = str(exc)
                data_by_page[i] = data
                raw_by_page[i]  = raw
                pbar.update(1)
        pbar.close()

    # Reassemble in page order
    page_data_list  = [(i, data_by_page[i]) for i in range(1, n_pages + 1)]
    raw_extractions = [f"=== Page {i} ===\n{raw_by_page[i]}" for i in range(1, n_pages + 1)]

    # ── raw debug output (.txt) ───────────────────────────────────────────────
    raw_path = out_dir / f"{stem}_raw_ai_only.txt"
    raw_path.write_text("\n\n".join(raw_extractions), encoding="utf-8")
    print(f"\n  -> {raw_path.name}")

    # ── tables → Excel (.xlsx) ────────────────────────────────────────────────
    tables = tables_to_dfs(page_data_list)
    if tables:
        xlsx_path = out_dir / f"{stem}_tables_ai_only.xlsx"
        save_xlsx(tables, xlsx_path)
        print(f"  -> {xlsx_path.name}  ({len(tables)} table sheet(s))")
    else:
        print("  [i] No tables found — all content is text")

    # ── combined Word document (.docx) — text + tables in page order ─────────
    has_content = any(
        data.get("text_blocks") or data.get("tables")
        for _, data in page_data_list
    )
    if has_content:
        if HAS_DOCX:
            docx_path = out_dir / f"{stem}_combined_ai_only.docx"
            save_combined_docx(page_data_list, docx_path)
            print(f"  -> {docx_path.name}")
        else:
            print("  [skip] .docx — python-docx not installed")

    print(f"\n  Outputs in: {out_dir}/")


# =============================================================================
# CLI
# =============================================================================

def main():
    ap = argparse.ArgumentParser(
        description="GenAI PDF pipeline using Nebius AI vision models"
    )
    ap.add_argument(
        "pdfs", nargs="*", type=pathlib.Path,
        help="PDF file(s) to process  (default: all PDFs under source_data/)"
    )
    ap.add_argument(
        "--out-dir", type=pathlib.Path, default=None,
        help="Override output root — outputs go to <out-dir>/<stem>_ai_processed/  "
             "(default: output folder is created next to each source PDF)"
    )
    ap.add_argument(
        "--model", default=DEFAULT_MODEL,
        help=f"Nebius AI model ID  (default: {DEFAULT_MODEL})"
    )
    ap.add_argument(
        "--api-key",
        help="Nebius AI API key  (default: reads NEBIUS_API_KEY env var)"
    )
    ap.add_argument(
        "--base-url", default=NEBIUS_BASE_URL,
        help=f"API base URL  (default: {NEBIUS_BASE_URL})"
    )
    ap.add_argument(
        "--dpi", type=int, default=100,
        help="Page rendering DPI  (default: 150; use 300 for dense tables)"
    )
    ap.add_argument(
        "--workers", type=int, default=1,
        help="Concurrent API requests (default: 1 — sequential with header context; "
             "3-5 for speed at the cost of disabling per-page header context)"
    )
    ap.add_argument(
        "--timeout", type=float, default=2000.0,
        help="Per-request API timeout in seconds (default: 2000)"
    )
    args = ap.parse_args()

    # Auto-discover all PDFs under source_data/ if none specified
    if not args.pdfs:
        args.pdfs = sorted(
            p for p in _SOURCE_ROOT.rglob("*")
            if p.suffix.upper() == ".PDF" and p.is_file()
        )
        if args.pdfs:
            print(f"No PDFs specified — found {len(args.pdfs)} in {_SOURCE_ROOT}:")
            for p in args.pdfs:
                print(f"  {p.relative_to(_SOURCE_ROOT)}")
        else:
            print(f"No PDFs found under {_SOURCE_ROOT} — nothing to do.")
            sys.exit(0)

    # ── resolve API key ───────────────────────────────────────────────────────
    api_key = args.api_key or os.environ.get("NEBIUS_API_KEY")
    if not api_key:
        print("Error: Nebius AI API key not set.")
        print("  Option 1:  set NEBIUS_API_KEY=your_key  (env var)")
        print("  Option 2:  python genai_pipeline.py ... --api-key your_key")
        sys.exit(1)

    # ── PDF backend check ─────────────────────────────────────────────────────
    if not HAS_PYMUPDF and not HAS_PDF2IMAGE:
        print("Error: no PDF rendering backend installed.")
        print("  pip install pymupdf")
        sys.exit(1)

    # ── build client ──────────────────────────────────────────────────────────
    client = OpenAI(api_key=api_key, base_url=args.base_url, timeout=args.timeout)

    # ── process each PDF ──────────────────────────────────────────────────────
    for pdf in args.pdfs:
        if not pdf.exists():
            print(f"Warning: {pdf} not found — skipping")
            continue
        process_pdf(pdf, client, args.model, dpi=args.dpi, workers=args.workers, out_dir=args.out_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()
