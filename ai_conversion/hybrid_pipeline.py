#!/usr/bin/env python3
"""
hybrid_pipeline.py — Tesseract + GenAI hybrid PDF → structured data pipeline.

For each page this pipeline:
  1. Renders the page as an image (pymupdf)
  2. Runs Tesseract OCR to produce a raw text transcript
  3. Sends BOTH the image AND the Tesseract text to the Nebius vision LLM

The Tesseract text acts as a character-level anchor — the model is far less
likely to hallucinate or misread digits when it can cross-reference the raw OCR.
The model still relies on the image for table layout, column boundaries, and
multi-line cell detection.  Stamp/overlay noise that Tesseract picks up (e.g.
stray "/" or "IR" characters) is explicitly flagged so the model can ignore it.

Output per PDF (same structure as genai_pipeline.py):
  ai_outputs/<subdir>/<stem>_ai_processed/<stem>_tables.xlsx
  ai_outputs/<subdir>/<stem>_ai_processed/<stem>_combined.docx
  ai_outputs/<subdir>/<stem>_ai_processed/<stem>_raw.txt

Dependencies:
    pip install openai pymupdf Pillow pytesseract pandas openpyxl python-docx tqdm
    System: Tesseract OCR  (https://github.com/UB-Mannheim/tesseract/wiki)

Usage:
    export NEBIUS_API_KEY=your_key_here

    python hybrid_pipeline.py ../source_data/Tables/0001_Saro.PDF
    python hybrid_pipeline.py ../source_data/Tables/0002_Membership.PDF --dpi 300
    python hybrid_pipeline.py doc.pdf --model Qwen/Qwen2.5-VL-72B-Instruct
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

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import pandas as pd
from PIL import Image
from tqdm import tqdm

# ── Tesseract ─────────────────────────────────────────────────────────────────
try:
    import pytesseract
    HAS_TESSERACT = True
except ImportError:
    HAS_TESSERACT = False
    print("ERROR: pytesseract not installed.  Run: pip install pytesseract")
    print("       Also install Tesseract OCR: https://github.com/UB-Mannheim/tesseract/wiki")

# ── PDF rendering ─────────────────────────────────────────────────────────────
try:
    import fitz
    HAS_PYMUPDF = True
except ImportError:
    HAS_PYMUPDF = False

try:
    from pdf2image import convert_from_path
    HAS_PDF2IMAGE = True
except ImportError:
    HAS_PDF2IMAGE = False

# ── API client ────────────────────────────────────────────────────────────────
try:
    from openai import OpenAI
except ImportError:
    print("ERROR: openai package not installed.  Run: pip install openai")
    sys.exit(1)

# ── DOCX output ───────────────────────────────────────────────────────────────
try:
    from docx import Document
    from docx.shared import Pt
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False
    print("NOTE: python-docx not installed — .docx output disabled.")


# =============================================================================
# Configuration
# =============================================================================

NEBIUS_BASE_URL = "https://api.studio.nebius.ai/v1/"
DEFAULT_MODEL   = "Qwen/Qwen2.5-VL-72B-Instruct"

_SCRIPT_DIR      = pathlib.Path(__file__).parent.resolve()
_PROJECT_ROOT    = _SCRIPT_DIR.parent
_SOURCE_ROOT     = _PROJECT_ROOT / "source_data"
_HYBRID_OUT_ROOT = _PROJECT_ROOT / "hybrid_outputs"

# Main extraction prompt — includes the Tesseract text as a {ocr_text} placeholder.
HYBRID_PROMPT = """\
Analyse this scanned document page. You are given two inputs:
  1. The page image (for layout, column structure, and visual alignment)
  2. A raw Tesseract OCR transcript of the same page (for character-level accuracy)

Use the OCR transcript as a CHARACTER REFERENCE to avoid misreading digits or words, \
but use the IMAGE to determine table structure, column boundaries, and row groupings.

IMPORTANT — the OCR transcript may contain noise from rubber stamps or physical overlays \
printed on top of the document (e.g. stray "/" characters, backslashes, short codes like "IR", \
date stamps, or other marks that do not belong to the underlying printed content). \
IGNORE any such artefacts in the OCR text — extract only the genuine printed content.

Return ONLY valid JSON — no markdown code fences, no explanation, nothing outside the JSON object.

=== RAW TESSERACT OCR (reference only — may contain stamp noise) ===
{ocr_text}
=== END OCR ===

Required JSON structure:
{{
  "page_type": "table" | "text" | "mixed",
  "continued_from_previous_page": true | false,
  "tables": [
    {{
      "title": "Table title if visible above it, otherwise null",
      "headers": ["Column A", "Column B", "..."],
      "rows": [
        ["value1", "value2", "..."],
        "..."
      ]
    }}
  ],
  "text_blocks": [
    "First paragraph or heading",
    "Second paragraph",
    "..."
  ]
}}

Rules:
1. Copy all printed text and numbers EXACTLY as they appear — do not correct spelling. \
   REMOVE thousands-separator commas from numbers (write 1329.29 not 1,329.29).
2. Empty or unreadable cells → use "" (empty string).
3. If the page contains BOTH tables and narrative text, set page_type to "mixed" \
   and populate both arrays.
4. Column headers go in "headers" — the printed label row at the very top only. \
   Never treat a data row as a header.
5. COLUMN ALIGNMENT: every cell value must sit in the column it visually aligns with. \
   Pad missing positions with "" — do NOT shift values left to fill gaps.
6. text_blocks holds headings, paragraphs, footers, and labels NOT inside a table. \
   Never put table data rows into text_blocks.
7. If the page is blank or contains only a page number, return \
   {{"page_type":"text","continued_from_previous_page":false,"tables":[],"text_blocks":[]}}.
8. STAMPS & OVERLAYS: ignore rubber stamps, handwritten marks, or physical overlays entirely. \
   A stamp must NEVER shift column alignment, merge columns, or cause rows to be omitted. \
   Keep all other cells in their correct column positions; use "" for cells the stamp covers.
9. CONTINUATION: set "continued_from_previous_page" to true if the page begins directly \
   with data rows (no column header row visible at the top).
10. Total/summary lines at the bottom of a table (e.g. DEDUCTION TOTAL, COMPANY TOTALS — \
    usually bold) should be included as the last data row(s).
11. MULTI-LINE CELLS: some cells visually span multiple printed lines within the same row — \
    for example a "Male" or "Female" column cell containing a total number followed by \
    "Age groups" and percentage breakdowns on subsequent lines. \
    Combine ALL lines belonging to the same cell into a SINGLE string value using "\\n" \
    as separator. Do NOT create a new table row for each printed sub-line. \
    The row boundary is defined by the leftmost column (e.g. company name) changing to \
    a new entry, not by a new printed line appearing.
"""

STAMP_RETRY_PROMPT = """\
The previous extraction attempt returned invalid JSON. Try again on this page.

IMPORTANT: ignore any rubber stamp, handwritten annotation, or physical mark on the page. \
Extract only the underlying printed/typed content.

Return ONLY valid JSON using this structure:
{{
  "page_type": "table" | "text" | "mixed",
  "continued_from_previous_page": true | false,
  "tables": [{{"title": null, "headers": [...], "rows": [[...]]}}],
  "text_blocks": [...]
}}

If you genuinely cannot read the page, return exactly:
{{"page_type":"text","continued_from_previous_page":false,"tables":[],"text_blocks":["[page unreadable due to overlay]"]}}
"""

CONTINUATION_HINT = """\
CONTEXT FROM PREVIOUS PAGE: the previous page contained a table with these columns:
  {headers}
If this page continues that table (no column header row visible — page begins with data rows), \
use those column names and set "continued_from_previous_page": true. Every data row belongs \
in rows[] using that column order — do NOT put data rows into text_blocks.
If this page starts a fresh table with its own visible header row, ignore the above \
and set "continued_from_previous_page": false.

"""


# =============================================================================
# Step 1 — PDF → images
# =============================================================================

def pdf_to_images(pdf_path, dpi=300):
    if HAS_PYMUPDF:
        doc  = fitz.open(str(pdf_path))
        zoom = dpi / 72
        mat  = fitz.Matrix(zoom, zoom)
        imgs = []
        for page in doc:
            pix = page.get_pixmap(matrix=mat, alpha=False)
            imgs.append(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))
        return imgs
    if HAS_PDF2IMAGE:
        return convert_from_path(str(pdf_path), dpi=dpi)
    raise RuntimeError(
        "No PDF rendering backend.\n"
        "  pip install pymupdf"
    )


# =============================================================================
# Step 2 — Image → Tesseract text
# =============================================================================

def tesseract_ocr(img):
    """Run Tesseract on a PIL image and return the raw text string."""
    if not HAS_TESSERACT:
        return "[Tesseract not available]"
    return pytesseract.image_to_string(img, lang="eng")


# =============================================================================
# Step 3 — Image → base64 JPEG
# =============================================================================

def image_to_b64(img, quality=95, max_side=2000):
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        img   = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# =============================================================================
# Step 4 — LLM call + JSON parsing
# =============================================================================

def _try_parse_json(raw):
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    cleaned = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.MULTILINE)
    cleaned = re.sub(r"\s*```$",          "", cleaned, flags=re.MULTILINE).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    return None


def _call_llm(client, model, b64, prompt, page_label="page", max_retries=6):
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
                {"type": "text",      "text": prompt},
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
                wait = 15 * (2 ** attempt)
                tqdm.write(f"  {page_label}: 529 overload — waiting {wait}s (retry {attempt+1}/{max_retries}) ...")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError(f"Nebius returned 529 on all {max_retries} attempts")


def extract_page(client, model, img, ocr_text, page_num, prev_headers=None):
    """Send image + Tesseract text to the vision LLM; return (parsed_dict, raw_str)."""
    b64 = image_to_b64(img)

    prompt = HYBRID_PROMPT.format(ocr_text=ocr_text)
    if prev_headers:
        hint   = CONTINUATION_HINT.format(headers=", ".join(f'"{h}"' for h in prev_headers))
        prompt = hint + prompt

    label = f"Page {page_num}"

    raw  = _call_llm(client, model, b64, prompt, page_label=label)
    data = _try_parse_json(raw)
    if data is not None:
        return data, raw

    tqdm.write(f"  {label}: JSON parse failed — retrying with stamp-aware prompt")
    raw2  = _call_llm(client, model, b64, STAMP_RETRY_PROMPT, page_label=f"{label} retry")
    data2 = _try_parse_json(raw2)
    if data2 is not None:
        tqdm.write(f"  Page {page_num}: retry succeeded")
        return data2, raw + "\n\n--- RETRY ---\n\n" + raw2

    tqdm.write(f"  Page {page_num}: could not parse JSON after retry — saving raw text")
    return (
        {"page_type": "text", "continued_from_previous_page": False,
         "tables": [], "text_blocks": [raw]},
        raw + "\n\n--- RETRY ---\n\n" + raw2,
    )


# =============================================================================
# Step 5 — DataFrames + output files  (shared helpers from genai_pipeline)
# =============================================================================

_THOUSANDS_COMMA = re.compile(r'(?<=\d),(?=\d{3}(?:[.,]|$))')

def _clean_cell(v):
    if isinstance(v, str):
        return _THOUSANDS_COMMA.sub("", v)
    return v

def _make_df(tbl, page_num, t_idx):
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
    flat = []
    for page_num, data in page_data_list:
        page_is_continuation = data.get("continued_from_previous_page", False)
        for t_idx, tbl in enumerate(data.get("tables", []), start=1):
            df, title = _make_df(tbl, page_num, t_idx)
            if df is None:
                continue
            flat.append((page_num, page_is_continuation and t_idx == 1, title, df))

    if not flat:
        return []

    merged = []
    for page_num, is_cont, title, df in flat:
        if is_cont and merged:
            prev_page, prev_title, prev_df = merged[-1]
            if len(df.columns) == len(prev_df.columns):
                if list(df.columns) and list(df.iloc[0]) == list(prev_df.columns):
                    df = df.iloc[1:].reset_index(drop=True)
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
    with pd.ExcelWriter(str(out_path), engine="openpyxl") as writer:
        for page_num, t_idx, title, df in tables:
            raw_name   = f"P{page_num}_T{t_idx}_{title}"
            sheet_name = re.sub(r"[\\/*?:\[\]]", "", raw_name)[:31]
            df.to_excel(writer, sheet_name=sheet_name, index=False)

def _merge_table_dicts(page_data_list):
    flat = []
    for page_num, data in page_data_list:
        page_is_continuation = data.get("continued_from_previous_page", False)
        for t_idx, tbl in enumerate(data.get("tables", []), start=1):
            if not tbl.get("rows") and not tbl.get("headers"):
                continue
            flat.append((page_num, page_is_continuation and t_idx == 1, tbl))

    if not flat:
        return {}

    merged = []
    for page_num, is_cont, tbl in flat:
        if is_cont and merged:
            prev_page, prev_tbl = merged[-1]
            prev_n = max(len(prev_tbl.get("headers") or []),
                         max((len(r) for r in prev_tbl.get("rows") or []), default=0))
            curr_n = max(len(tbl.get("headers") or []),
                         max((len(r) for r in tbl.get("rows") or []), default=0))
            if prev_n == curr_n or prev_n == 0 or curr_n == 0:
                new_rows = list(tbl.get("rows") or [])
                prev_headers = prev_tbl.get("headers") or []
                if new_rows and prev_headers and list(new_rows[0]) == list(prev_headers):
                    new_rows = new_rows[1:]
                prev_tbl["rows"] = (prev_tbl.get("rows") or []) + new_rows
                continue
        merged.append((page_num, tbl))

    result = {}
    for start_page, tbl in merged:
        result.setdefault(start_page, []).append(tbl)
    return result

def save_combined_docx(page_data_list, out_path):
    if not HAS_DOCX:
        return
    doc = Document()
    merged_tables_by_page = _merge_table_dicts(page_data_list)

    for page_num, data in page_data_list:
        text_blocks = data.get("text_blocks", [])
        page_tables = merged_tables_by_page.get(page_num, [])
        if not text_blocks and not page_tables:
            continue

        doc.add_heading(f"Page {page_num}", level=1)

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

        for tbl in page_tables:
            title   = tbl.get("title")
            headers = tbl.get("headers") or []
            rows    = tbl.get("rows")    or []
            if not headers and not rows:
                continue
            if title:
                doc.add_heading(title, level=2)
            n_cols = max(len(headers), max((len(r) for r in rows), default=0))
            if n_cols == 0:
                continue
            word_tbl = doc.add_table(rows=1 + len(rows), cols=n_cols)
            word_tbl.style = "Table Grid"
            for col_i, h in enumerate(headers[:n_cols]):
                cell = word_tbl.rows[0].cells[col_i]
                cell.text = str(h)
                for run in cell.paragraphs[0].runs:
                    run.bold = True
            for row_i, row in enumerate(rows, start=1):
                for col_i, val in enumerate(row[:n_cols]):
                    word_tbl.rows[row_i].cells[col_i].text = str(val) if val is not None else ""
            doc.add_paragraph()

    doc.save(str(out_path))


# =============================================================================
# Main per-PDF processing
# =============================================================================

def process_pdf(pdf_path, client, model, dpi=300, workers=1, out_dir=None):
    pdf_path = pathlib.Path(pdf_path).resolve()
    stem     = pdf_path.stem

    if out_dir is not None:
        out_dir = pathlib.Path(out_dir) / f"{stem}_ai_processed"
    else:
        try:
            rel     = pdf_path.relative_to(_SOURCE_ROOT)
            out_dir = _HYBRID_OUT_ROOT / rel.parent / f"{stem}_ai_processed"
        except ValueError:
            out_dir = pdf_path.parent / f"{stem}_ai_processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  {pdf_path.name}  [model: {model}]  [hybrid: Tesseract + AI]")
    print(f"{'='*60}")

    print(f"  Rendering at {dpi} DPI ...")
    images  = pdf_to_images(pdf_path, dpi=dpi)
    n_pages = len(images)
    print(f"  {n_pages} page(s) — running Tesseract on all pages ...")

    ocr_texts = []
    for i, img in enumerate(tqdm(images, desc="  Tesseract", unit="pg"), start=1):
        txt = tesseract_ocr(img)
        ocr_texts.append(txt)

    raw_by_page  = {}
    data_by_page = {}

    # Sequential only — header context flows page-to-page
    last_headers = None
    for i, (img, ocr_text) in enumerate(
        tqdm(list(zip(images, ocr_texts)), desc="  LLM pages", unit="pg"), start=1
    ):
        try:
            data, raw = extract_page(client, model, img, ocr_text, i,
                                     prev_headers=last_headers)
            n_tables = len(data.get("tables", []))
            n_text   = len(data.get("text_blocks", []))
            tqdm.write(f"  Page {i}: type={data.get('page_type','?')}  "
                       f"tables={n_tables}  text_blocks={n_text}")
            for tbl in reversed(data.get("tables", [])):
                if tbl.get("headers"):
                    last_headers = tbl["headers"]
                    break
        except Exception as exc:
            tqdm.write(f"  Page {i}: ERROR: {exc}")
            data = {"page_type": "text", "tables": [],
                    "text_blocks": [f"[extraction failed: {exc}]"]}
            raw  = str(exc)
        data_by_page[i] = data
        raw_by_page[i]  = raw

    page_data_list  = [(i, data_by_page[i]) for i in range(1, n_pages + 1)]
    raw_extractions = [f"=== Page {i} ===\n{raw_by_page[i]}" for i in range(1, n_pages + 1)]

    raw_path = out_dir / f"{stem}_raw.txt"
    raw_path.write_text("\n\n".join(raw_extractions), encoding="utf-8")
    print(f"\n  -> {raw_path.name}")

    tables = tables_to_dfs(page_data_list)
    if tables:
        xlsx_path = out_dir / f"{stem}_tables.xlsx"
        save_xlsx(tables, xlsx_path)
        print(f"  -> {xlsx_path.name}  ({len(tables)} table sheet(s))")
    else:
        print("  [i] No tables found")

    has_content = any(
        data.get("text_blocks") or data.get("tables")
        for _, data in page_data_list
    )
    if has_content:
        if HAS_DOCX:
            docx_path = out_dir / f"{stem}_combined.docx"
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
        description="Hybrid Tesseract + GenAI PDF pipeline (Nebius AI)"
    )
    ap.add_argument(
        "pdfs", nargs="*", type=pathlib.Path,
        help="PDF file(s) to process  (default: all PDFs under source_data/)"
    )
    ap.add_argument(
        "--out-dir", type=pathlib.Path, default=None,
        help="Override output root — outputs go to <out-dir>/<stem>_ai_processed/"
    )
    ap.add_argument(
        "--model", default=DEFAULT_MODEL,
        help=f"Nebius AI model ID  (default: {DEFAULT_MODEL})"
    )
    ap.add_argument("--api-key", help="Nebius AI API key (default: NEBIUS_API_KEY env var)")
    ap.add_argument("--base-url", default=NEBIUS_BASE_URL)
    ap.add_argument(
        "--dpi", type=int, default=300,
        help="Page rendering DPI  (default: 300 — higher than genai_pipeline as Tesseract "
             "also benefits from denser images)"
    )
    ap.add_argument(
        "--timeout", type=float, default=2000.0,
        help="Per-request API timeout in seconds (default: 2000)"
    )
    args = ap.parse_args()

    if not HAS_TESSERACT:
        print("Error: pytesseract is required for the hybrid pipeline.")
        print("  pip install pytesseract")
        print("  Plus install Tesseract OCR: https://github.com/UB-Mannheim/tesseract/wiki")
        sys.exit(1)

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

    api_key = args.api_key or os.environ.get("NEBIUS_API_KEY")
    if not api_key:
        print("Error: Nebius AI API key not set.")
        print("  export NEBIUS_API_KEY=your_key  or  --api-key your_key")
        sys.exit(1)

    if not HAS_PYMUPDF and not HAS_PDF2IMAGE:
        print("Error: no PDF rendering backend.\n  pip install pymupdf")
        sys.exit(1)

    client = OpenAI(api_key=api_key, base_url=args.base_url, timeout=args.timeout)

    for pdf in args.pdfs:
        if not pdf.exists():
            print(f"Warning: {pdf} not found — skipping")
            continue
        process_pdf(pdf, client, args.model, dpi=args.dpi, out_dir=args.out_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()
