#!/usr/bin/env python3
"""
genai_pipeline.py — GenAI-powered PDF → structured data pipeline via Nebius AI.

Sends each PDF page as an image to a vision LLM which simultaneously:
  • performs OCR
  • understands table structure
  • returns clean structured JSON

Output per PDF:
  outputs/<stem>/<stem>_tables.xlsx   — all extracted tables (one sheet per table)
  outputs/<stem>/<stem>_text.docx     — narrative / free text
  outputs/<stem>/<stem>_raw.txt       — raw LLM extractions (useful for debugging)

Dependencies:
    pip install openai pymupdf Pillow pandas openpyxl python-docx

No Tesseract required.

Usage:
    # Set your Nebius AI key first (get it from studio.nebius.ai):
    set NEBIUS_API_KEY=your_key_here          (Windows)
    export NEBIUS_API_KEY=your_key_here       (Linux/Mac)

    python genai_pipeline.py SCAN0000.PDF
    python genai_pipeline.py SCAN0000.PDF SCAN0001.PDF
    python genai_pipeline.py SCAN0001.PDF --dpi 150 --out-dir outputs/genai/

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

import pandas as pd
from PIL import Image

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

# Best vision model on Nebius AI for document understanding.
# Alternatives (also vision-capable, cheaper but less accurate):
#   "google/gemma-3-27b-it"         ($0.10/1M in)
#   "nvidia/Nemotron-Nano-V2-12b"   ($0.07/1M in)
DEFAULT_MODEL = "Qwen/Qwen2.5-VL-72B-Instruct"

# Prompt sent with every page image.
# Instructs the model to return structured JSON only.
EXTRACT_PROMPT = """\
Analyse this scanned document page. Extract ALL content and return ONLY valid JSON — \
no markdown code fences, no explanation, nothing outside the JSON object.

Required structure:
{
  "page_type": "table" | "text" | "mixed",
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
1. Copy all text and numbers EXACTLY as printed — do not correct spelling or reformat numbers.
2. Empty or unreadable cells → use "" (empty string).
3. If the page contains BOTH tables and narrative text, set page_type to "mixed" and populate both arrays.
4. Each visually separate table must be its own entry in the tables array.
5. Put column headers in "headers"; data rows in "rows".
6. text_blocks should hold any heading, paragraph, footer, or label that is NOT inside a table.
7. If the page is blank or only contains a page number, return {"page_type":"text","tables":[],"text_blocks":[]}.
"""


# =============================================================================
# Step 1 — PDF → list of PIL Images
# =============================================================================

def pdf_to_images(pdf_path, dpi=150):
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

def image_to_b64(img, quality=85, max_side=2000):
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

def extract_page(client, model, img, page_num):
    """
    Send a page image to the Nebius AI vision model and return a parsed dict:
      {
        "page_type": "table" | "text" | "mixed",
        "tables":     [ {"title": ..., "headers": [...], "rows": [[...], ...]} ],
        "text_blocks": [ "...", ... ]
      }
    """
    b64 = image_to_b64(img)

    response = client.chat.completions.create(
        model=model,
        messages=[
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
                        "text": EXTRACT_PROMPT,
                    },
                ],
            },
        ],
        max_tokens=8192,
        temperature=0.0,   # deterministic — we want consistent structured output
    )

    raw = response.choices[0].message.content.strip()

    # ── parse JSON ────────────────────────────────────────────────────────────
    # Try direct parse first
    try:
        return json.loads(raw), raw

    except json.JSONDecodeError:
        pass

    # Strip markdown fences the model may have added (```json ... ```)
    cleaned = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.MULTILINE)
    cleaned = re.sub(r"\s*```$",          "", cleaned, flags=re.MULTILINE).strip()
    try:
        return json.loads(cleaned), raw

    except json.JSONDecodeError:
        pass

    # Last resort — find the outermost {...} block
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            return json.loads(m.group()), raw
        except json.JSONDecodeError:
            pass

    # Give up — return raw text so nothing is lost
    print(f"    [!] Page {page_num}: could not parse JSON — saving raw text")
    return {"page_type": "text", "tables": [], "text_blocks": [raw]}, raw


# =============================================================================
# Step 4 — Convert extracted data to DataFrames and save outputs
# =============================================================================

def tables_to_dfs(page_data_list):
    """
    Collect all tables from all pages.
    Returns list of (page_num, table_idx, DataFrame).
    """
    result = []
    for page_num, data in page_data_list:
        for t_idx, tbl in enumerate(data.get("tables", []), start=1):
            headers = tbl.get("headers") or []
            rows    = tbl.get("rows")    or []
            if not rows:
                continue
            # Normalise row lengths to match header count
            n_cols = max(len(headers), max((len(r) for r in rows), default=0))
            headers = headers + [""] * (n_cols - len(headers))
            rows    = [list(r) + [""] * (n_cols - len(r)) for r in rows]
            df = pd.DataFrame(rows, columns=headers if headers else None)
            # Attach the table title as metadata (shown in Excel sheet name / first row)
            title = tbl.get("title") or f"P{page_num}_T{t_idx}"
            result.append((page_num, t_idx, title, df))
    return result


def save_xlsx(tables, out_path):
    """Write all tables to an Excel workbook, one sheet per table."""
    with pd.ExcelWriter(str(out_path), engine="openpyxl") as writer:
        for page_num, t_idx, title, df in tables:
            # Sheet names max 31 chars, no special chars
            raw_name   = f"P{page_num}_T{t_idx}_{title}"
            sheet_name = re.sub(r"[\\/*?:\[\]]", "", raw_name)[:31]
            df.to_excel(writer, sheet_name=sheet_name, index=False)


def save_docx(page_data_list, out_path):
    """Write all text_blocks from all pages to a Word document."""
    if not HAS_DOCX:
        return
    doc = Document()
    for page_num, data in page_data_list:
        blocks = data.get("text_blocks", [])
        if not blocks:
            continue
        doc.add_heading(f"Page {page_num}", level=1)
        for block in blocks:
            text = block.strip()
            if not text:
                continue
            # Short lines without terminal punctuation → sub-heading
            if len(text) < 80 and text[-1:] not in ".,:;":
                doc.add_heading(text, level=2)
            else:
                p = doc.add_paragraph(text)
                for run in p.runs:
                    run.font.size = Pt(11)
    doc.save(str(out_path))


# =============================================================================
# Main per-PDF processing
# =============================================================================

def process_pdf(pdf_path, out_dir, client, model, dpi=150):
    pdf_path = pathlib.Path(pdf_path).resolve()
    stem     = pdf_path.stem
    out_dir  = pathlib.Path(out_dir) / stem
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  {pdf_path.name}  [model: {model}]")
    print(f"{'='*60}")

    # Render pages
    print(f"  Rendering at {dpi} DPI ...")
    images = pdf_to_images(pdf_path, dpi=dpi)
    print(f"  {len(images)} page(s)")

    page_data_list = []   # list of (page_num, parsed_dict)
    raw_extractions = []  # raw LLM responses for debugging

    for i, img in enumerate(images, start=1):
        print(f"  Page {i}/{len(images)} → calling {model} ...", end="  ", flush=True)
        try:
            data, raw = extract_page(client, model, img, i)
            n_tables = len(data.get("tables", []))
            n_text   = len(data.get("text_blocks", []))
            print(f"type={data.get('page_type','?')}  tables={n_tables}  text_blocks={n_text}")
        except Exception as exc:
            print(f"ERROR: {exc}")
            data = {"page_type": "text", "tables": [], "text_blocks": [f"[extraction failed: {exc}]"]}
            raw  = str(exc)

        page_data_list.append((i, data))
        raw_extractions.append(f"=== Page {i} ===\n{raw}")

    # ── raw debug output (.txt) ───────────────────────────────────────────────
    raw_path = out_dir / f"{stem}_raw.txt"
    raw_path.write_text("\n\n".join(raw_extractions), encoding="utf-8")
    print(f"\n  -> {raw_path.name}")

    # ── tables → Excel (.xlsx) ────────────────────────────────────────────────
    tables = tables_to_dfs(page_data_list)
    if tables:
        xlsx_path = out_dir / f"{stem}_tables.xlsx"
        save_xlsx(tables, xlsx_path)
        print(f"  -> {xlsx_path.name}  ({len(tables)} table sheet(s))")
    else:
        print("  [i] No tables found — all content is text")

    # ── text → Word document (.docx) ─────────────────────────────────────────
    has_text = any(data.get("text_blocks") for _, data in page_data_list)
    if has_text:
        if HAS_DOCX:
            docx_path = out_dir / f"{stem}_text.docx"
            save_docx(page_data_list, docx_path)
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
        "pdfs", nargs="+", type=pathlib.Path,
        help="PDF file(s) to process"
    )
    ap.add_argument(
        "--out-dir", type=pathlib.Path, default=pathlib.Path("outputs"),
        help="Root output directory  (default: outputs/)"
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
        "--dpi", type=int, default=150,
        help="Page rendering DPI  (default: 150; use 300 for dense tables)"
    )
    args = ap.parse_args()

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
    client = OpenAI(api_key=api_key, base_url=args.base_url)

    # ── process each PDF ──────────────────────────────────────────────────────
    for pdf in args.pdfs:
        if not pdf.exists():
            print(f"Warning: {pdf} not found — skipping")
            continue
        process_pdf(pdf, args.out_dir, client, args.model, dpi=args.dpi)

    print("\nDone.")


if __name__ == "__main__":
    main()
