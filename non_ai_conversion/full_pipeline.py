#!/usr/bin/env python3
"""
full_pipeline.py — End-to-end PDF → structured output pipeline.

For each PDF page:
  • Tesseract OCR extracts all text     →  <stem>_ocr.txt  +  <stem>_text.docx
  • img2table detects/extracts tables   →  <stem>_tables.xlsx  (one sheet per table)

All outputs land in:  outputs/<PDF stem>/

Dependencies (install all at once):
    pip install pymupdf pytesseract Pillow pandas openpyxl python-docx img2table

System requirements:
  Tesseract OCR must be installed — https://github.com/UB-Mannheim/tesseract/wiki
  (pymupdf handles PDF rendering without needing poppler)

Usage:
    python full_pipeline.py SCAN0000.PDF
    python full_pipeline.py SCAN0000.PDF SCAN0001.PDF --out-dir outputs/
    python full_pipeline.py *.PDF --dpi 300
"""

import sys
import os
import re
import argparse
import pathlib
import tempfile

import pandas as pd
from PIL import Image
import pytesseract

# On Windows, uncomment and set this if Tesseract is not on PATH:
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ── optional backends ─────────────────────────────────────────────────────────

try:
    import fitz  # pymupdf — renders PDFs without needing poppler
    HAS_PYMUPDF = True
except ImportError:
    HAS_PYMUPDF = False

try:
    from pdf2image import convert_from_path
    HAS_PDF2IMAGE = True
except ImportError:
    HAS_PDF2IMAGE = False

try:
    from img2table.document import Image as I2TImage
    from img2table.ocr import TesseractOCR as I2TOCR
    HAS_IMG2TABLE = True
except ImportError:
    HAS_IMG2TABLE = False
    print("NOTE: img2table not installed — table extraction disabled.  Run: pip install img2table")

try:
    from docx import Document
    from docx.shared import Pt
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False
    print("NOTE: python-docx not installed — .docx output disabled.  Run: pip install python-docx")


# =============================================================================
# Step 1 — PDF → list of PIL Images
# =============================================================================

def pdf_to_images(pdf_path, dpi=300):
    """
    Render every page of pdf_path as a PIL Image at the given DPI.
    Tries pymupdf first (no poppler needed on Windows), falls back to pdf2image.
    """
    if HAS_PYMUPDF:
        doc  = fitz.open(str(pdf_path))
        zoom = dpi / 72  # PDFs are 72 pt/inch internally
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
        "No PDF-to-image backend found.\n"
        "Install one of:\n"
        "  pip install pymupdf        (recommended — no extra system deps)\n"
        "  pip install pdf2image      (also requires poppler on PATH)"
    )


# =============================================================================
# Step 2 — PIL Image → OCR text
# =============================================================================

def ocr_image(img):
    """
    Run Tesseract on a PIL Image and return the raw text string.
    psm 3  = fully automatic page segmentation (best for mixed pages)
    oem 3  = LSTM neural network engine
    """
    return pytesseract.image_to_string(img, config="--oem 3 --psm 3")


# =============================================================================
# Step 3 — PIL Image → list of DataFrames  (table extraction)
# =============================================================================

def extract_tables(img):
    """
    Detect and extract tables from a PIL Image using img2table + Tesseract.
    Returns a (possibly empty) list of pandas DataFrames, one per table found.
    """
    if not HAS_IMG2TABLE:
        return []

    ocr = I2TOCR(n_threads=1, lang="eng")

    # img2table needs a file path — write the image to a temporary PNG
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        img.save(tmp_path, format="PNG")
        doc    = I2TImage(src=tmp_path)
        result = doc.extract_tables(
            ocr=ocr,
            implicit_rows=True,      # infer row boundaries even without lines
            borderless_tables=True,  # detect tables that have no visible grid
            min_confidence=50,
        )
        dfs = [t.df for t in (result or []) if t.df is not None and not t.df.empty]
    finally:
        os.unlink(tmp_path)

    return dfs


# =============================================================================
# Step 4 — helpers for saving outputs
# =============================================================================

def _clean_df_header(df):
    """
    If the first row of a DataFrame looks like a header (mostly upper-case),
    promote it to column names.
    """
    if df.empty:
        return df
    first_row = df.iloc[0].astype(str)
    if first_row.str.isupper().mean() > 0.5:
        df.columns = first_row.tolist()
        df = df.iloc[1:].reset_index(drop=True)
    return df


def _text_to_docx(pages_text, out_path):
    """Write a list of page-text strings to a Word document."""
    doc = Document()
    for page_text in pages_text:
        paras = [p.strip() for p in re.split(r"\n{2,}", page_text) if p.strip()]
        for para in paras:
            lines = para.splitlines()
            # Short single line, no terminal punctuation → treat as heading
            if len(lines) == 1 and len(para) < 80 and para[-1:] not in ".,:;":
                doc.add_heading(para, level=2)
            else:
                p = doc.add_paragraph(para)
                for run in p.runs:
                    run.font.size = Pt(11)
        doc.add_page_break()
    doc.save(str(out_path))


# =============================================================================
# Main per-PDF processing
# =============================================================================

def process_pdf(pdf_path, out_dir, dpi=300):
    pdf_path = pathlib.Path(pdf_path).resolve()
    stem     = pdf_path.stem
    out_dir  = pathlib.Path(out_dir) / stem
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  {pdf_path.name}")
    print(f"{'='*60}")

    # ── render pages ─────────────────────────────────────────────────────────
    print(f"  Rendering pages at {dpi} DPI ...")
    images = pdf_to_images(pdf_path, dpi=dpi)
    print(f"  {len(images)} page(s)")

    pages_text = []
    all_tables = []   # list of (page_num, table_idx, DataFrame)

    for i, img in enumerate(images, start=1):
        print(f"  Page {i}/{len(images)}:", end="  ")

        # OCR
        text = ocr_image(img)
        pages_text.append(text.strip())
        print("OCR done", end="")

        # Table extraction
        if HAS_IMG2TABLE:
            tables = extract_tables(img)
            for j, df in enumerate(tables, start=1):
                all_tables.append((i, j, df))
            if tables:
                print(f"  |  {len(tables)} table(s) found", end="")

        print()

    # ── save raw OCR text (.txt) ──────────────────────────────────────────────
    combined_text = "\n\n".join(
        f"===== Page {i} =====\n{t}" for i, t in enumerate(pages_text, 1)
    )
    txt_path = out_dir / f"{stem}_ocr.txt"
    txt_path.write_text(combined_text, encoding="utf-8")
    print(f"\n  -> {txt_path.name}  ({len(pages_text)} pages)")

    # ── save text as Word document (.docx) ────────────────────────────────────
    if HAS_DOCX:
        docx_path = out_dir / f"{stem}_text.docx"
        _text_to_docx(pages_text, docx_path)
        print(f"  -> {docx_path.name}")
    else:
        print("  [skip] .docx — python-docx not installed")

    # ── save tables as Excel (.xlsx) ──────────────────────────────────────────
    if all_tables:
        xlsx_path = out_dir / f"{stem}_tables.xlsx"
        with pd.ExcelWriter(str(xlsx_path), engine="openpyxl") as writer:
            for page_num, tbl_idx, df in all_tables:
                df         = _clean_df_header(df)
                sheet_name = f"P{page_num}_T{tbl_idx}"  # e.g. "P2_T1"
                df.to_excel(writer, sheet_name=sheet_name, index=False)
        print(f"  -> {xlsx_path.name}  ({len(all_tables)} table sheet(s))")
    else:
        if HAS_IMG2TABLE:
            print("  [i] No tables detected — content saved as text only")
        else:
            print("  [skip] Table extraction — img2table not installed")

    print(f"\n  All outputs in: {out_dir}/")
    return out_dir


# =============================================================================
# CLI
# =============================================================================

def main():
    ap = argparse.ArgumentParser(
        description="Full PDF → OCR → tables (XLSX) + text (DOCX) pipeline"
    )
    ap.add_argument(
        "pdfs", nargs="+", type=pathlib.Path,
        help="One or more PDF files to process"
    )
    ap.add_argument(
        "--out-dir", type=pathlib.Path, default=pathlib.Path("outputs"),
        help="Root output directory  (default: outputs/)"
    )
    ap.add_argument(
        "--dpi", type=int, default=300,
        help="Page rendering resolution in DPI  (default: 300; use 150 for speed)"
    )
    args = ap.parse_args()

    if not HAS_PYMUPDF and not HAS_PDF2IMAGE:
        print("Error: no PDF rendering backend available.")
        print("  pip install pymupdf        (recommended for Windows)")
        print("  pip install pdf2image      (also needs poppler)")
        sys.exit(1)

    missing = [p for p in args.pdfs if not p.exists()]
    if missing:
        for p in missing:
            print(f"Warning: {p} not found — skipping")

    for pdf in args.pdfs:
        if pdf.exists():
            process_pdf(pdf, args.out_dir, dpi=args.dpi)

    print("\nDone.")


if __name__ == "__main__":
    main()
