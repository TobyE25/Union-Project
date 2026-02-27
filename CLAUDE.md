# Union Document OCR Pipeline

## Project Overview

Converts scanned union PDFs into structured data (CSV, XLSX, DOCX). Two parallel approaches exist:

1. **Non-AI pipeline** (working) — Tesseract OCR + regex parsing
2. **GenAI pipeline** (written, not yet tested) — Nebius AI vision LLM

## Source Documents

| File | Contents |
|------|----------|
| `source_data/SCAN0000.PDF` | Saro Agro Industrial payroll deductions table |
| `source_data/SCAN0001.PDF` | Union membership statistics by company, year, demographics |

## Directory Structure

```
source_data/          # Input PDFs
non_ai_conversion/    # Traditional Tesseract-based scripts
  full_pipeline.py    # PDF → OCR → DOCX + XLSX (end-to-end, takes raw PDFs)
  pipeline.py         # Parses pre-combined OCR .txt files → CSV + XLSX
ai_conversion/
  genai_pipeline.py   # PDF → Nebius vision LLM → JSON → XLSX + DOCX (NOT YET TESTED)
ocr_output/           # Pre-combined OCR text files (input for pipeline.py)
outputs/              # Final structured output files
venv/                 # Python virtual environment (do not commit)
```

## Setup

```bash
python -m venv venv
source venv/bin/activate   # Linux/Mac
# venv\Scripts\activate    # Windows
pip install -r requirements.txt
```

**System dependency** (non-AI pipeline only): [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki)

## Running the Pipelines

### Non-AI: Full end-to-end (PDF → OCR → XLSX + DOCX)
```bash
cd non_ai_conversion
python full_pipeline.py ../source_data/SCAN0000.PDF ../source_data/SCAN0001.PDF
# Outputs go to outputs/<stem>/
```

### Non-AI: Parse pre-existing OCR text files
```bash
cd non_ai_conversion
python pipeline.py --ocr-dir ../ocr_output --out-dir ../outputs
# Or single file: python pipeline.py --file ../ocr_output/SCAN0001_combined.txt
```

### GenAI pipeline (Nebius AI — not yet tested)
```bash
# API key must be set (reads from .env or environment)
export NEBIUS_API_KEY=your_key_here

cd ai_conversion
python genai_pipeline.py ../source_data/SCAN0000.PDF
python genai_pipeline.py ../source_data/SCAN0000.PDF --dpi 300   # denser tables
python genai_pipeline.py ../source_data/SCAN0001.PDF --model Qwen/Qwen2.5-VL-72B-Instruct
```

## GenAI Configuration

- **API**: Nebius AI at `https://api.studio.nebius.ai/v1/` (OpenAI-compatible)
- **Default model**: `Qwen/Qwen2.5-VL-72B-Instruct`
- **Cheaper alternatives**: `google/gemma-3-27b-it`, `nvidia/Nemotron-Nano-V2-12b`
- **API key**: stored in `.env` as `NEBIUS_API_KEY` — **never commit this file**

## Output Files

| Script | Outputs |
|--------|---------|
| `full_pipeline.py` | `outputs/<stem>/<stem>_ocr.txt`, `_text.docx`, `_tables.xlsx` |
| `pipeline.py` | `outputs/payroll_deductions.csv/.xlsx`, `outputs/membership_data.csv/.xlsx` |
| `genai_pipeline.py` | `outputs/<stem>/<stem>_tables.xlsx`, `_text.docx`, `_raw.txt` |

## Key Implementation Notes

- `full_pipeline.py` uses **pymupdf** for PDF rendering (no poppler needed); falls back to pdf2image
- `genai_pipeline.py` renders pages at **150 DPI** by default (balance of quality vs API token cost); use 300 DPI for dense tables
- `pipeline.py` uses hardcoded regex patterns tuned to the specific OCR noise in these two documents
- The GenAI pipeline returns JSON from the vision LLM; has fallback parsing for malformed responses (strips markdown fences, regex-extracts outermost `{}`)

## Security Note

`.env` contains the Nebius API key and must remain in `.gitignore`. Never commit API keys.
