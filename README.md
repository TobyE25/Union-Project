# Project Context: Union Document OCR Pipeline (GenAI Pipeline)

## What this project does

Converts scanned union PDFs into clean structured data (Excel spreadsheets and Word documents). The documents are physical paper records that have been scanned — they contain large multi-page tables with payroll deductions and union membership statistics.

The core approach: send each PDF page as an image to a vision LLM (via Nebius AI), which performs OCR and table extraction simultaneously, returning structured JSON. That JSON is then assembled into `.xlsx` and `.docx` output files.

## Source documents

| File | Contents |
|------|----------|
| `source_data/SCAN0000.PDF` | Saro Agro Industrial payroll deductions table (multi-page) |
| `source_data/SCAN0001.PDF` | Union membership statistics by company, year, and demographics (multi-page) |

Both documents are primarily tables — large, continuous tables that span many pages. There is very little free text.

## GenAI pipeline: `ai_conversion/genai_pipeline.py`

### How it works

1. **Render** — Each PDF page is rendered to a JPEG image at 100 DPI using pymupdf
2. **Extract** — The image is sent to a Nebius AI vision LLM with a structured prompt requesting JSON output
3. **Parse** — The JSON response is parsed (with fallback handling for malformed responses)
4. **Merge** — Continuation pages (tables that span multiple pages) are merged into single tables
5. **Output** — Results written to `.xlsx` (one sheet per logical table) and `.docx` (text + tables interleaved)

### LLM JSON schema

Each page returns:
```json
{
  "page_type": "table" | "text" | "mixed",
  "continued_from_previous_page": true | false,
  "tables": [
    {
      "title": "Table title or null",
      "headers": ["Col A", "Col B"],
      "rows": [["val1", "val2"], ...]
    }
  ],
  "text_blocks": ["paragraph or heading text", ...]
}
```

The `continued_from_previous_page` flag is the key to merging — when `true`, the first table on that page is appended to the previous page's table rather than starting a new one.

### Multi-page table merging

Both the `.xlsx` and `.docx` outputs merge continuation tables:
- **Excel**: `tables_to_dfs()` concatenates rows across pages into one DataFrame per logical table (one sheet per table)
- **Word**: `_merge_table_dicts()` + `save_combined_docx()` does the same for the DOCX — one Word table per logical table, appearing at the page where it started, with text from all pages still visible under their page headings

### Models (Nebius AI)

| Model | Speed | Accuracy | Cost |
|-------|-------|----------|------|
| `Qwen/Qwen2.5-VL-72B-Instruct` | Slow (~2.5 min/page) | Best | Higher |
| `google/gemma-3-27b-it` | Medium | Good | Lower |
| `nvidia/Nemotron-Nano-V2-12b` | Fast | Acceptable | Lowest |

API is OpenAI-compatible: `https://api.studio.nebius.ai/v1/`

### Outputs

All outputs go to `outputs/<PDF stem>/`:
- `<stem>_tables.xlsx` — all tables, one sheet per logical table
- `<stem>_combined.docx` — text and tables in page order, merged tables as single Word tables
- `<stem>_raw.txt` — raw LLM JSON responses for every page (useful for debugging)

### Running it

```bash
# From repo root, with venv active and NEBIUS_API_KEY set
python3 ai_conversion/genai_pipeline.py                          # both PDFs, default model
python3 ai_conversion/genai_pipeline.py source_data/SCAN0000.PDF
python3 ai_conversion/genai_pipeline.py source_data/SCAN0001.PDF --model google/gemma-3-27b-it
python3 ai_conversion/genai_pipeline.py source_data/SCAN0000.PDF --dpi 300  # dense tables
```

### Key implementation details

- JSON fallback parsing: strips markdown fences, then regex-extracts outermost `{}`
- Retry on parse failure: re-sends the page with a stamp-aware prompt (handles rubber stamps/overlays on scans)
- Column padding: rows shorter than the header count are padded with `""` to maintain alignment
- Repeated header suppression: if a continuation page echoes the header row as data, it is dropped before merging
- The prompt instructs the model to set `continued_from_previous_page: true` when a page has no header row at the top (i.e. it starts with data rows)

## Security

API key is in `.env` as `NEBIUS_API_KEY`. This file is gitignored and must never be committed.
