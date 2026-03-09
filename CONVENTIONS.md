# Project Conventions

## Technical Standards
- This project uses Python 3.12
- Type hints must always be used in all Python code

## Project Purpose
This repository is dedicated to converting PDF documents into digital formats through both AI and non-AI optical character recognition (OCR) methods. The goal is to make document digitization as accurate and accessible as possible.

The project contains two main approaches:
1. AI-based conversion (using LLMs for improved OCR accuracy) - found in `ai_conversion/`
2. Non-AI conversion (traditional OCR methods) - found in `non_ai_conversion/`

Both pipelines aim to extract text and tables from PDF documents and convert them into editable digital formats like DOCX and XLSX. The repository also includes:
- A web application interface (`app.py`)
- Sample source data (contracts, tables)
- OCR output examples
- Documentation and conventions

## Output File Naming Conventions
- All AI-only outputs should have the suffix `_ai_only`
- All hybrid outputs should have the suffix `_hybrid`
