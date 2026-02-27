#!/usr/bin/env python3
"""
pipeline.py — OCR-to-structured-data pipeline for union documents.

Processes combined Tesseract OCR text files and converts them to:
  SCAN0000_combined.txt  ->  outputs/payroll_deductions.csv + .xlsx
  SCAN0001_combined.txt  ->  outputs/membership_data.csv + .xlsx
  Any other .txt file    ->  outputs/<name>.docx

Requirements:
    pip install pandas openpyxl python-docx

Usage:
    python pipeline.py
    python pipeline.py --ocr-dir /path/to/ocr_output --out-dir /path/to/outputs
    python pipeline.py --file ocr_output/SCAN0001_combined.txt
"""

import re
import sys
import argparse
import pathlib

import pandas as pd

try:
    from docx import Document
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False
    print("NOTE: python-docx not installed — .docx export disabled.  Run: pip install python-docx")

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent


# =============================================================================
# Shared utilities
# =============================================================================

def clean_num(s):
    """Parse '1,893.92' -> 1893.92; return None on failure."""
    try:
        return float(str(s).replace(",", "").strip())
    except (ValueError, AttributeError):
        return None


def strip_page_artifacts(text):
    """
    Remove noise injected by the OCR combiner script:
      - File-separator lines:  ===== /mnt/g/.../page_001.txt =====
      - Page-number lines:     1{Page  /  2| Page |  /  13|Page_
    """
    text = re.sub(r"^=====.*?=====\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*\d+\s*[\|/\\{]\s*[Pp]age[\s\|_/\\]*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def save_outputs(df, stem, out_dir):
    """Save DataFrame as both .csv and .xlsx."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_p  = out_dir / f"{stem}.csv"
    xlsx_p = out_dir / f"{stem}.xlsx"
    df.to_csv(csv_p,  index=False)
    df.to_excel(xlsx_p, index=False, engine="openpyxl")
    print(f"    -> {csv_p.name}  ({len(df)} rows)")
    print(f"    -> {xlsx_p.name}")


# =============================================================================
# SCAN0000 — Payroll deductions parser
# =============================================================================

# Lines that are page headers / totals — skip these
_PAYROLL_SKIP = re.compile(
    r"SARO AGRO INDUSTRIAL|DEDUCTIONS BY EMP|MONTH ENDING|CLASS:|DATE PRINTED|"
    r"EMPLOYEE\s+DEPT|CURRENT AMTS|OUTSTANDING|DEDUCTION\s*TOTAL|COMPANY TOTALS|"
    r"D7001|=====",
    re.IGNORECASE,
)

# Known department codes (some OCR'd as "01" / "09")
_DEPT = r"(?:ACCTS|PRDCTN|SLS|MKTNG|PUMP|WS|GEN|ST|PROJ|SW|01|09)"

# One employee row.  Groups: emp_id, name, dept, month_amt, qty, ytd_amt
# \W* after dept absorbs occasional trailing "." from OCR (e.g. "WS.")
_EMP_ROW = re.compile(
    rf"^(\S+)\s+(.+?)\s+({_DEPT})\W*\s+([\d.,]+)\s+([\d.]+)\s+([\d.,]+)",
    re.IGNORECASE,
)


def parse_payroll(txt_path, out_dir):
    """
    Parse the payroll deduction table from SCAN0000.

    Columns out: Company, Period, Employee_ID, Name, Department,
                 Month_Amt_ZMW, Quantity, YTD_Amt_ZMW, Currency
    """
    print(f"\n[Payroll] {txt_path.name}")
    text = txt_path.read_text(encoding="utf-8", errors="replace")

    company_m = re.search(r"(SARO AGRO INDUSTRIAL\s*LTD)", text, re.IGNORECASE)
    period_m  = re.search(r"MONTH ENDING[:\s]+(\S[^\n]*)", text, re.IGNORECASE)
    company   = company_m.group(1).strip() if company_m else "Unknown"
    period    = period_m.group(1).strip()  if period_m  else "Unknown"

    rows = []
    for line in text.splitlines():
        if _PAYROLL_SKIP.search(line) or not line.strip():
            continue
        m = _EMP_ROW.match(line)
        if not m:
            continue
        emp_id, name, dept, month_amt, qty, ytd_amt = m.groups()
        rows.append({
            "Company":       company,
            "Period":        period,
            "Employee_ID":   emp_id.strip(),
            "Name":          name.strip(),
            "Department":    dept.upper(),
            "Month_Amt_ZMW": clean_num(month_amt),
            "Quantity":      clean_num(qty),
            "YTD_Amt_ZMW":   clean_num(ytd_amt),
            "Currency":      "ZMW",
        })

    if not rows:
        print("  [!] No employee rows found — check input file.")
        return

    df = pd.DataFrame(rows).sort_values(["Department", "Employee_ID"]).reset_index(drop=True)
    print(f"  {len(df)} employees across {df['Department'].nunique()} departments")
    save_outputs(df, "payroll_deductions", out_dir)


# =============================================================================
# SCAN0001 — Membership statistics parser
# =============================================================================

# Canonical company names (match order in the document)
COMPANIES = [
    "Shoprite Checkers", "Hungry Lion", "Pep Stores", "Pick n Pay",
    "Ok. Furnitures", "Choppies Superstores", "Builders Ware House",
    "Funicity", "SI Limbada", "The Cold Chain", "Game Stores",
    "Melisa Super", "Cheers", "Mr. Price", "City Clothing",
    "Capital Fisheries", "Zambian Breweries", "National Breweries",
    "Coca Cola Beverages", "BAT", "Lous Dreyfus", "Manal Investements",
    "Tiger Feeds", "Polythene Products", "Lamasat International",
    "Habib Industries", "Kings Chemicals", "Zamcapitol", "Aqua Aller",
    "Sikale wood", "ACSZ", "African power Coal Mine", "Uniturtle Industries",
    "Polymer Containers", "Adla Industries", "Good Time Steel",
    "SARO Agro Industrial", "African Milling", "National Milling",
    "Superior Milling", "Ghiradi Milling", "FVG Milling", "Choma Milling",
    "Mr Clean", "Zamseed Company", "Clean Fast", "ZEPH",
    "Amalgamated Dress", "Gloria Knittings", "Gourock Ropes",
    "Ndola General Dealers", "Chimanga Changa", "Machcon Foods",
    "Merco 1971", "Vitfro", "Menco Clothing", "Invesco",
    "Unit Distributions", "Unit Garments", "Unit Packages",
    "Zambezi Paper Mills", "Global Indsustries", "SGC Investments",
    "Gourocks Plastics", "Antelope Milling", "Naran Brothers",
    "Olympic Milling", "Champion Industries", "AEL Limited",
    "Strong Park", "PSV Limited", "Acton Investments", "ALPHO Plastics",
    "Food Lovers", "Prince Bakery", "North wood",
]

# OCR variants: the scanner often drops or line-wraps the second word of a
# multi-word company name, so we fall back to a unique fragment that IS present.
_ALIASES = {
    "Shoprite Checkers":      ["Shoprite"],
    "Pick n Pay":             ["Pick *n", "Pick n"],
    "Choppies Superstores":   ["Choppies"],
    "Zambian Breweries":      ["Zambian Active"],   # "Active" distinguishes from line-wrapped "Breweries Plc"
    "National Breweries":     ["National Active"],  # "L National Milling" keeps exact match for Milling
    "Manal Investements":     ["Manal"],
    "Polythene Products":     ["Polythene"],
    "Lamasat International":  ["Lamasat"],
    "Uniturtle Industries":   ["Uniturtle"],
    "Polymer Containers":     ["Polymer Active"],   # "Polymer" alone would match "Polythene"? No, but be safe
    "Amalgamated Dress":      ["Amalgamated"],
    "Chimanga Changa":        ["Chimanga"],
    "Unit Distributions":     ["Distributions"],   # "Unit" matches "Uniturtle" first; use second word
    "Global Indsustries":     ["Global Active"],
    "SGC Investments":        ["SGC"],
    "Gourocks Plastics":      ["Gourocks"],         # distinct spelling from "Gourock Ropes"
    "Champion Industries":    ["Champion"],
    "Acton Investments":      ["Acton"],
    "FVG Milling":            ["ANG Milling", "FNG Milling"],
    "Zamseed Company":        ["Zamseed"],
    "Merco 1971":             ["Merco (1971)", "Merco(1971)"],
    "Mr. Price":              ["Mr, Price", "Mr Price"],
    "SARO Agro Industrial":   ["SARO Agro", "Saro Agro"],
    "Lous Dreyfus":           ["Louis Dreyfus"],
    "Gourocks Plastics":      ["Gourocks"],
}

_RE_YEAR  = re.compile(r"(20\d\d)\s*\(\s*([\d,]+)\s*\)")
_RE_TOTAL = re.compile(r"Total\s*No[.,\s]*\(?\s*([\d,]+)\s*\)?", re.IGNORECASE)
# Handles dashes, tildes, plus-signs, and OCR dot before the opening paren
_RE_AGE   = re.compile(r"(\d{2})\s*[—\-~+]+\s*(\d{2})[.\s]*\(\s*(\d+)\s*%\s*\)")


def _locate(text, company):
    """
    Return the char offset of `company` in `text`, or -1.
    Tries: canonical name -> known aliases -> first two words.
    """
    idx = text.find(company)
    if idx != -1:
        return idx
    for alias in _ALIASES.get(company, []):
        idx = text.find(alias)
        if idx != -1:
            return idx
    words = company.split()
    if len(words) >= 2:
        idx = text.find(f"{words[0]} {words[1]}")
        if idx != -1:
            return idx
    return -1


def parse_membership(txt_path, out_dir):
    """
    Parse the membership statistics table from SCAN0001.

    Columns out: Company, Year, Total_Membership,
                 Male_Total, Female_Total,
                 Male_20_35_pct, Male_36_55_pct, Male_56_65_pct,
                 Female_20_35_pct, Female_36_55_pct, Female_56_65_pct
    """
    print(f"\n[Membership] {txt_path.name}")
    text = txt_path.read_text(encoding="utf-8", errors="replace")
    text = strip_page_artifacts(text)

    # Build ordered list of (offset, canonical_name) for every found company
    positions = []
    for co in COMPANIES:
        off = _locate(text, co)
        if off != -1:
            positions.append((off, co))
    positions.sort()

    not_found = [co for co in COMPANIES if _locate(text, co) == -1]
    if not_found:
        preview = ", ".join(not_found[:6]) + ("..." if len(not_found) > 6 else "")
        print(f"  [!] {len(not_found)} companies not located: {preview}")

    rows = []
    for i, (start, company) in enumerate(positions):
        # Chunk ends at the next company or at end of text
        end   = positions[i + 1][0] if i + 1 < len(positions) else len(text)
        chunk = text[start:end]

        years = _RE_YEAR.findall(chunk)
        if not years:
            print(f"  [!] No yearly data found for '{company}'")
            continue

        # First two "Total No." hits are male then female
        totals       = _RE_TOTAL.findall(chunk)
        male_total   = int(totals[0].replace(",", "")) if len(totals) >= 1 else None
        female_total = int(totals[1].replace(",", "")) if len(totals) >= 2 else None

        # Age groups: first 3 hits are male, next 3 are female
        age_hits   = _RE_AGE.findall(chunk)
        male_ages, female_ages = {}, {}
        for j, (a, b, pct) in enumerate(age_hits[:6]):
            bucket = male_ages if j < 3 else female_ages
            bucket[f"{a}-{b}"] = int(pct)

        for year, members in years:
            rows.append({
                "Company":          company,
                "Year":             int(year),
                "Total_Membership": int(members.replace(",", "")),
                "Male_Total":       male_total,
                "Female_Total":     female_total,
                "Male_20_35_pct":   male_ages.get("20-35"),
                "Male_36_55_pct":   male_ages.get("36-55"),
                "Male_56_65_pct":   male_ages.get("56-65"),
                "Female_20_35_pct": female_ages.get("20-35"),
                "Female_36_55_pct": female_ages.get("36-55"),
                "Female_56_65_pct": female_ages.get("56-65"),
            })

    if not rows:
        print("  [!] No rows extracted — check input file.")
        return

    df = pd.DataFrame(rows).sort_values(["Company", "Year"]).reset_index(drop=True)

    # Sanity flag: male+female should equal total (gaps expected due to OCR noise)
    check      = df["Male_Total"].fillna(0) + df["Female_Total"].fillna(0)
    n_mismatch = int((check != df["Total_Membership"]).sum())
    if n_mismatch:
        print(f"  [i] {n_mismatch} rows where Male+Female != Total_Membership (OCR gap or rounding)")

    print(f"  {len(df)} rows across {df['Company'].nunique()} companies")
    save_outputs(df, "membership_data", out_dir)


# =============================================================================
# Generic text -> DOCX  (for text-heavy / narrative documents)
# =============================================================================

def text_to_docx(txt_path, out_dir):
    """
    Convert a cleaned OCR text file to a Word document.
    Short single lines with no terminal punctuation become headings;
    everything else becomes a body paragraph.
    """
    if not HAS_DOCX:
        print(f"  [!] python-docx not installed; skipping {txt_path.name}")
        return

    print(f"\n[Text->DOCX] {txt_path.name}")
    text = txt_path.read_text(encoding="utf-8", errors="replace")
    text = strip_page_artifacts(text)

    doc = Document()
    doc.core_properties.title = txt_path.stem

    paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    for para in paras:
        lines = para.splitlines()
        # Short single-line with no sentence-ending punctuation -> heading
        if len(lines) == 1 and len(para) < 80 and para[-1] not in ".,:;":
            doc.add_heading(para, level=2)
        else:
            doc.add_paragraph(para)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{txt_path.stem}.docx"
    doc.save(str(out_path))
    print(f"    -> {out_path.name}  ({len(paras)} paragraphs)")


# =============================================================================
# Orchestrator
# =============================================================================

def process_file(txt_path, out_dir):
    """Route a file to the correct parser based on its filename."""
    name = txt_path.name.lower()
    if "scan0000" in name:
        parse_payroll(txt_path, out_dir)
    elif "scan0001" in name:
        parse_membership(txt_path, out_dir)
    else:
        text_to_docx(txt_path, out_dir)


def main():
    ap = argparse.ArgumentParser(description="Union document OCR pipeline")
    ap.add_argument(
        "--ocr-dir", type=pathlib.Path,
        default=SCRIPT_DIR / "ocr_output",
        help="Folder containing combined .txt OCR files  (default: ocr_output/)",
    )
    ap.add_argument(
        "--out-dir", type=pathlib.Path,
        default=SCRIPT_DIR / "outputs",
        help="Destination folder for output files  (default: outputs/)",
    )
    ap.add_argument(
        "--file", type=pathlib.Path,
        help="Process a single specific file instead of scanning --ocr-dir",
    )
    args = ap.parse_args()

    if args.file:
        files = [args.file]
    else:
        ocr_dir = args.ocr_dir
        if not ocr_dir.exists():
            print(f"Error: OCR directory not found: {ocr_dir}")
            sys.exit(1)
        # Prefer *combined*.txt files; fall back to all .txt
        files = sorted(ocr_dir.glob("*combined*.txt"))
        if not files:
            files = sorted(ocr_dir.glob("*.txt"))
        print(f"Found {len(files)} file(s) to process in {ocr_dir}/")

    for f in files:
        process_file(f, args.out_dir)

    print(f"\nDone. Outputs written to: {args.out_dir}/")


if __name__ == "__main__":
    main()
