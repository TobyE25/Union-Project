import re
import pandas as pd

DIR = r"G:\My Drive\union_project\ocr_output"

# Read the combined file
with open(f"{DIR}/SCAN0001_combined.txt", "r") as f:
    text = f.read()

companies = [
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
    "Food Lovers", "Prince Bakery", "North wood"
]

# Patterns
year_pattern     = re.compile(r'(20\d\d)\s*\(([\d,]+)\)')
total_no_pattern = re.compile(r'Total\s*No[.\s]*\(?([\d,]+)\)?', re.IGNORECASE)
age_pattern      = re.compile(r'(\d{2})\s*[—\-]\s*(\d{2})\s*\(([\d]+)%\)')

def extract_age_groups(chunk):
    """Returns dict of age_group: percentage from a chunk of text"""
    matches = age_pattern.findall(chunk)
    result = {}
    for start, end, pct in matches:
        key = f"{start}-{end}"
        result[key] = int(pct)
    return result

def get_company_chunk(text, company, chunk_size=800):
    """Find company in text and return surrounding chunk"""
    # Try full name first, then first two words
    idx = text.find(company)
    if idx == -1:
        words = company.split()
        if len(words) >= 2:
            idx = text.find(words[0] + " " + words[1])
    if idx == -1:
        return None
    return text[idx:idx+chunk_size]

rows = []

for company in companies:
    chunk = get_company_chunk(text, company)
    if chunk is None:
        print(f"WARNING: Could not find '{company}' in text")
        continue

    # Extract yearly memberships
    years = year_pattern.findall(chunk)
    if not years:
        print(f"WARNING: No yearly data found for '{company}'")
        continue

    # Split chunk into male/female halves
    # Male data comes before female in the document
    half = len(chunk) // 2
    male_chunk   = chunk[:half]
    female_chunk = chunk[half:]

    # Extract male total
    male_totals = total_no_pattern.findall(male_chunk)
    male_total  = int(male_totals[0].replace(",", "")) if male_totals else None

    # Extract female total
    female_totals = total_no_pattern.findall(female_chunk)
    female_total  = int(female_totals[0].replace(",", "")) if female_totals else None

    # Extract age groups (male = first set, female = second set)
    all_age_matches = age_pattern.findall(chunk)
    
    # Split age matches into male and female (3 age groups each)
    male_ages   = {}
    female_ages = {}
    if len(all_age_matches) >= 3:
        for start, end, pct in all_age_matches[:3]:
            male_ages[f"{start}-{end}"] = int(pct)
    if len(all_age_matches) >= 6:
        for start, end, pct in all_age_matches[3:6]:
            female_ages[f"{start}-{end}"] = int(pct)

    # One row per year
    for year, members in years:
        rows.append({
            "Company":              company,
            "Year":                 int(year),
            "Total_Membership":     int(members.replace(",", "")),
            "Male_Total":           male_total,
            "Female_Total":         female_total,
            "Male_20_35_pct":       male_ages.get("20-35"),
            "Male_36_55_pct":       male_ages.get("36-55"),
            "Male_56_65_pct":       male_ages.get("56-65"),
            "Female_20_35_pct":     female_ages.get("20-35"),
            "Female_36_55_pct":     female_ages.get("36-55"),
            "Female_56_65_pct":     female_ages.get("56-65"),
        })

# Create dataframe
df = pd.DataFrame(rows)
df = df.sort_values(["Company", "Year"]).reset_index(drop=True)

# Save outputs
df.to_csv(f"{DIR}/membership_data_full.csv", index=False)
df.to_excel(f"{DIR}/membership_data_full.xlsx", index=False)

print(f"\nDone! {len(df)} rows across {df['Company'].nunique()} companies")
print("\nSample output:")
print(df.head(10).to_string())
print("\nColumns:", list(df.columns))

# Quick sanity check - flag rows where male+female doesnt add up
df["Check_Total"] = df["Male_Total"].fillna(0) + df["Female_Total"].fillna(0)
mismatches = df[df["Check_Total"] != df["Total_Membership"]]
if len(mismatches) > 0:
    print(f"\nNOTE: {len(mismatches)} rows where male+female != total membership")
    print("(this is expected for some companies due to OCR noise)")