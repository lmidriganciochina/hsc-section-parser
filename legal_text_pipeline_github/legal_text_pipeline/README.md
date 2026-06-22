# Legal Text Extraction Pipeline

A reusable Python library for extracting, parsing, and validating hierarchically structured legal and regulatory text from government websites.

**Primary use case:** California Health & Safety Code (HSC)
**General use case:** Any URL-based legal text using standard parenthetical section hierarchy

---

## What this does

Regulatory datasets often contain code references like `1280.15(b)(1)(A)(ii)` — but not the actual text those codes refer to. This pipeline:

1. **Fetches** the full section text from the government website given a code number
2. **Parses** the hierarchical structure (section → subsection → sub-subsection → sub-sub-subsection) using a recursive NLP pipeline
3. **Navigates** to the exact subsection requested (e.g., extracts only `(b)(1)` from a 10-page section)
4. **Validates** extracted text against stored reference text in an Excel/CSV database, flagging matches, partial matches, and discrepancies

The parser handles standard legal parenthetical notation:
```
1280.15 Main section text...
  (a) Section text...
    (1) Subsection text...
      (A) Sub-subsection text...
        (i) Sub-sub-subsection text...
```

---

## Installation

```bash
pip install -r requirements.txt
```

Or install as a package:
```bash
pip install -e src/
```

---

## Quick start

### Single code lookup

```python
from legal_text_pipeline import LegalTextPipeline, make_hsc_fetcher

pipeline = LegalTextPipeline(fetcher=make_hsc_fetcher())

# Get the full text of section 1250
text = pipeline.process_code("1250")

# Get just subsection (b)(1)
text = pipeline.process_code("1280.15(b)(1)")

# Use range notation — expands (a-c) to (a)(b)(c)
text = pipeline.process_code("1250(a-c)")

# Deep reference
text = pipeline.process_code("1261.4(e)(3)(B)(ii)")

print(text)
```

### Command-line lookup

```bash
# Interactive mode
python -m legal_text_pipeline.cli

# Direct lookup
python -m legal_text_pipeline.cli --code "1280.15(b)(1)"
python -m legal_text_pipeline.cli --code "1250(a-c)" --verbose
```

### Batch DataFrame processing

```python
import pandas as pd
from legal_text_pipeline import run_hsc_pipeline

# Load your regulatory dataset
df = pd.read_excel("my_regulatory_codes.xlsx")

# Extract text for all codes and compare against stored reference text
result = run_hsc_pipeline(
    df,
    code_col="CFR",            # column containing HSC codes
    reference_col="TAGTEXTM",  # column with stored reference text (optional)
    output_path="results.csv",
    n_parts=8                  # chunks to avoid server rate limiting
)

print(result["comparison_result"].value_counts())
# match                   847
# match but not complete   43
# Not a HSC Code          120
# nonexistent code         12
```

### Use with any legal source

The pipeline is not HSC-specific. Configure it for any URL-based legal text:

```python
from legal_text_pipeline import LegalTextFetcher, LegalTextPipeline, make_generic_fetcher

# Any government website with code-based URLs
fetcher = make_generic_fetcher(
    base_url_template="https://example-state.gov/code/section?num={code}"
)
pipeline = LegalTextPipeline(fetcher=fetcher)
text = pipeline.process_code("12.345")
```

---

## Architecture

```
legal_text_pipeline/
├── src/legal_text_pipeline/
│   ├── __init__.py       # Public API exports
│   ├── fetcher.py        # Web content fetcher (configurable URL builder + parser)
│   ├── parser.py         # Hierarchical legal text parser (tokenizer + section extractor)
│   ├── normalizer.py     # Code string cleaning, validation, text normalization
│   ├── pipeline.py       # High-level orchestrator + text comparison validator
│   └── cli.py            # Command-line interface for interactive lookup
├── examples/
│   └── hsc_example.py    # Example usage script
├── tests/
│   └── test_parser.py    # Unit tests for parser functions
├── requirements.txt
└── README.md
```

### Module responsibilities

**`fetcher.py`** — Generic web fetcher. Configurable URL builder and text extractor let it work with any source. Includes retry logic, rate limiting, and batch fetching. The HSC-specific extractor handles the California legislature site's page structure.

**`parser.py`** — The core NLP pipeline. Tokenizes raw legal text using NLTK, applies three preprocessing passes (colon-split, parenthesis grouping, compound-line splitting), then parses the result into a nested dictionary representing the section hierarchy. Supports 4-level depth (section → subsection → sub-subsection → sub-sub-subsection).

**`normalizer.py`** — Cleans and validates regulatory code strings. Handles encoding artifacts (`x000D`), leading parentheticals, range notation, and text normalization for comparison.

**`pipeline.py`** — Ties everything together. `LegalTextPipeline.process_code()` handles a single code string end-to-end. `TextComparisonValidator` compares extracted text against stored reference text, classifying each row as match / partial match / nonexistent / not applicable.

---

## Key design decisions

**Why chunk the DataFrame into parts?**
The California legislature website interrupts connections on large sequential request batches. Splitting into chunks (default: 8) with small delays between requests prevents connection drops during bulk processing.

**Why compare on cleaned alphanumeric strings?**
Regulatory text stored in databases often has different whitespace, punctuation, and encoding than the web source. Comparing only alphanumeric characters removes formatting noise and makes the comparison robust to these differences.

**Why a 4-level hierarchy?**
California HSC sections use up to 4 levels of nested parenthetical notation: `(a)(1)(A)(i)`. The parser supports all four levels with special handling for `(i)` which is ambiguous between a section letter and a Roman numeral.

---

## Requirements

```
requests>=2.28.0
beautifulsoup4>=4.11.0
pandas>=1.5.0
numpy>=1.23.0
nltk>=3.7.0
openpyxl>=3.0.0
```

---

## Author

**Milly Ciochina, PhD**
Data Scientist | California Department of Public Health
UC Davis Center for Mind and Brain (Postdoctoral Scholar, 2021–2023)

Publications:
- Midrigan-Ciochina L, et al. (2024). White Matter Brain Differences in Monolingual and Highly Proficient Multilingual Speakers. *Neurobiology of Language (MIT Press).*
- Ayete Labi FB, Midrigan-Ciochina L, et al. (2026). Randomized prenatal/postnatal nutrient supplementation shows no long-term impact on cortical gray matter. *Frontiers in Human Neuroscience.*

---

## License

MIT License. This library does not include any government data or proprietary content.
The California Health & Safety Code text fetched at runtime is publicly available at
https://leginfo.legislature.ca.gov
