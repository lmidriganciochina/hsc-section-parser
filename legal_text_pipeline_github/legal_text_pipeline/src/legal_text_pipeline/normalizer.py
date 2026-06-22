# -*- coding: utf-8 -*-
"""
normalizer.py
=============
Extracts, cleans, and validates regulatory code strings from raw text fields.

Handles the messy reality of regulatory code columns in government datasets:
  - Mixed formats (HSC codes, CFR codes, references mixed with descriptions)
  - Range notation (a-c), (1-7)
  - Extra whitespace and encoding artifacts (x000D)
  - Non-code values that need to be filtered out

Author: Milly Ciochina
"""

import re
import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ─── PATTERNS ─────────────────────────────────────────────────────────────────

# Matches numeric section codes: 1250, 1280.15, 1265.5a, etc.
MAIN_SECTION_PATTERN = re.compile(r"^(?:\d{2,7})(?:\.\d{1,4})?\.?[a-z]?")

# Full legal reference pattern: main section + optional subsections
FULL_REFERENCE_PATTERN = re.compile(
    r"^(?:\d{2,7})(?:\.\d{1,4})?\.?[a-z]?"
    r"(\s*\([a-z]\)\s*)*(\s*\(\d\)\s*)*(\s*\([A-Z]\)\s*)*(\s*\([ivxlcIVXLCDM]+\)\s*)*$"
)

# HSC code prefix: starts with 'h', 'H', or a digit
HSC_PREFIX_PATTERN = re.compile(r"^[hH0-9]")

# Parenthetical section markers to strip from the beginning of strings
LEADING_PAREN_PATTERN = re.compile(
    r'^(?:\s*"?\s*\(\s*[A-Za-z0-9ivxIVX]+\s*\)\s*"?\s*\n*)+'
)

# Microsoft Word encoding artifact
X000D_PATTERN = re.compile(r"_?x000D_?")


# ─── CODE EXTRACTION ──────────────────────────────────────────────────────────

def extract_hsc_code(raw_value: str) -> Optional[str]:
    """
    Extract a clean HSC (Health & Safety Code) section reference from a
    raw string that may contain the code plus surrounding text.

    Returns the full reference (e.g., '1280.15(b)(1)(A)') or None if
    the input does not contain a recognizable HSC code.

    Parameters
    ----------
    raw_value : str
        Raw value from a regulatory code column.

    Returns
    -------
    str or None

    Examples
    --------
    >>> extract_hsc_code('HSC 1280.15(b)(1)')
    '1280.15(b)(1)'
    >>> extract_hsc_code('Some non-code text')
    None
    """
    if pd.isna(raw_value):
        return None

    text = str(raw_value).strip()

    # Full reference pattern including sections
    full_pattern = re.compile(r"(\d{2,7}(?:\.\d{1,4})?\.?[a-z]?(?:\s*\([^)]+\))*)")
    match = full_pattern.search(text)
    return match.group(0).strip() if match else None


def extract_numeric_code_only(text: str) -> Optional[str]:
    """
    Extract just the numeric portion of a legal code reference,
    without subsection markers.

    Parameters
    ----------
    text : str
        Full reference string, e.g., '1280.15(b)(1)(A)'.

    Returns
    -------
    str or None
        Numeric code only, e.g., '1280.15'.

    Examples
    --------
    >>> extract_numeric_code_only('1280.15(b)(1)(A)')
    '1280.15'
    >>> extract_numeric_code_only('1250')
    '1250'
    """
    if pd.isna(text):
        return None
    pattern = re.compile(r"(\d{2,7})(\.\d{1,4})?\.?")
    match = pattern.search(str(text))
    return match.group(0) if match else None


def is_valid_hsc_code(value: str) -> bool:
    """
    Return True if the value looks like a valid HSC code reference.

    Parameters
    ----------
    value : str

    Returns
    -------
    bool

    Examples
    --------
    >>> is_valid_hsc_code('1280.15(b)(1)')
    True
    >>> is_valid_hsc_code('some description text')
    False
    """
    if pd.isna(value) or str(value).strip() in ("", "0", "nan"):
        return False
    return bool(HSC_PREFIX_PATTERN.match(str(value).strip()))


def is_valid_reference_format(reference: str) -> bool:
    """
    Validate that a section reference string matches the expected format:
    numeric code followed by properly ordered parenthetical sections.

    Parameters
    ----------
    reference : str

    Returns
    -------
    bool

    Examples
    --------
    >>> is_valid_reference_format('1280.15(b)(1)(A)(ii)')
    True
    >>> is_valid_reference_format('1280.15(1)(b)')   # wrong order
    False
    """
    return bool(FULL_REFERENCE_PATTERN.match(str(reference).strip()))


# ─── TEXT CLEANING ────────────────────────────────────────────────────────────

def strip_leading_section_number(text: str) -> str:
    """
    Remove the leading numeric section code from the beginning of a text string.

    Used to normalize extracted text before comparison.

    Parameters
    ----------
    text : str

    Returns
    -------
    str

    Examples
    --------
    >>> strip_leading_section_number('1280.15 The licensee shall...')
    'The licensee shall...'
    """
    if pd.isna(text):
        return ""
    text = str(text)
    match = re.match(r"^(?:\d{2,7})(?:\.\d{1,4})?\.?[a-z]?\s*\.*\s*", text)
    return text[match.end():].strip() if match else text


def strip_leading_parentheticals(text: str) -> str:
    """
    Remove leading parenthetical section markers from the beginning of a string.

    Handles cases where extracted text begins with '(a)' or '(1)' markers
    that should be stripped before text comparison.

    Parameters
    ----------
    text : str

    Returns
    -------
    str
    """
    if pd.isna(text):
        return ""
    return LEADING_PAREN_PATTERN.sub("", str(text)).strip()


def remove_encoding_artifacts(text: str) -> str:
    """
    Remove Microsoft Word / Excel encoding artifacts (x000D line breaks).

    Parameters
    ----------
    text : str

    Returns
    -------
    str
    """
    if pd.isna(text):
        return ""
    return X000D_PATTERN.sub("", str(text)).strip()


def clean_for_comparison(text: str) -> str:
    """
    Normalize text for comparison by removing all non-alphanumeric characters.

    Used to compare extracted web text against stored regulatory text
    in a format-agnostic way.

    Parameters
    ----------
    text : str

    Returns
    -------
    str
        Alphanumeric characters only, lowercase.

    Examples
    --------
    >>> clean_for_comparison('The licensee shall: (a) maintain...')
    'thelicenseeshallmaintain'
    """
    if pd.isna(text) or text is None:
        return ""
    return "".join(char for char in str(text) if char.isalnum()).lower()


def extract_ranges_from_text(text: str) -> list:
    """
    Find all [number - number] range patterns in a text string.

    Used to extract numeric ranges from regulatory references
    embedded in descriptive text.

    Parameters
    ----------
    text : str

    Returns
    -------
    list of str
        List of range strings like ['100 - 200', '300 - 400'].

    Examples
    --------
    >>> extract_ranges_from_text('Applies to sections [1250 - 1290] and [1300 - 1350]')
    ['1250 - 1290', '1300 - 1350']
    """
    pattern = re.compile(r"\[\s*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*\]")
    matches = pattern.findall(str(text))
    return [f"{start} - {end}" for start, end in matches]


def value_is_in_ranges(value, range_list: list):
    """
    Check whether a numeric value falls within any of a list of ranges.

    Parameters
    ----------
    value : str, int, or float
        The value to check.
    range_list : list of str
        List of range strings like ['1250 - 1290', '1300 - 1350'].

    Returns
    -------
    float or NaN
        The value if it falls within a range, NaN otherwise.

    Examples
    --------
    >>> value_is_in_ranges('1265', ['1250 - 1290'])
    1265.0
    >>> value_is_in_ranges('1400', ['1250 - 1290'])
    nan
    """
    if pd.isna(value):
        return np.nan
    try:
        numeric_value = float(str(value).rstrip("."))
    except ValueError:
        return np.nan

    for range_str in range_list:
        start, end = map(float, range_str.split(" - "))
        if start <= numeric_value <= end:
            return numeric_value
    return np.nan


# ─── DATAFRAME-LEVEL OPERATIONS ───────────────────────────────────────────────

def prepare_code_column(
    df: pd.DataFrame,
    raw_col: str,
    hsc_col: str = "hsc_code",
    numeric_col: str = "numeric_code",
    valid_flag_col: str = "is_valid_hsc",
) -> pd.DataFrame:
    """
    Process a raw regulatory code column into cleaned, validated columns.

    Adds three new columns to the DataFrame:
    - hsc_code: full extracted HSC reference (e.g., '1280.15(b)(1)')
    - numeric_code: numeric portion only (e.g., '1280.15')
    - is_valid_hsc: boolean flag

    Parameters
    ----------
    df : pd.DataFrame
    raw_col : str
        Name of the column containing raw code strings.
    hsc_col, numeric_col, valid_flag_col : str
        Names for the output columns.

    Returns
    -------
    pd.DataFrame
        DataFrame with new columns added.
    """
    df = df.copy()
    df[valid_flag_col] = df[raw_col].apply(
        lambda x: is_valid_hsc_code(x) if not pd.isna(x) else False
    )
    df[hsc_col] = df[raw_col].apply(
        lambda x: extract_hsc_code(x) if df.loc[df[raw_col] == x, valid_flag_col].any() else None
    )
    df[numeric_col] = df[hsc_col].apply(
        lambda x: extract_numeric_code_only(x) if x else None
    )
    logger.info(
        f"Code column prepared: {df[valid_flag_col].sum()} valid HSC codes "
        f"out of {len(df)} rows"
    )
    return df


def batch_clean_text_columns(
    df: pd.DataFrame,
    text_col: str,
    reference_col: str,
    out_text_col: str = "extracted_clean",
    out_ref_col: str = "reference_clean",
) -> pd.DataFrame:
    """
    Apply full cleaning pipeline to text and reference columns in a DataFrame.

    Strips leading section numbers, parentheticals, encoding artifacts,
    and prepares both columns for comparison.

    Parameters
    ----------
    df : pd.DataFrame
    text_col : str
        Column containing extracted web text.
    reference_col : str
        Column containing reference text from the database.
    out_text_col, out_ref_col : str
        Output column names.

    Returns
    -------
    pd.DataFrame
    """
    df = df.copy()

    def clean_extracted(text):
        text = strip_leading_section_number(str(text))
        text = strip_leading_parentheticals(text)
        return text.strip()

    def clean_reference(text):
        text = strip_leading_parentheticals(str(text))
        text = remove_encoding_artifacts(text)
        return text.strip()

    df[out_text_col] = df[text_col].apply(clean_extracted)
    df[out_ref_col]  = df[reference_col].apply(clean_reference)
    return df
