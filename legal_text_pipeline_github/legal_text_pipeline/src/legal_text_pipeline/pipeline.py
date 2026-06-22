# -*- coding: utf-8 -*-
"""
pipeline.py
===========
High-level orchestrator for the legal text extraction and validation pipeline.

Ties together fetcher, parser, and normalizer into a single callable
that processes a DataFrame of regulatory codes end-to-end.

Author: Milly Ciochina
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

from .fetcher  import LegalTextFetcher, make_hsc_fetcher
from .parser   import (
    expand_ranges, tokenize_legal_text,
    parse_section_hierarchy, extract_section_text, MAIN_SECTION_PATTERN
)
from .normalizer import (
    clean_for_comparison, strip_leading_section_number,
    strip_leading_parentheticals, remove_encoding_artifacts, is_valid_hsc_code
)

logger = logging.getLogger(__name__)


# ─── SINGLE CODE PROCESSOR ────────────────────────────────────────────────────

class LegalTextPipeline:
    """
    End-to-end pipeline: code string → fetched web text → parsed section text.

    Parameters
    ----------
    fetcher : LegalTextFetcher
        Configured fetcher for the target legal source.

    Examples
    --------
    >>> from legal_text_pipeline import LegalTextPipeline, make_hsc_fetcher
    >>> pipeline = LegalTextPipeline(fetcher=make_hsc_fetcher())
    >>> text = pipeline.process_code('1280.15(b)(1)')
    >>> print(text)
    """

    def __init__(self, fetcher: LegalTextFetcher):
        self.fetcher = fetcher

    def process_code(self, code_string: str) -> str:
        """
        Process a single legal code string and return the extracted section text.

        Parameters
        ----------
        code_string : str
            Full reference like '1280.15(b)(1)(A)' or just '1250'.

        Returns
        -------
        str
            Extracted text for that section, or an error message string.
        """
        if not code_string or str(code_string).strip() in ("0", "", "nan"):
            return "Not a valid code"

        code_string = str(code_string).strip()
        expanded    = expand_ranges(code_string)

        # Split numeric code from section markers
        match = MAIN_SECTION_PATTERN.match(code_string)
        if not match:
            return f"Unrecognized format: {code_string}"

        numeric_code = match.group()
        section_ref  = code_string[len(numeric_code):].strip()

        # Fetch raw text from source
        raw_text = self.fetcher.fetch(numeric_code)
        if raw_text is None:
            return f"nonexistent code {code_string}"

        # If no section reference, return full raw text
        if not section_ref:
            return raw_text.strip()

        # Parse hierarchy and extract requested section
        sentences = tokenize_legal_text(raw_text)
        hierarchy, main_section = parse_section_hierarchy(sentences)

        if main_section is None:
            return f"Could not parse section structure for {numeric_code}"

        section_text = extract_section_text(hierarchy, main_section, expanded)
        return section_text.strip() if section_text else f"Section not found: {section_ref}"

    def process_dataframe(
        self,
        df: pd.DataFrame,
        code_col: str,
        output_col: str = "extracted_text",
        n_parts: int = 8,
        delay_seconds: float = 0.5,
    ) -> pd.DataFrame:
        """
        Process all codes in a DataFrame column, with chunking to avoid
        overloading the remote server.

        Splits the DataFrame into `n_parts` chunks and processes each
        independently — matching the chunked approach in the original pipeline
        that was needed because the California legislature website interrupts
        connections on large batch requests.

        Parameters
        ----------
        df : pd.DataFrame
        code_col : str
            Column containing code strings.
        output_col : str
            Name of the output column.
        n_parts : int
            Number of chunks to split the DataFrame into.
        delay_seconds : float
            Delay between requests within each chunk.

        Returns
        -------
        pd.DataFrame
            Original DataFrame with extracted text column added.
        """
        import time

        df = df.copy()
        parts = np.array_split(df, n_parts)
        processed = []

        for i, part in enumerate(parts):
            logger.info(f"Processing chunk {i + 1}/{n_parts} ({len(part)} rows)")
            part = part.copy()
            results = []
            for code in part[code_col]:
                result = self.process_code(str(code))
                results.append(result)
                time.sleep(delay_seconds)
            part[output_col] = results
            processed.append(part)

        return pd.concat(processed, axis=0, ignore_index=True)


# ─── VALIDATION ───────────────────────────────────────────────────────────────

class TextComparisonValidator:
    """
    Validates extracted web text against stored reference text in a DataFrame.

    Comparison is done on cleaned, alphanumeric-only versions of both strings
    to be robust against formatting differences, punctuation variations,
    and encoding artifacts.

    Examples
    --------
    >>> validator = TextComparisonValidator()
    >>> result = validator.compare('The licensee shall maintain...', '1250.5 The licensee shall maintain...')
    >>> print(result)  # 'match'
    """

    NONEXISTENT_MARKER = "nonexistent code"

    def compare_row(
        self,
        extracted_text: str,
        reference_text: str,
        code_value: str = "",
    ) -> str:
        """
        Compare extracted web text against stored reference text for one row.

        Parameters
        ----------
        extracted_text : str
            Text extracted from the website.
        reference_text : str
            Reference text from the internal database.
        code_value : str
            The code string, used to identify non-HSC rows.

        Returns
        -------
        str
            One of:
            - 'match': texts are identical after cleaning
            - 'match but not complete': one is a substring of the other
            - 'Not a HSC Code': code is empty/zero (not applicable)
            - 'nonexistent code': code was not found on the website
            - Character + index string: first diverging character and its position
        """
        # Non-HSC code rows
        if not is_valid_hsc_code(code_value):
            return "Not a HSC Code"

        # Code not found on website
        if self.NONEXISTENT_MARKER in str(extracted_text):
            return "nonexistent code"

        clean_extracted  = clean_for_comparison(extracted_text)
        clean_reference  = clean_for_comparison(reference_text)

        if clean_extracted == clean_reference:
            return "match"

        if clean_extracted in clean_reference or clean_reference in clean_extracted:
            return "match but not complete"

        # Find first diverging character
        for i in range(min(len(clean_extracted), len(clean_reference))):
            if clean_extracted[i] != clean_reference[i]:
                return f"diverge at index {i}: extracted='{clean_extracted[i]}' ref='{clean_reference[i]}'"

        longer = (
            f"extracted longer at {len(clean_reference)}: '{clean_extracted[len(clean_reference)]}'"
            if len(clean_extracted) > len(clean_reference)
            else f"reference longer at {len(clean_extracted)}: '{clean_reference[len(clean_extracted)]}'"
        )
        return longer

    def validate_dataframe(
        self,
        df: pd.DataFrame,
        extracted_col: str,
        reference_col: str,
        code_col: str,
        result_col: str = "comparison_result",
    ) -> pd.DataFrame:
        """
        Apply text comparison validation across all rows of a DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
        extracted_col : str
            Column with text extracted from the web.
        reference_col : str
            Column with stored reference text.
        code_col : str
            Column with HSC code strings (used to identify non-HSC rows).
        result_col : str
            Name for the output column.

        Returns
        -------
        pd.DataFrame
        """
        df = df.copy()
        df[extracted_col] = df[extracted_col].astype(str)
        df[reference_col] = df[reference_col].astype(str)

        df[result_col] = df.apply(
            lambda row: self.compare_row(
                row[extracted_col], row[reference_col], row[code_col]
            ),
            axis=1,
        )

        # Summary statistics
        counts = df[result_col].value_counts(dropna=False)
        logger.info(f"Validation results:\n{counts.to_string()}")
        return df


# ─── CONVENIENCE ENTRY POINT ──────────────────────────────────────────────────

def run_hsc_pipeline(
    input_df: pd.DataFrame,
    code_col: str,
    reference_col: Optional[str] = None,
    output_path: Optional[str] = None,
    n_parts: int = 8,
) -> pd.DataFrame:
    """
    Full HSC pipeline: extract web text and optionally validate against reference.

    Parameters
    ----------
    input_df : pd.DataFrame
        DataFrame with a column of HSC code strings.
    code_col : str
        Name of the column containing HSC codes.
    reference_col : str, optional
        If provided, compare extracted text against this column and add results.
    output_path : str, optional
        If provided, save the final DataFrame to this CSV path.
    n_parts : int
        Number of chunks for batched web fetching.

    Returns
    -------
    pd.DataFrame
        DataFrame with extracted text (and comparison results if reference_col given).

    Examples
    --------
    >>> import pandas as pd
    >>> from legal_text_pipeline import run_hsc_pipeline
    >>> df = pd.read_excel('my_codes.xlsx')
    >>> result = run_hsc_pipeline(df, code_col='CFR', reference_col='TAGTEXTM', output_path='results.csv')
    """
    fetcher  = make_hsc_fetcher()
    pipeline = LegalTextPipeline(fetcher=fetcher)
    df_out   = pipeline.process_dataframe(input_df, code_col=code_col, n_parts=n_parts)

    if reference_col and reference_col in df_out.columns:
        # Clean reference column
        df_out["reference_clean"] = df_out[reference_col].apply(
            lambda t: remove_encoding_artifacts(strip_leading_parentheticals(str(t)))
        )
        df_out["extracted_clean"] = df_out["extracted_text"].apply(
            lambda t: strip_leading_parentheticals(strip_leading_section_number(str(t)))
        )
        validator = TextComparisonValidator()
        df_out = validator.validate_dataframe(
            df_out,
            extracted_col="extracted_clean",
            reference_col="reference_clean",
            code_col=code_col,
        )

    if output_path:
        df_out.to_csv(output_path, index=False)
        logger.info(f"Results saved to {output_path}")

    return df_out
