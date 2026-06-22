# -*- coding: utf-8 -*-
"""
legal_text_pipeline
===================
A reusable pipeline for extracting, parsing, and validating
hierarchically structured legal/regulatory text from government websites.

Primary use case: California Health & Safety Code (HSC)
General use case: Any URL-based legal text with standard parenthetical hierarchy

Quick start
-----------
>>> from legal_text_pipeline import LegalTextPipeline, make_hsc_fetcher
>>> pipeline = LegalTextPipeline(fetcher=make_hsc_fetcher())
>>> text = pipeline.process_code('1280.15(b)(1)')
>>> print(text)

DataFrame batch processing
--------------------------
>>> import pandas as pd
>>> from legal_text_pipeline import run_hsc_pipeline
>>> df = pd.read_excel('my_codes.xlsx')
>>> result = run_hsc_pipeline(df, code_col='CFR', reference_col='TAGTEXTM')

Interactive single-code lookup
-------------------------------
>>> from legal_text_pipeline.cli import lookup_code
>>> lookup_code('1265.5(p)(1)')
"""

from .fetcher import (
    LegalTextFetcher,
    make_hsc_fetcher,
    make_generic_fetcher,
    hsc_url_builder,
    hsc_section_extractor,
    default_text_extractor,
)

from .parser import (
    expand_ranges,
    tokenize_legal_text,
    parse_section_hierarchy,
    extract_section_text,
    render_section,
)

from .normalizer import (
    extract_hsc_code,
    extract_numeric_code_only,
    is_valid_hsc_code,
    is_valid_reference_format,
    clean_for_comparison,
    strip_leading_section_number,
    strip_leading_parentheticals,
    remove_encoding_artifacts,
    extract_ranges_from_text,
    value_is_in_ranges,
    prepare_code_column,
    batch_clean_text_columns,
)

from .pipeline import (
    LegalTextPipeline,
    TextComparisonValidator,
    run_hsc_pipeline,
)

__version__ = "1.0.0"
__author__  = "Milly Ciochina"
__all__ = [
    # Fetcher
    "LegalTextFetcher", "make_hsc_fetcher", "make_generic_fetcher",
    "hsc_url_builder", "hsc_section_extractor", "default_text_extractor",
    # Parser
    "expand_ranges", "tokenize_legal_text", "parse_section_hierarchy",
    "extract_section_text", "render_section",
    # Normalizer
    "extract_hsc_code", "extract_numeric_code_only", "is_valid_hsc_code",
    "is_valid_reference_format", "clean_for_comparison",
    "strip_leading_section_number", "strip_leading_parentheticals",
    "remove_encoding_artifacts", "extract_ranges_from_text", "value_is_in_ranges",
    "prepare_code_column", "batch_clean_text_columns",
    # Pipeline
    "LegalTextPipeline", "TextComparisonValidator", "run_hsc_pipeline",
]
