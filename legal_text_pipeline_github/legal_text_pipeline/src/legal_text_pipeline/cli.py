#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cli.py
======
Command-line interface for interactive HSC section lookup.

Replaces the original interactive script with a clean CLI
that can be called from the terminal or imported as a function.

Usage (command line):
    python -m legal_text_pipeline.cli
    python -m legal_text_pipeline.cli --code "1280.15(b)(1)"
    python -m legal_text_pipeline.cli --code "1250(a-c)"

Usage (as function):
    from legal_text_pipeline.cli import lookup_code
    text = lookup_code("1280.15(b)(1)(A)(ii)")
    print(text)

Author: Milly Ciochina
"""

import argparse
import sys

from . import LegalTextPipeline, make_hsc_fetcher, is_valid_reference_format, expand_ranges


def lookup_code(code: str, verbose: bool = False) -> str:
    """
    Look up and return the text for a California HSC section code.

    Parameters
    ----------
    code : str
        HSC section reference, e.g., '1280.15(b)(1)' or '1250(a-c)'.
    verbose : bool
        If True, print intermediate processing steps.

    Returns
    -------
    str
        The extracted legal text.

    Examples
    --------
    >>> text = lookup_code('1280.15(b)(1)')
    >>> print(text)

    >>> text = lookup_code('1250(a-c)')   # range expansion
    >>> print(text)
    """
    code = code.strip()
    expanded = expand_ranges(code)

    if verbose:
        print(f"Input code:    {code}")
        print(f"Expanded code: {expanded}")

    if not is_valid_reference_format(expanded):
        print(f"Warning: '{expanded}' may not match expected format.")
        print("Expected format: numeric_code(lowercase_section)(number)(UPPERCASE)(roman_numeral)")
        print("Example: 1280.15(b)(1)(A)(ii)")

    pipeline = LegalTextPipeline(fetcher=make_hsc_fetcher())
    result = pipeline.process_code(code)
    return result


def interactive_mode():
    """Run the pipeline in interactive mode, prompting for user input."""
    print("=" * 60)
    print("California HSC Legal Text Lookup")
    print("=" * 60)
    print()
    print("Enter a California Health & Safety Code reference.")
    print("Format examples:")
    print("  Full section:       1250")
    print("  With subsection:    1280.15(b)(1)")
    print("  With ranges:        1250(a-c)")
    print("  Deep reference:     1261.4(e)(3)(B)")
    print()

    code = input("Enter code: ").strip()
    if not code:
        print("No code entered. Exiting.")
        sys.exit(0)

    print(f"\nLooking up: {code}\n")
    result = lookup_code(code, verbose=True)
    print("\nExtracted text:")
    print("-" * 40)
    print(result)
    print("-" * 40)
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Look up California Health & Safety Code section text.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m legal_text_pipeline.cli --code "1280.15(b)(1)"
  python -m legal_text_pipeline.cli --code "1250(a-c)" --verbose
  python -m legal_text_pipeline.cli  # interactive mode
        """
    )
    parser.add_argument(
        "--code", "-c",
        type=str,
        default=None,
        help="HSC code to look up, e.g., '1280.15(b)(1)'"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show intermediate processing details"
    )

    args = parser.parse_args()

    if args.code:
        result = lookup_code(args.code, verbose=args.verbose)
        print(result)
    else:
        interactive_mode()


if __name__ == "__main__":
    main()
