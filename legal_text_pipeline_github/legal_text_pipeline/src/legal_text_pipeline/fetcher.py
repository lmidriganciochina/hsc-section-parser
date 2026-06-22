# -*- coding: utf-8 -*-
"""
fetcher.py
==========
Generic web content fetcher with configurable parsing.

Supports any URL-based legal or regulatory text source.
The California HSC implementation is one example; this module
is designed to work with any structured government web content.

Author: Milly Ciochina
"""

import re
import logging
from typing import Optional, Callable

import pandas as pd
import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


# ─── DEFAULT PARSERS ──────────────────────────────────────────────────────────

def default_text_extractor(soup: BeautifulSoup) -> str:
    """Extract all visible text from a BeautifulSoup object, collapsing whitespace."""
    return " ".join(soup.get_text(separator="").split())


def hsc_section_extractor(soup: BeautifulSoup, section_code: str) -> Optional[str]:
    """
    Extract the text for a specific California Health & Safety Code section.

    Finds the section code in the page, extracts everything that follows,
    and cuts off at amendment/repeal notices.

    Parameters
    ----------
    soup : BeautifulSoup
        Parsed HTML of the HSC section page.
    section_code : str
        The section number (e.g., '1250', '1280.15').

    Returns
    -------
    str or None
        Cleaned section text, or None if the pattern is not found.
    """
    text = " ".join(soup.get_text(separator="").split())
    start_pattern = rf"(\s*\)\s*({re.escape(section_code)})\s*)(.*)"
    match = re.search(start_pattern, text, re.MULTILINE)

    if not match:
        logger.debug(f"Section pattern not found for code: {section_code}")
        return None

    relevant_text = f"{match.group(2).strip()} {match.group(3).strip()}"
    cutoff_pattern = r"\s*\(?(Added|Amended|Repealed)\s+.*?\)"
    cutoff_match = re.search(cutoff_pattern, relevant_text)

    if cutoff_match:
        relevant_text = relevant_text[: cutoff_match.start()].strip()

    return relevant_text


# ─── URL BUILDERS ─────────────────────────────────────────────────────────────

def hsc_url_builder(section_code: str) -> str:
    """Build the URL for a California Health & Safety Code section."""
    base = "https://leginfo.legislature.ca.gov/faces/codes_displaySection.xhtml"
    return f"{base}?lawCode=HSC&sectionNum={section_code}"


def cfr_url_builder(title: str, part: str, section: str) -> str:
    """
    Build a URL for a Code of Federal Regulations section.
    Example: cfr_url_builder('42', '483', '10') →
             https://www.ecfr.gov/current/title-42/part-483/section-483.10
    """
    return f"https://www.ecfr.gov/current/title-{title}/part-{part}/section-{part}.{section}"


# ─── CORE FETCHER ─────────────────────────────────────────────────────────────

class LegalTextFetcher:
    """
    Fetches and parses legal/regulatory text from government websites.

    Designed to be source-agnostic: configure with a URL builder and
    a text extractor to work with any structured government web content.

    Parameters
    ----------
    url_builder : Callable
        Function that takes a code/identifier and returns a URL string.
    text_extractor : Callable
        Function that takes (BeautifulSoup, code) and returns extracted text.
    timeout : int
        Request timeout in seconds (default: 15).
    retry_count : int
        Number of retries on failure (default: 2).

    Examples
    --------
    >>> fetcher = LegalTextFetcher(
    ...     url_builder=hsc_url_builder,
    ...     text_extractor=hsc_section_extractor
    ... )
    >>> text = fetcher.fetch("1250")
    """

    def __init__(
        self,
        url_builder: Callable,
        text_extractor: Callable,
        timeout: int = 15,
        retry_count: int = 2,
    ):
        self.url_builder = url_builder
        self.text_extractor = text_extractor
        self.timeout = timeout
        self.retry_count = retry_count

    def fetch(self, code: str) -> Optional[str]:
        """
        Fetch and extract text for a given legal code/identifier.

        Parameters
        ----------
        code : str
            The section code or identifier to fetch.

        Returns
        -------
        str or None
            Extracted text, or None if unavailable.
        """
        if pd.isna(code) or not str(code).strip():
            return None

        url = self.url_builder(str(code).strip())
        logger.debug(f"Fetching: {url}")

        for attempt in range(self.retry_count + 1):
            try:
                response = requests.get(url, timeout=self.timeout)
                if response.status_code == 200:
                    soup = BeautifulSoup(response.text, "html.parser")
                    return self.text_extractor(soup, code)
                else:
                    logger.warning(
                        f"HTTP {response.status_code} for {url} "
                        f"(attempt {attempt + 1}/{self.retry_count + 1})"
                    )
            except requests.exceptions.Timeout:
                logger.warning(f"Timeout fetching {url} (attempt {attempt + 1})")
            except Exception as e:
                logger.error(f"Error fetching {url}: {e}")
                break

        return None

    def fetch_batch(
        self,
        codes: list,
        delay_seconds: float = 1.0,
        progress: bool = True,
    ) -> list:
        """
        Fetch text for a list of codes, with rate limiting.

        Parameters
        ----------
        codes : list
            List of code strings to fetch.
        delay_seconds : float
            Delay between requests to avoid overloading the server.
        progress : bool
            Whether to log progress.

        Returns
        -------
        list
            List of extracted texts, same length as input codes.
        """
        import time

        results = []
        total = len(codes)

        for i, code in enumerate(codes):
            if progress and i % 10 == 0:
                logger.info(f"Fetching {i}/{total} codes...")
            result = self.fetch(code)
            results.append(result)
            if i < total - 1:
                time.sleep(delay_seconds)

        logger.info(f"Fetched {total} codes. "
                    f"Success: {sum(r is not None for r in results)}, "
                    f"Failed: {sum(r is None for r in results)}")
        return results


# ─── CONVENIENCE FACTORY ──────────────────────────────────────────────────────

def make_hsc_fetcher(**kwargs) -> LegalTextFetcher:
    """
    Create a fetcher pre-configured for California Health & Safety Code.

    Usage
    -----
    >>> fetcher = make_hsc_fetcher()
    >>> text = fetcher.fetch("1250")
    """
    return LegalTextFetcher(
        url_builder=hsc_url_builder,
        text_extractor=hsc_section_extractor,
        **kwargs,
    )


def make_generic_fetcher(base_url_template: str, **kwargs) -> LegalTextFetcher:
    """
    Create a fetcher for any URL-based source using a template.

    Parameters
    ----------
    base_url_template : str
        URL with '{code}' placeholder, e.g.:
        'https://example.gov/section?num={code}'

    Usage
    -----
    >>> fetcher = make_generic_fetcher('https://example.gov/section?num={code}')
    >>> text = fetcher.fetch("1234.5")
    """
    def url_builder(code: str) -> str:
        return base_url_template.format(code=code)

    def text_extractor(soup: BeautifulSoup, code: str) -> str:
        return default_text_extractor(soup)

    return LegalTextFetcher(
        url_builder=url_builder,
        text_extractor=text_extractor,
        **kwargs,
    )
