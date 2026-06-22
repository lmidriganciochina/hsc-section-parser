# -*- coding: utf-8 -*-
"""
parser.py
=========
Hierarchical legal text parser.

Parses structured government regulatory text into a nested dictionary
representing the section hierarchy:

  Main section (e.g., 1280.15)
    └── Section (a), (b), ... (z)
          └── Subsection (1), (2), ...
                └── Sub-subsection (A), (B), ...
                      └── Sub-sub-subsection (i), (ii), (iii), ...

Designed for California HSC but applicable to any legal text that uses
the standard hierarchical parenthetical notation.

Author: Milly Ciochina
"""

import re
import logging
from typing import Dict, Optional, Tuple, List

import nltk
from nltk.tokenize import sent_tokenize

logger = logging.getLogger(__name__)

# Download NLTK punkt tokenizer on first use
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)


# ─── REGEX PATTERNS ───────────────────────────────────────────────────────────

# Matches the numeric main section: 1250, 1280.15, 1265.5a, etc.
MAIN_SECTION_PATTERN = re.compile(r"^(?:\d{2,7})(?:\.\d{1,4})?\.?[a-z]?")

# Matches Roman numeral sub-sub-subsections: (i), (ii), (xiv), etc.
ROMAN_NUMERAL_PATTERN = re.compile(r"^\(([ivxlc]+)\)")

# Matches range notation: (a-f), (1-7), (D-H)
RANGE_PATTERN = re.compile(r"\((\s*([a-zA-Z0-9])\s*-\s*([a-zA-Z0-9])\s*)\)")

# Matches amendment/repeal cutoff notices
CUTOFF_PATTERN = re.compile(r"\s*\(?(Added|Amended|Repealed)\s+.*?\)")


# ─── PREPROCESSING ────────────────────────────────────────────────────────────

def expand_ranges(input_string: str) -> str:
    """
    Expand range notation in a section reference string.

    Converts compact range notation to explicit enumeration:
      (a-c) → (a)(b)(c)
      (1-4) → (1)(2)(3)(4)
      (A-D) → (A)(B)(C)(D)

    Parameters
    ----------
    input_string : str
        Section reference string, e.g., '1280.15(a-c)(1-3)'

    Returns
    -------
    str
        Expanded string, e.g., '1280.15(a)(b)(c)(1)(2)(3)'

    Examples
    --------
    >>> expand_ranges('1250(a-c)')
    '1250(a)(b)(c)'
    >>> expand_ranges('1280.15(b)(1-3)')
    '1280.15(b)(1)(2)(3)'
    """
    def expand_match(match):
        start, end = match.group(2), match.group(3)
        if start.isdigit() and end.isdigit():
            return "".join(f"({i})" for i in range(int(start), int(end) + 1))
        elif start.isalpha() and end.isalpha():
            return "".join(f"({chr(i)})" for i in range(ord(start), ord(end) + 1))
        return match.group(0)

    return RANGE_PATTERN.sub(expand_match, input_string)


def tokenize_legal_text(text: str) -> List[str]:
    """
    Tokenize raw legal text into a list of logical sentences/clauses.

    Applies three passes:
    1. NLTK sentence tokenization
    2. Split sentences at colon-followed-by-parenthesis patterns
       (legal text often uses ': (a)' to introduce subsections)
    3. Group fragmented sentences with unbalanced parentheses

    Parameters
    ----------
    text : str
        Raw legal text string.

    Returns
    -------
    List[str]
        List of tokenized clauses.
    """
    sentences = sent_tokenize(text)
    sentences = _split_at_colon_parens(sentences)
    sentences = _group_unbalanced_parens(sentences)
    sentences = _split_compound_section_lines(sentences)
    sentences = _split_compound_section_lines(sentences)  # second pass for nested cases
    return sentences


def _split_at_colon_parens(sentences: List[str]) -> List[str]:
    """
    Split sentences at ': (' patterns, which in legal text signal
    the start of an enumerated list of subsections.
    """
    result = []
    for sentence in sentences:
        if re.search(r":\s*\(", sentence):
            parts = re.split(r"(:\s*)", sentence, maxsplit=1)
            if len(parts) == 3:
                result.append(parts[0].strip() + parts[1].strip())
                result.append(parts[2].strip())
            else:
                result.append(sentence)
        else:
            result.append(sentence)
    return result


def _group_unbalanced_parens(sentences: List[str]) -> List[str]:
    """
    Re-join sentences that have unclosed parentheses.
    Legal text frequently spans multiple NLTK-detected sentences
    within a single logical parenthetical clause.
    """
    grouped = []
    current = ""
    for sentence in sentences:
        current += " " + sentence
        if current.count("(") > current.count(")"):
            continue
        grouped.append(current.strip())
        current = ""
    return grouped


def _split_compound_section_lines(lines: List[str]) -> List[str]:
    """
    Split lines of the form '(a) (1) text...' into separate items.
    These occur when two section markers appear on the same line.
    """
    pattern = re.compile(r"(\(\w\))(\s+)?(\(\w\))(\s*)(.*)")
    result = []
    for line in lines:
        match = pattern.match(line)
        if match:
            result.append(match.group(1))
            second = match.group(3)
            rest   = match.group(5)
            result.append(f"{second} {rest.strip()}" if second else rest.strip())
        else:
            result.append(line)
    return result


# ─── SECTION EXTRACTION ───────────────────────────────────────────────────────

def parse_section_hierarchy(sentences: List[str]) -> Tuple[Dict, Optional[str]]:
    """
    Parse tokenized legal text into a nested section hierarchy dictionary.

    The hierarchy follows standard legal document structure:
      Main section → (a)(b)... → (1)(2)... → (A)(B)... → (i)(ii)...

    Parameters
    ----------
    sentences : List[str]
        Tokenized list of clauses from :func:`tokenize_legal_text`.

    Returns
    -------
    Tuple[Dict, str]
        - Nested dictionary representing the section structure
        - String key of the main section found

    Structure of returned dict
    --------------------------
    {
        '1280.15 Some text...': {
            'content': ['1280.15 Some text...'],
            'sections': {
                '(a)': {
                    'content': ['(a) text...'],
                    'subsections': {
                        '(1)': {
                            'content': ['(1) text...'],
                            'subsubsections': {
                                '(A)': {
                                    'content': ['(A) text...'],
                                    'subsubsubsections': {
                                        '(i)': {'content': ['(i) text...']}
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    """
    sections: Dict = {}
    main_section: Optional[str]  = None
    current_section:             Optional[str] = None
    current_subsection:          Optional[str] = None
    current_subsubsection:       Optional[str] = None
    current_subsubsubsection:    Optional[str] = None

    for raw_line in sentences:
        line = raw_line.strip()
        if not line:
            continue

        # ── Main section (numeric code) ────────────────────────────────────
        if MAIN_SECTION_PATTERN.match(line):
            main_section = line
            sections[main_section] = {"content": [], "sections": {}}
            _append(main_section, line, sections)
            current_section = current_subsection = None
            current_subsubsection = current_subsubsubsection = None
            continue

        if main_section is None:
            continue

        # ── Section level: (a), (b), ... — with special handling for (i) ──
        if line.startswith("(") and len(line) > 2 and line[1].islower() and line[2] == ")":
            candidate = line[:3]
            # (i) is ambiguous: could be section (i) or Roman numeral
            if candidate != "(i)" or current_section == "(h)":
                current_section = candidate
                sections[main_section]["sections"][current_section] = {
                    "content": [], "subsections": {}
                }
                _append(current_section, line, sections[main_section]["sections"])
                current_subsection = current_subsubsection = current_subsubsubsection = None
                continue

        # ── Subsection level: (1), (2), ... ───────────────────────────────
        if (current_section and line.startswith("(")
                and len(line) > 2 and line[1].isdigit() and line[2] == ")"):
            current_subsection = line[:3]
            sec_dict = sections[main_section]["sections"][current_section]
            sec_dict["subsections"][current_subsection] = {
                "content": [], "subsubsections": {}
            }
            _append(current_subsection, line, sec_dict["subsections"])
            current_subsubsection = current_subsubsubsection = None
            continue

        # ── Sub-subsection level: (A), (B), ... ───────────────────────────
        if (current_subsection and line.startswith("(")
                and len(line) > 2 and line[1].isupper() and line[2] == ")"):
            current_subsubsection = line[:3]
            subsec_dict = (
                sections[main_section]["sections"][current_section]
                ["subsections"][current_subsection]
            )
            subsec_dict["subsubsections"][current_subsubsection] = {
                "content": [], "subsubsubsections": {}
            }
            _append(current_subsubsection, line, subsec_dict["subsubsections"])
            current_subsubsubsection = None
            continue

        # ── Sub-sub-subsection level: (i), (ii), ... ──────────────────────
        if current_subsubsection:
            roman_match = ROMAN_NUMERAL_PATTERN.search(line)
            if roman_match:
                current_subsubsubsection = roman_match.group(0)
                subsubsec_dict = (
                    sections[main_section]["sections"][current_section]
                    ["subsections"][current_subsection]
                    ["subsubsections"][current_subsubsection]
                )
                subsubsec_dict["subsubsubsections"][current_subsubsubsection] = {
                    "content": []
                }
                _append(
                    current_subsubsubsection, line,
                    subsubsec_dict["subsubsubsections"]
                )
                continue

        # ── Append to current deepest active level ─────────────────────────
        if current_subsubsubsection:
            _append(
                current_subsubsubsection, line,
                sections[main_section]["sections"][current_section]
                ["subsections"][current_subsection]
                ["subsubsections"][current_subsubsection]
                ["subsubsubsections"]
            )
        elif current_subsubsection:
            _append(
                current_subsubsection, line,
                sections[main_section]["sections"][current_section]
                ["subsections"][current_subsection]["subsubsections"]
            )
        elif current_subsection:
            _append(
                current_subsection, line,
                sections[main_section]["sections"][current_section]["subsections"]
            )
        elif current_section:
            _append(current_section, line, sections[main_section]["sections"])
        else:
            _append(main_section, line, sections)

    return sections, main_section


def _append(key: str, line: str, container: Dict) -> None:
    """Append a line to the content list of a section in the hierarchy."""
    if key in container and "content" in container[key]:
        container[key]["content"].append(line)
    elif key in container:
        container[key]["content"] = [line]


# ─── CONTENT RENDERING ────────────────────────────────────────────────────────

def render_section(section_content: Dict, indent: int = 0) -> List[str]:
    """
    Recursively render a section hierarchy node to a flat list of text lines.

    Parameters
    ----------
    section_content : Dict
        A node from the hierarchy dictionary (as returned by parse_section_hierarchy).
    indent : int
        Current indentation level.

    Returns
    -------
    List[str]
        Indented text lines.
    """
    lines = []
    pad = "  " * indent

    for line in section_content.get("content", []):
        lines.append(pad + line)

    for _, sub in section_content.get("subsections", {}).items():
        lines.extend(render_section(sub, indent + 1))

    for _, subsub in section_content.get("subsubsections", {}).items():
        lines.extend(render_section(subsub, indent + 1))

    for _, subsubsub in section_content.get("subsubsubsections", {}).items():
        lines.extend(render_section(subsubsub, indent + 1))

    return lines


# ─── SECTION LOOKUP ───────────────────────────────────────────────────────────

def extract_section_text(
    hierarchy: Dict,
    main_section: str,
    section_ref: str,
    default: str = "",
) -> str:
    """
    Extract text from a parsed hierarchy for a given section reference.

    Parameters
    ----------
    hierarchy : Dict
        Output of parse_section_hierarchy.
    main_section : str
        The main section key in the hierarchy.
    section_ref : str
        Section reference string, e.g., '(a)(1)(A)(ii)'.
        Ranges should already be expanded via expand_ranges.
    default : str
        Value to return when a section is not found.

    Returns
    -------
    str
        Extracted text for the requested section.

    Examples
    --------
    >>> text = extract_section_text(hierarchy, main_section, '(b)(1)')
    """
    # Pattern to find groups like (a)(1)(A)(ii)
    group_pattern = re.compile(
        r"\((?=[a-z])[a-z]\)(?:\s*\((?:\d|[A-Z]|[ivxlcIVXLCDM]+)\)\s*)*"
    )
    groups = group_pattern.findall(section_ref)

    if not groups:
        # No subsection specified — return the whole section
        node = hierarchy.get(main_section)
        if node:
            return "\n".join(render_section(node))
        return default

    output_lines: List[str] = []

    for group in groups:
        parts = re.findall(r"\(([^)]+)\)", group)
        if not parts:
            continue

        content         = None
        subsec_content  = None
        subsubsec_content = None
        subsubsubsec_content = None

        for i, part in enumerate(parts):
            next_part = parts[i + 1] if i + 1 < len(parts) else None

            # ── Section (lowercase) ────────────────────────────────────────
            if re.match(r"^[a-z]$", part):
                section_key = f"({part})"
                content = (
                    hierarchy.get(main_section, {})
                    .get("sections", {})
                    .get(section_key)
                )
                if content is None:
                    output_lines.append(default)
                    continue
                if next_part and re.match(r"\d+", next_part):
                    output_lines.extend(f"  {l}" for l in content.get("content", []))
                else:
                    output_lines.extend(render_section(content))

            # ── Subsection (digit) ─────────────────────────────────────────
            elif re.match(r"\d+", part):
                subsection_key = f"({part})"
                if content is None or subsection_key not in content.get("subsections", {}):
                    output_lines.append(default)
                    continue
                subsec_content = content["subsections"][subsection_key]
                if next_part and re.match(r"[A-Z]", next_part):
                    output_lines.extend(f"  {l}" for l in subsec_content.get("content", []))
                else:
                    output_lines.extend(render_section(subsec_content))

            # ── Sub-subsection (uppercase) ─────────────────────────────────
            elif re.match(r"[A-Z]", part):
                subsubsec_key = f"({part})"
                if subsec_content is None or subsubsec_key not in subsec_content.get("subsubsections", {}):
                    output_lines.append(default)
                    continue
                subsubsec_content = subsec_content["subsubsections"][subsubsec_key]
                if next_part and re.match(r"[ivxlcIVXLCDM]+", next_part):
                    output_lines.extend(f"  {l}" for l in subsubsec_content.get("content", []))
                else:
                    output_lines.extend(render_section(subsubsec_content))

            # ── Sub-sub-subsection (Roman numeral) ────────────────────────
            elif re.match(r"[ivxlcIVXLCDM]+", part):
                subsubsubsec_key = f"({part})"
                if (subsubsec_content is None
                        or subsubsubsec_key not in subsubsec_content.get("subsubsubsections", {})):
                    output_lines.append(default)
                    continue
                subsubsubsec_content = subsubsec_content["subsubsubsections"][subsubsubsec_key]
                output_lines.extend(f"  {l}" for l in subsubsubsec_content.get("content", []))

    return "\n".join(output_lines).strip()
