"""
Purpose : Check the website text and README for the words and phrases the course
          rubric bans, and count the writing boxes still waiting to be filled.
Author  : Vijval Rallan
Date    : 2026-11-29
Inputs  : website/index.qmd, README.md (or the files given on the command line)
Outputs : A list of matches, one per line, as file:line: word, plus a count of
          the ".write" boxes left in the page source. Exits with status 1 if any
          banned word is found, so it can run in continuous integration.
Requires: Nothing.
Notes   : Matching ignores case and catches the plural and verb forms the rubric
          lists (insight/insights, delve/delves, shed/sheds light ...). URLs and
          citation keys are skipped, because a reference title cannot be changed.
          A word inside another word does not count (for example "aptitude" is
          not "apt").
Run     : uv run python scripts/07-check_prose.py
          uv run python scripts/07-check_prose.py website/index.qmd
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FILES = [ROOT / "website" / "index.qmd", ROOT / "README.md"]

# From the rubric, with the variants it lists written as regular expressions.
BANNED = [
    r"advanced",
    r"all-encompassing",
    r"apt",
    r"backdrop",
    r"beg(s|ging)? the question",
    r"bridges? (the|a) gap",
    r"comprehensive",
    r"critical",
    r"crucial",
    r"data-driven",
    r"delves?",
    r"drastic(ally)?",
    r"drives forward",
    r"elucidat(e|es|ing)",
    r"embarks?",
    r"exploration",
    r"fill (that|the|a) gap",
    r"fresh perspectives?",
    r"hidden factors?",
    r"imperative",
    r"insights? from",
    r"insights?",
    r"interrogate",
    r"intricate",
    r"intriguing",
    r"key insights",
    r"kind of",
    r"leverag(e|es|ed|ing)",
    r"meticulous(ly)?",
    r"multifaceted",
    r"novel",
    r"nuance[sd]?",
    r"offer(s|ing)? crucial insight",
    r"plummeted",
    r"profound(ly)?",
    r"rapidly",
    r"reveals?",
    r"sheds? light",
    r"shocking",
    r"soared",
    r"unparalleled",
    r"unveiling",
    r"valuable",
    r"wanna",
]
PATTERN = re.compile(r"(?<![\w-])(" + "|".join(BANNED) + r")(?![\w-])", re.IGNORECASE)
SKIP = re.compile(r"https?://\S+|@[\w:-]+|\[@[^\]]+\]")


def check(path: Path) -> list[tuple[int, str]]:
    hits = []
    for n, line in enumerate(path.read_text().splitlines(), start=1):
        for m in PATTERN.finditer(SKIP.sub(" ", line)):
            hits.append((n, m.group(0)))
    return hits


def main() -> int:
    files = [Path(a) for a in sys.argv[1:]] or DEFAULT_FILES
    total = 0
    for f in files:
        if not f.exists():
            print(f"missing: {f}")
            continue
        for n, word in check(f):
            print(f"{f.relative_to(ROOT) if f.is_relative_to(ROOT) else f}:{n}: {word}")
            total += 1
        if f.suffix == ".qmd":
            boxes = f.read_text().count("::: {.write}")
            print(f"{f.name}: {boxes} writing box(es) still to fill")
    print(f"{total} banned word(s) found")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
