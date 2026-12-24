"""Check that pointers such as "notebook 3, Part B, G2" lead to a real heading.

For maintainers only: participants do not need to run this. It reads the
notebooks, the Markdown files, the modules, the tests and the tools, and checks:

1. every "section 3", "sections 1 to 4", "G2" and "exercise 5". The pointer is taken
   to mean the notebook named before it in the same sentence ("notebook 2, section 2
   and Part B, G3") or straight after it ("section 3 of notebook 5"). With no notebook
   named, it means the notebook it is in, or, if there is no such heading there, the
   last notebook named earlier in the same cell. The cards in ai_session/ belong to
   the AI session's notebook;
2. "notebook N" on its own: there must be a notebook with that number;
3. file names such as `2_binomial_model.ipynb`, and links to files in Markdown text.

Pointers to another day are listed at the end and not checked, because their targets
are in other repositories; only the names of Day 3's notebooks are compared with a
list. CONTENT_REVIEW.md is left out: it quotes the old notebooks. So is the README's
section on old names. Run it from anywhere, with no extra library:

    python3 tools/check_pointers.py
"""

import json
import re
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parent.parent
THIS_DAY = "6"
RENAMED = "## Renamed in the six-day refit"
DAY_3_NOTEBOOKS = {
    "1_rates_discount_factors_and_forwards", "2_classes_and_objects", "3_inheritance_bills_and_bonds",
    "4_the_zero_curve_class", "5_bootstrapping_a_zero_curve", "6_duration_and_dv01",
}
LABEL = r"G?\d+\b(?! ?(?:minutes|%|for the))"
LIST = rf"{LABEL}(?:(?:, | and | to |, and ){LABEL})*"
TOKEN = re.compile(
    r"(?P<stop>[.;:!?][*)\"]*\s|\n\s*\n|\n\s*[-|#\d]|\|)"
    r"|\bDay (?P<day>\d)"
    r"|\b(?P<here>[Tt]his notebook)\b"
    r"|\b[Nn]otebooks? (?P<notebook>\d)\b"
    rf"|\b(?P<kind>[Ss]ection|[Ee]xercise)s? (?P<labels>{LIST})(?: of notebook (?P<of>\d))?"
    r"|\b(?P<bare>G\d+)\b"
)
SEVERAL = re.compile(r"\b[Nn]otebooks (\d(?:(?:, | and | to |, and )\d)+)")
FILE_NAME = re.compile(r"\b(\d_[a-z][a-z0-9_]+[a-z0-9])(\.ipynb)?\b")
LINK = re.compile(r"\]\((?!https?:|#|mailto:)([^)#\s]+)")


def read_cells(path):
    """Return a list of (place, text, is_markdown) for one file."""
    if path.suffix != ".ipynb":
        text = path.read_text(encoding="utf-8")
        if path.name == "README.md":
            text = re.sub(rf"(?s){RENAMED}.*?(?=\n## |\Z)", "", text)
        return [("", text, path.suffix == ".md")]
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    return [
        (f" cell {position}", "".join(cell["source"]), cell["cell_type"] == "markdown")
        for position, cell in enumerate(cells)
    ]


def headings(path):
    """Return the section labels and the exercise labels of one notebook."""
    text = "\n".join(text for _, text, is_markdown in read_cells(path) if is_markdown)
    sections = set(re.findall(r"^## (G?\d+)\. ", text, flags=re.MULTILINE))
    exercises = set(re.findall(r"^### Exercise (\d+)", text, flags=re.MULTILINE))
    return {"section": sections, "exercise": exercises}


def expand(labels):
    """Turn "1 to 3" into ["1", "2", "3"] and "5 and G2" into ["5", "G2"]."""
    wanted = re.findall(r"G?\d+", labels)
    for start, end in re.findall(r"(G?\d+) to (G?\d+)", labels):
        prefix = "G" if start.startswith("G") else ""
        numbers = range(int(start.lstrip("G")), int(end.lstrip("G")) + 1)
        wanted += [f"{prefix}{number}" for number in numbers]
    return sorted(set(wanted))


def pointers(text, home):
    """Yield (notebook, last named, kind, label, quoted text) for each pointer in a text.

    notebook is a number as text, home for the notebook the text is in, or None
    when the pointer belongs to another day. last named is the latest notebook
    number before the pointer, or None.
    """
    target, last_named = home, None
    for match in TOKEN.finditer(text):
        quoted = match.group().strip()
        if match["stop"] is not None:
            target = home
        elif match["day"]:
            target = home if match["day"] == THIS_DAY else None
        elif match["here"]:
            target = home
        elif match["notebook"]:
            if target is not None:
                target = last_named = match["notebook"]
                yield target, None, "notebook", target, quoted
        elif match["bare"]:
            yield target, last_named, "section", match["bare"], quoted
        else:
            for label in expand(match["labels"]):
                yield match["of"] or target, last_named, match["kind"].lower(), label, quoted


def main():
    """Print every pointer that does not resolve and return how many there are."""
    numbered = {path.name[0]: path for path in REPOSITORY.glob("[0-9]_*.ipynb")}
    known = {number: headings(path) for number, path in numbered.items()}
    known_names = {path.stem for path in numbered.values()}
    ai_notebook = next(REPOSITORY.glob("ai_session/*.ipynb"))
    files = sorted(numbered.values()) + [ai_notebook]
    for pattern in ("*.md", "*.py", "data/*.md", "tests/*.py", "tools/*.py", "ai_session/*.md",
                    "ai_session/*/*.md", "ai_session/*/*.py", ".github/*.md"):
        files += sorted(REPOSITORY.glob(pattern))
    checked, broken, other_days = 0, [], []

    for path in files:
        if path.name in ("CONTENT_REVIEW.md", "check_pointers.py"):
            continue
        name = path.relative_to(REPOSITORY)
        is_notebook = path.suffix == ".ipynb"
        if is_notebook:
            known["home"] = headings(path)
        elif "ai_session" in path.parts:
            known["home"] = headings(ai_notebook)
        else:
            known["home"] = {}
        for place, text, is_markdown in read_cells(path):
            for notebook, last_named, kind, label, quoted in pointers(text, "home"):
                if notebook is None:
                    other_days.append(f"{name}{place}: {quoted}")
                    continue
                checked += 1
                if kind == "notebook":
                    found = notebook in known
                else:
                    found = label in known.get(notebook, {}).get(kind, ())
                if not found and notebook == "home":
                    found = label in known.get(last_named, {}).get(kind, ())
                if not found:
                    broken.append(f"{name}{place}: {quoted} ({label}, read as notebook {notebook})")
            for numbers in SEVERAL.findall(text):
                for number in expand(numbers):
                    checked += 1
                    if number not in known:
                        broken.append(f"{name}{place}: notebooks {numbers} ({number})")
            for stem, _ in FILE_NAME.findall(text):
                checked += 1
                if stem not in known_names and stem not in DAY_3_NOTEBOOKS:
                    broken.append(f"{name}{place}: file {stem}")
            if is_markdown:
                for target in LINK.findall(text):
                    checked += 1
                    if not (path.parent / target).exists():
                        broken.append(f"{name}{place}: link to {target}")

    print("Section and exercise numbers of other days (not checked):")
    for line in other_days:
        print(f"  {line}")
    print(f"\n{checked} pointers checked, {len(broken)} to look at:")
    for line in broken:
        print(f"  {line}")
    return len(broken)


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
