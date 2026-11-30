"""No production decision may depend on the name of anything in the fixtures.

TITAN prepares and simulates molecular systems. It is not a tool for the
systems it happened to be developed against, and the difference is only visible
in code: a rule keyed on a residue name works perfectly on the structure it was
written for and silently does the wrong thing on the next one.

The concrete case this guards against was real. `ligands/strategy.py` held a set
of two dozen residue names that were held back from automatic parameterisation,
and everything else went automatically. Both halves were wrong in the same way.
A structure whose depositor named that molecule differently went through
automatically; a molecule genuinely unsuitable for AM1-BCC went through because
nobody had added its name. The property that mattered — the formal charge and
whether the bond orders were known — was never consulted.

**Prose is not a rule.** These names appear all over the project's comments and
docstrings, describing the measured cases that motivated the code: "the four ADP
and four PEP of the PfPK2 system came out of the imaging partition as
`unknown_nonpolymer`". That documentation is *why* the code is shaped as it is
and deleting it would make the code look arbitrary. So this test strips comments
and docstrings first and scans only what executes.

**A library the installation ships is not hardcoding.** `atomic_ions.lib`
defines 67 units and `amino19.lib` defines 28; those files are read at runtime,
they are versioned by the installation, and a match against them is confirmed by
chemistry before it counts. What is forbidden is a literal set in this
repository that decides a scientific route.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend" / "src" / "titan"

#: Names taken from this project's own fixtures and development systems. A
#: string literal equal to one of these, in executing code, is the failure.
#:
#: Deliberately includes the *general* cofactor names too. They are not special
#: — that is the point. A rule that names ATP is a rule that does not know what
#: to do with the next nucleotide.
FIXTURE_NAMES: frozenset[str] = frozenset({
    "PfPK2", "pfpk2", "PFPK2",
    "ADP", "ATP", "AMP", "GTP", "GDP", "GMP",
    "PEP", "NAD", "NAP", "NDP", "FAD", "FMN", "HEM", "HEME",
    "COA", "SAM", "SAH", "UDP", "UTP", "CTP", "TTP", "PPI",
    "PO4", "2PG", "3PG", "13P", "F6P", "FBP", "G6P",
    "tetramer", "tetralocal",
})

#: Modules where a residue-name literal is legitimate, with the reason.
#:
#: Each entry is a claim that the names in that file are a *vocabulary*, not a
#: decision: a canonical set the file exists to define, or a translation table
#: between two vocabularies. Adding a file here requires saying which.
ALLOWED: dict[str, str] = {
    # The canonical residue sets themselves. Defining what counts as water or a
    # standard amino acid is exactly what these files are for, and they contain
    # no fixture-specific names — the assertion below proves that.
    "structure/snapshot.py": "defines the canonical water and polymer sets",
    "protocol/selection.py": "defines the canonical polymer and ion sets",
    "trajectory/entities.py": "defines the canonical sets for imaging",
    "ligands/mapping.py": "defines the canonical water names",
}


def python_sources() -> list[Path]:
    return sorted(
        path for path in BACKEND.rglob("*.py") if "__pycache__" not in path.parts
    )


def executing_source(path: Path) -> str:
    """The file with every docstring and comment removed.

    Comments go by regex over the raw text; docstrings go by walking the AST and
    blanking the string expressions that are the first statement of a module,
    class or function. What is left is what runs.
    """
    text = path.read_text()
    tree = ast.parse(text)
    docstring_lines: set[int] = set()

    for node in ast.walk(tree):
        if not isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            continue
        body = getattr(node, "body", [])
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            first = body[0]
            docstring_lines.update(
                range(first.lineno, (first.end_lineno or first.lineno) + 1)
            )

    kept = [
        line
        for number, line in enumerate(text.splitlines(), start=1)
        if number not in docstring_lines
    ]
    without_comments = re.sub(r"#[^\n]*", "", "\n".join(kept))
    return without_comments


def string_literals(source: str) -> list[str]:
    """Every string constant in the code, wherever it appears.

    Walks the AST rather than matching quotes, so an f-string's literal parts
    and a name inside a set or a dict key are all found.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:  # pragma: no cover - the blanking preserves syntax
        return []
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            found.append(node.value)
    return found


# ------------------------------------------------------------------- tests


def test_no_production_code_names_a_fixture_component():
    """The headline rule, over every backend module."""
    offences: list[str] = []

    for path in python_sources():
        relative = str(path.relative_to(BACKEND))
        if relative in ALLOWED:
            continue
        source = executing_source(path)
        for literal in string_literals(source):
            # Whole-token match. `"PEPTIDE"` is not `"PEP"`, and a message that
            # happens to contain the letters is not a decision.
            for token in re.findall(r"[A-Za-z0-9]+", literal):
                if token in FIXTURE_NAMES:
                    offences.append(f"{relative}: string literal {literal!r}")
                    break

    assert not offences, (
        "production code contains fixture-specific names in executing code:\n  "
        + "\n  ".join(sorted(set(offences)))
        + "\n\nDecisions must depend on chemistry — elements, connectivity, bond "
        "orders, formal charge, covalent attachment — not on what a depositor "
        "called a residue."
    )


def test_the_allowed_files_hold_vocabularies_not_fixture_names():
    """The exemptions are for canonical sets, and canonical sets are general.

    An exemption that let a fixture name through would be the hole this whole
    test is for, so the allowed files are checked against the same list.
    """
    for relative, reason in ALLOWED.items():
        path = BACKEND / relative
        assert path.is_file(), f"{relative} is exempted and does not exist"
        assert reason, f"{relative} is exempted with no reason"
        source = executing_source(path)
        for literal in string_literals(source):
            for token in re.findall(r"[A-Za-z0-9]+", literal):
                assert token not in FIXTURE_NAMES, (
                    f"{relative} is exempted as {reason!r} and contains the "
                    f"fixture name {token!r}. An exemption is for a canonical "
                    "vocabulary, not for a specific system."
                )


def test_the_parameterize_package_reads_no_residue_names_at_all():
    """The new module is held to the stricter rule.

    Not "no fixture names" but "no residue-name comparison". The whole package
    decides from chemistry, and the one place a name is used — looking up a
    library candidate, which identity then confirms — goes through
    `LibraryIndex.candidate`.
    """
    package = BACKEND / "parameterize"
    banned = re.compile(
        r"\.name\s*(==|!=|in\s|not\s+in\s)"          # residue.name == "..."
        r"|residue_name\s*(==|!=)"
        r"|resname\s*(==|!=)",
        re.IGNORECASE,
    )
    for path in sorted(package.rglob("*.py")):
        source = executing_source(path)
        match = banned.search(source)
        assert match is None, (
            f"{path.name} compares a name: {match.group(0)!r}. "
            "Route and category decisions come from the graph."
        )


def test_the_router_decides_from_chemistry_not_from_a_list():
    """No literal set of molecule names may exist in the router.

    A set of names is the shape the old defect had: `CURATION_PREFERRED` was 26
    strings, and the route a molecule took depended on whether it was in them.
    """
    source = executing_source(BACKEND / "parameterize" / "router.py")
    tree = ast.parse(source)

    for node in ast.walk(tree):
        if isinstance(node, (ast.Set, ast.List, ast.Tuple)):
            strings = [
                e.value for e in node.elts
                if isinstance(e, ast.Constant) and isinstance(e.value, str)
            ]
            # A collection of short upper-case tokens is a residue-name list.
            residue_shaped = [
                s for s in strings
                if 1 <= len(s) <= 4 and s.isupper() and s.isalnum()
            ]
            assert len(residue_shaped) < 3, (
                f"router.py contains a literal collection of residue-shaped names: "
                f"{residue_shaped}. Routes are chosen from chemistry."
            )


def test_the_old_curated_name_set_is_gone():
    """The specific defect, asserted by absence.

    Kept as its own test with its own name so that if anyone reintroduces the
    idea, the failure says what it was.
    """
    strategy = (BACKEND / "ligands" / "strategy.py").read_text()
    assert "CURATION_PREFERRED" not in strategy, (
        "the curated residue-name set is back. What made it wrong was not the "
        "specific names: it was that a molecule's route depended on whether "
        "somebody had listed it. The charge and the bond orders decide, in "
        "parameterize/router.py."
    )
    # And the module says where the decision went, so the next reader does not
    # conclude the check was simply dropped.
    assert "parameterize/router.py" in strategy


def test_fixture_names_are_still_allowed_in_prose():
    """Documentation of the real measured cases must survive.

    This test exists so nobody satisfies the rule above by deleting the comments
    that explain why the code is shaped as it is. Those comments are the
    project's record of what actually went wrong.
    """
    components = (BACKEND / "structure" / "components.py").read_text()
    assert "PfPK2" in components, (
        "the explanation of why component roles travel rather than being "
        "re-inferred has been deleted"
    )
    # And it is prose, not code: the executing source has none of it.
    assert "PfPK2" not in executing_source(BACKEND / "structure" / "components.py")


@pytest.mark.parametrize(
    "module",
    ["categories.py", "router.py", "identity.py", "inventory.py", "graph.py"],
)
def test_every_parameterize_module_is_importable_without_toolkit(module):
    """The decision layer must not need a tool to think.

    Classification and routing happen before anything runs, and the interface
    shows them before the user confirms. A module that needed MD toolkit to import
    would make the whole survey unavailable on a machine without it.
    """
    import importlib

    importlib.import_module(f"titan.parameterize.{module[:-3]}")
