"""Atom specs: a small language for naming part of a structure, residue-level.

    /A            chain A (every residue in it: polymer, ions, waters)
    /A:10-15      residues 10 to 15 of chain A (insertion codes inside the range included)
    :10-15,20     those residues in any chain          :12   residue 12 without an insertion code
    :12A          residue 12, insertion code A         :ASP  every aspartate         /B:ALA,GLY
    protein  nucleic  ligand  water  ions  all  sel  none
    A & B   A | B   ~A   ( ... )         `&` binds tighter than `|`, `~` tighter than both

This is the notation ChimeraX users type and the one Knot can write, so a command line and a language model
reach the same code. It is pure: `parse` needs no structure, and `resolve` reads residue identities (chain,
number, insertion code, name, role) from the workspace payload. It never parses the residue *ids* the
payload also carries (see the skill: identity is read from fields, not from strings).

Residue-level on purpose. `@CA`-style atom specs are refused with a sentence that says so, rather than
being half-supported: a spec that silently widened an atom to its residue would be a wrong answer.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


class SpecError(ValueError):
    """The text is not a valid spec. The message is written for the person who typed it."""


# ------------------------------------------------------------------- syntax tree

@dataclass(frozen=True)
class Chain:
    names: tuple[str, ...]


@dataclass(frozen=True)
class Numbers:
    #: (start, start_icode, end, end_icode) ; a single number has start == end and `exact` True
    items: tuple[tuple[int, str, int, str, bool], ...]
    chains: tuple[str, ...] = ()


@dataclass(frozen=True)
class Names:
    names: tuple[str, ...]
    chains: tuple[str, ...] = ()


@dataclass(frozen=True)
class Keyword:
    word: str


@dataclass(frozen=True)
class Not:
    item: object


@dataclass(frozen=True)
class And:
    items: tuple


@dataclass(frozen=True)
class Or:
    items: tuple


KEYWORDS = {
    "protein": "protein", "nucleic": "nucleic", "dna": "nucleic", "rna": "nucleic",
    "ligand": "ligand", "ligands": "ligand", "water": "water", "waters": "water", "solvent": "water",
    "ion": "ions", "ions": "ions", "all": "all", "sel": "sel", "selected": "sel", "selection": "sel",
    "none": "none",
}

_NUMBER = re.compile(r"^(-?\d+)([A-Za-z]?)(?:-(-?\d+)([A-Za-z]?))?$")
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9]{0,4}$")
_CHAIN = re.compile(r"^[A-Za-z0-9_\-]+$")
_WORD = re.compile(r"[^\s()&|~]+")


def _tokens(text: str) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(text):
        c = text[i]
        if c.isspace():
            i += 1
        elif c in "()&|~":
            out.append(c)
            i += 1
        else:
            m = _WORD.match(text, i)
            assert m
            out.append(m.group())
            i = m.end()
    return out


def _residue_part(part: str, chains: tuple[str, ...], whole: str):
    if part == "":
        raise SpecError(f"{whole!r}: nothing after ':' — give residue numbers (10-15) or names (ASP)")
    numbers: list[tuple[int, str, int, str, bool]] = []
    names: list[str] = []
    for token in part.split(","):
        if token == "":
            raise SpecError(f"{whole!r}: an empty item between commas")
        if token[0].isalpha():
            if not _NAME.match(token):
                raise SpecError(f"{whole!r}: {token!r} is not a residue name")
            names.append(token.upper())
            continue
        m = _NUMBER.match(token)
        if not m:
            raise SpecError(f"{whole!r}: {token!r} is not a residue number or range (examples: 12, 12A, 10-15)")
        a, ia, b, ib = m.group(1), m.group(2).upper(), m.group(3), (m.group(4) or "").upper()
        if b is None:
            numbers.append((int(a), ia, int(a), ia, True))
        else:
            lo, hi = int(a), int(b)
            if hi < lo:
                raise SpecError(f"{whole!r}: the range {token!r} runs backwards (write {b}-{a})")
            numbers.append((lo, ia, hi, ib, False))
    if numbers and names:
        raise SpecError(f"{whole!r}: mix numbers and names with '&' (for example :10-15 & :ASP), not in one list")
    if names:
        return Names(tuple(names), chains)
    return Numbers(tuple(numbers), chains)


def _term(word: str):
    low = word.lower()
    if low in KEYWORDS:
        return Keyword(KEYWORDS[low])
    if word.startswith("@") or "@" in word:
        raise SpecError(f"{word!r}: atom-level specs (@CA) are not supported; specs name whole residues "
                        "(/A:10-15, :ASP, protein, ions)")
    if word[0] in "/:":
        chains: tuple[str, ...] = ()
        rest = word
        if word[0] == "/":
            head, sep, tail = word[1:].partition(":")
            if head == "":
                raise SpecError(f"{word!r}: nothing after '/' — give a chain id (/A)")
            names = tuple(head.split(","))
            for n in names:
                if not _CHAIN.match(n):
                    raise SpecError(f"{word!r}: {n!r} is not a chain id")
            chains = names
            if not sep:
                return Chain(chains)
            rest = ":" + tail
        return _residue_part(rest[1:], chains, word)
    raise SpecError(f"{word!r} is not part of a spec. Use /A, :10-15, :ASP, protein, ligand, water, ions, all, sel, none "
                    "(combine with & | ~ and parentheses)")


class _Parser:
    def __init__(self, text: str) -> None:
        self.text = text
        self.tokens = _tokens(text)
        self.at = 0

    def peek(self):
        return self.tokens[self.at] if self.at < len(self.tokens) else None

    def take(self):
        token = self.peek()
        self.at += 1
        return token

    def parse(self):
        if not self.tokens:
            raise SpecError("the spec is empty — name something, for example /A:10-15 or protein")
        node = self.or_()
        if self.peek() is not None:
            raise SpecError(f"unexpected {self.peek()!r} in {self.text.strip()!r}; join parts with & or |")
        return node

    def or_(self):
        items = [self.and_()]
        while self.peek() == "|":
            self.take()
            items.append(self.and_())
        return items[0] if len(items) == 1 else Or(tuple(items))

    def and_(self):
        items = [self.not_()]
        while self.peek() == "&":
            self.take()
            items.append(self.not_())
        return items[0] if len(items) == 1 else And(tuple(items))

    def not_(self):
        if self.peek() == "~":
            self.take()
            return Not(self.not_())
        return self.atom()

    def atom(self):
        token = self.take()
        if token is None:
            raise SpecError(f"the spec {self.text.strip()!r} ends where something was expected after &, | or ~")
        if token == "(":
            node = self.or_()
            if self.take() != ")":
                raise SpecError(f"missing ')' in {self.text.strip()!r}")
            return node
        if token in (")", "&", "|"):
            raise SpecError(f"unexpected {token!r} in {self.text.strip()!r}; a name was expected there")
        return _term(token)


def parse(text: str):
    """Parse a spec. Needs no structure; raises `SpecError` with a sentence for a person."""
    if not isinstance(text, str):
        raise SpecError("a spec is text")
    return _Parser(text).parse()


# ---------------------------------------------------------------------- resolving

@dataclass
class Resolved:
    atoms: list[int] = field(default_factory=list)
    residue_ids: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _in_range(entry, lo: int, lo_icode: str, hi: int, hi_icode: str, exact: bool) -> bool:
    n, icode = entry.resseq, (entry.icode or "").upper()
    if exact:
        return n == lo and icode == lo_icode
    return lo <= n <= hi


def resolve(spec, service) -> Resolved:
    """Which residues (and their atoms) a spec means in this structure, with a warning for every part that matched nothing."""
    node = parse(spec) if isinstance(spec, str) else spec
    entries = service.payload.residues
    chains_present = sorted({e.chain for e in entries})
    warnings: list[str] = []
    everything = frozenset(range(len(entries)))

    def of_chains(names: tuple[str, ...]) -> frozenset[int]:
        missing = [n for n in names if n not in chains_present]
        for n in missing:
            warnings.append(f"no chain {n} (chains here: {', '.join(chains_present) or 'none'})")
        wanted = set(names)
        return frozenset(i for i, e in enumerate(entries) if e.chain in wanted)

    def walk(n) -> frozenset[int]:
        if isinstance(n, Chain):
            return of_chains(n.names)
        if isinstance(n, Keyword):
            word = n.word
            if word == "all":
                return everything
            if word == "none":
                return frozenset()
            if word == "sel":
                chosen = set(service.selection.residue_ids)
                return frozenset(i for i, e in enumerate(entries) if e.id in chosen)
            if word == "protein":
                return frozenset(i for i, e in enumerate(entries) if e.role == "amino_acid")
            if word == "nucleic":
                return frozenset(i for i, e in enumerate(entries) if e.role == "nucleic_acid")
            if word == "water":
                return frozenset(i for i, e in enumerate(entries) if e.role == "water")
            if word == "ions":
                return frozenset(i for i, e in enumerate(entries) if e.role == "ion")
            if word == "ligand":
                return frozenset(i for i, e in enumerate(entries)
                                 if e.role in ("ligand", "modified", "unknown") and not e.is_polymer)
            raise SpecError(f"unknown keyword {word!r}")
        if isinstance(n, (Numbers, Names)):
            pool = of_chains(n.chains) if n.chains else everything
            if isinstance(n, Names):
                hit: set[int] = set()
                for name in n.names:
                    found = {i for i in pool if entries[i].name.upper() == name}
                    if not found:
                        warnings.append(f"no residue named {name}" + (f" in chain {','.join(n.chains)}" if n.chains else ""))
                    hit |= found
                return frozenset(hit)
            hit = set()
            for lo, lo_i, hi, hi_i, exact in n.items:
                found = {i for i in pool if _in_range(entries[i], lo, lo_i, hi, hi_i, exact)}
                if not found:
                    label = f"{lo}{lo_i}" if exact else f"{lo}-{hi}"
                    warnings.append(f"residue {label} not found" + (f" in chain {','.join(n.chains)}" if n.chains else ""))
                hit |= found
            return frozenset(hit)
        if isinstance(n, Not):
            return everything - walk(n.item)
        if isinstance(n, And):
            out = walk(n.items[0])
            for item in n.items[1:]:
                out = out & walk(item)
            return out
        if isinstance(n, Or):
            out = frozenset()
            for item in n.items:
                out = out | walk(item)
            return out
        raise SpecError(f"cannot resolve {n!r}")

    chosen = sorted(walk(node))
    atoms: list[int] = []
    for i in chosen:
        atoms.extend(range(entries[i].atom_start, entries[i].atom_end))
    return Resolved(atoms=atoms, residue_ids=[entries[i].id for i in chosen], warnings=list(dict.fromkeys(warnings)))
