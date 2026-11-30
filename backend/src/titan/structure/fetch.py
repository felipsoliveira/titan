"""Bounded RCSB (and AlphaFold DB) downloads with immutable bytes and atomic cache publication.

RCSB: the deposited asymmetric unit by default, or a biological assembly (`assembly=N`) — what the molecule
is in life (a capsid, a tetramer) as opposed to what sat in the crystal's repeating box.
AlphaFold DB: a UniProt accession gives the model's mmCIF, recorded as a *prediction*
(`coordinate_set == "predicted_model"`), never as an observation.
No conversion, atom repair, protonation, or parameter assignment occurs here.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

MAX_DOWNLOAD_BYTES = 32 * 1024 * 1024
SOCKET_TIMEOUT_SECONDS = 15
DOWNLOAD_DEADLINE_SECONDS = 45


class InvalidPdbId(ValueError):
    """The supplied identifier is not a supported legacy PDB accession."""


class StructureFetchError(ValueError):
    """RCSB retrieval or local cache integrity failed."""


class InvalidFetchedStructure(StructureFetchError):
    """The reply is not an identified mmCIF with finite atom coordinates."""


class FetchTooLarge(StructureFetchError):
    """The reply exceeds the configured byte limit."""


class FetchTimeout(StructureFetchError):
    """The socket or download deadline expired."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise StructureFetchError("RCSB redirected the download; refusing a different URL")


def urlopen(request, timeout):
    """Fixed HTTPS endpoint; do not follow redirects to arbitrary hosts."""
    return build_opener(_NoRedirect).open(request, timeout=timeout)


@dataclass(frozen=True)
class FetchedStructure:
    path: Path
    provenance: dict
    cache_hit: bool


def default_cache_root() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "titan" / "rcsb"


def validate_pdb_id(pdb_id: str) -> str:
    if not isinstance(pdb_id, str) or not re.fullmatch(r"[1-9][A-Za-z0-9]{3}", pdb_id):
        raise InvalidPdbId("PDB identifier must be four ASCII characters, starting with 1–9 (e.g. 1crn)")
    return pdb_id.upper()


#: RCSB's generated assembly files are labelled with this placeholder instead of the entry id.
ASSEMBLY_PLACEHOLDER_ID = "XXXX"
MAX_ASSEMBLY_NUMBER = 999


def validate_assembly(assembly: object) -> int | None:
    if assembly is None:
        return None
    if isinstance(assembly, bool) or not isinstance(assembly, int) or not 1 <= assembly <= MAX_ASSEMBLY_NUMBER:
        raise ValueError(f"assembly must be a whole number from 1 to {MAX_ASSEMBLY_NUMBER} (got {assembly!r})")
    return assembly


def _validate_structure(path: Path, pdb_id: str, *, assembly: bool = False) -> None:
    import gemmi

    try:
        document = gemmi.cif.read_file(str(path))
        block = document.sole_block()
        entry_id = block.find_value("_entry.id")
        accepted = {pdb_id, ASSEMBLY_PLACEHOLDER_ID} if assembly else {pdb_id}
        if not entry_id or gemmi.cif.as_string(entry_id).upper() not in accepted:
            raise InvalidFetchedStructure("mmCIF entry identifier does not match requested PDB identifier")
        structure = gemmi.make_structure_from_block(block)
        count = 0
        for model in structure:
            for chain in model:
                for residue in chain:
                    for atom in residue:
                        count += 1
                        if not all(math.isfinite(v) for v in (atom.pos.x, atom.pos.y, atom.pos.z)):
                            raise InvalidFetchedStructure("mmCIF contains non-finite atom coordinates")
        if not count:
            raise InvalidFetchedStructure("mmCIF contains no atom coordinates")
    except InvalidFetchedStructure:
        raise
    except Exception as exc:
        raise InvalidFetchedStructure(f"Invalid mmCIF structure: {exc}") from exc


def _cached(target: Path, pdb_id: str, url: str, assembly: int | None = None) -> FetchedStructure:
    stem = pdb_id if assembly is None else f"{pdb_id}-assembly{assembly}"
    path = target / f"{stem}.cif"
    metadata_path = path.with_suffix(".provenance.json")
    try:
        if target.is_symlink() or path.is_symlink() or metadata_path.is_symlink():
            raise ValueError("symlink")
        if path.stat().st_size > MAX_DOWNLOAD_BYTES or metadata_path.stat().st_size > 16384:
            raise ValueError("size limit")
        provenance = json.loads(metadata_path.read_text())
        data = path.read_bytes()
        if (provenance["pdb_id"] != pdb_id or provenance["url"] != url
                or provenance["size_bytes"] != len(data)
                or provenance["sha256"] != hashlib.sha256(data).hexdigest()
                or provenance["format"] != "mmcif"
                or provenance["coordinate_set"] != ("deposited_asymmetric_unit" if assembly is None else "biological_assembly")
                or provenance.get("assembly") != assembly
                or provenance["provider"] != "RCSB PDB"
                or datetime.fromisoformat(provenance["retrieved_at"]).tzinfo is None):
            raise ValueError("provenance/hash mismatch")
        _validate_structure(path, pdb_id, assembly=assembly is not None)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise StructureFetchError(f"Invalid RCSB cache at {target}; preserved without overwrite: {exc}") from exc
    return FetchedStructure(path, provenance, True)


def _download(url: str, path: Path, user_agent: str = "TITAN/1.0") -> tuple[str, int]:
    started = time.monotonic()
    digest = hashlib.sha256()
    total = 0
    request = Request(url, headers={"User-Agent": user_agent, "Accept": "chemical/x-mmcif", "Accept-Encoding": "identity"})
    try:
        with urlopen(request, timeout=SOCKET_TIMEOUT_SECONDS) as response:
            if response.status != 200 or response.geturl() != url:
                raise StructureFetchError("RCSB returned an unexpected status or URL")
            if "html" in response.headers.get("Content-Type", "").lower():
                raise InvalidFetchedStructure("RCSB returned HTML instead of mmCIF")
            length = response.headers.get("Content-Length")
            if length is not None and int(length) > MAX_DOWNLOAD_BYTES:
                raise FetchTooLarge(f"RCSB structure exceeds {MAX_DOWNLOAD_BYTES} byte limit")
            # read1 makes at most one raw socket read, so a slow trickle cannot
            # keep a large buffered read alive beyond the overall deadline.
            read = getattr(response, "read1", response.read)
            with path.open("xb") as output:
                while True:
                    if time.monotonic() - started >= DOWNLOAD_DEADLINE_SECONDS:
                        raise FetchTimeout("RCSB download deadline exceeded")
                    chunk = read(min(65536, MAX_DOWNLOAD_BYTES - total + 1))
                    if time.monotonic() - started >= DOWNLOAD_DEADLINE_SECONDS:
                        raise FetchTimeout("RCSB download deadline exceeded")
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_DOWNLOAD_BYTES:
                        raise FetchTooLarge(f"RCSB structure exceeds {MAX_DOWNLOAD_BYTES} byte limit")
                    digest.update(chunk)
                    output.write(chunk)
                output.flush()
                os.fsync(output.fileno())
            if length is not None and total != int(length):
                raise StructureFetchError("RCSB download was truncated (Content-Length mismatch)")
    except IncompleteRead as exc:
        raise StructureFetchError("RCSB download was interrupted before completion; retry Fetch") from exc
    except ConnectionError as exc:
        raise StructureFetchError("RCSB connection was interrupted; retry Fetch") from exc
    except HTTPError as exc:
        if exc.code == 404:
            raise StructureFetchError("PDB identifier was not found at RCSB (HTTP 404)") from exc
        raise StructureFetchError(f"RCSB download failed (HTTP {exc.code})") from exc
    except TimeoutError as exc:
        raise FetchTimeout("RCSB connection/read timed out") from exc
    except URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise FetchTimeout("RCSB connection/read timed out") from exc
        raise StructureFetchError(f"Cannot reach RCSB: {exc.reason}") from exc
    return digest.hexdigest(), total


def fetch_structure(pdb_id: str, *, assembly: int | None = None, cache_root: Path | None = None) -> FetchedStructure:
    """Fetch and validate the asymmetric unit (or biological assembly `assembly`), or verify and reuse its cache.

    Existing cache entries are never overwritten, including damaged entries.
    Concurrent downloads publish a complete directory; the loser verifies and
    reuses the winner. A socket read can exceed the total deadline by at most
    one socket timeout. Parsing is local and byte-bounded, not time-limited.
    """
    pdb_id = validate_pdb_id(pdb_id)
    assembly = validate_assembly(assembly)
    root = (cache_root or default_cache_root()).resolve()
    root.mkdir(parents=True, exist_ok=True)
    stem = pdb_id if assembly is None else f"{pdb_id}-assembly{assembly}"
    target = root / stem
    url = f"https://files.rcsb.org/download/{stem}.cif"
    if target.exists() or target.is_symlink():
        return _cached(target, pdb_id, url, assembly)
    stage = Path(tempfile.mkdtemp(prefix=".fetch-", dir=root))
    try:
        staged_path = stage / f"{stem}.cif"
        try:
            sha256, size = _download(url, staged_path)
        except StructureFetchError as exc:
            if assembly is not None and "HTTP 404" in str(exc):
                raise StructureFetchError(
                    f"{pdb_id} has no assembly {assembly} at RCSB (HTTP 404); most entries have assembly 1") from exc
            raise
        _validate_structure(staged_path, pdb_id, assembly=assembly is not None)
        provenance = {
            "provider": "RCSB PDB", "pdb_id": pdb_id, "url": url,
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
            "sha256": sha256, "size_bytes": size,
            "format": "mmcif",
            "coordinate_set": "deposited_asymmetric_unit" if assembly is None else "biological_assembly",
        }
        if assembly is not None:
            provenance["assembly"] = assembly
        with staged_path.with_suffix(".provenance.json").open("x") as output:
            json.dump(provenance, output, indent=2)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        try:
            stage.rename(target)
        except OSError:
            if target.exists():
                return _cached(target, pdb_id, url, assembly)
            raise
        return FetchedStructure(target / staged_path.name, provenance, False)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


# ---------------------------------------------------------------- AlphaFold DB
# A prediction, not an experiment: the provenance says so, and the same limits apply as for RCSB —
# fixed HTTPS host, bounded bytes, an mmCIF whose entry id is the one the API named, atomic
# publication, and a damaged cache is reported rather than overwritten.

AF_API = "https://alphafold.ebi.ac.uk/api/prediction/{accession}"
AF_FILES = "https://alphafold.ebi.ac.uk/files/"
MAX_API_BYTES = 1024 * 1024
# EBI's firewall answers a bare "TITAN/1.0" with 403 and a descriptive agent with 200.
AF_USER_AGENT = "TITAN/1.0 (+https://github.com/felipsoliveira/titan)"

# The pattern UniProt publishes for accessions. A PDB code is four characters, so the two never collide.
_UNIPROT = re.compile(r"[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2}", re.ASCII)


class InvalidAccession(ValueError):
    """The supplied identifier is not a UniProt accession."""


def is_uniprot_accession(value: object) -> bool:
    return isinstance(value, str) and value.isascii() and _UNIPROT.fullmatch(value.upper()) is not None


def validate_uniprot_accession(value: object) -> str:
    if not is_uniprot_accession(value):
        raise InvalidAccession("UniProt accession must look like P69905 or A0A024R161 (no spaces, no path)")
    return value.upper()  # type: ignore[union-attr]


def _get_json(url: str, accession: str):
    request = Request(url, headers={"User-Agent": AF_USER_AGENT, "Accept": "application/json", "Accept-Encoding": "identity"})
    try:
        with urlopen(request, timeout=SOCKET_TIMEOUT_SECONDS) as response:
            if response.status != 200 or response.geturl() != url:
                raise StructureFetchError("AlphaFold DB returned an unexpected status or URL")
            data = response.read(MAX_API_BYTES + 1)
        if len(data) > MAX_API_BYTES:
            raise FetchTooLarge("AlphaFold DB reply exceeds its size limit")
        return json.loads(data)
    except HTTPError as exc:
        if exc.code in (400, 404):
            raise StructureFetchError(f"{accession} is not in the AlphaFold DB (HTTP {exc.code})") from exc
        raise StructureFetchError(f"AlphaFold DB request failed (HTTP {exc.code})") from exc
    except TimeoutError as exc:
        raise FetchTimeout("AlphaFold DB connection/read timed out") from exc
    except URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise FetchTimeout("AlphaFold DB connection/read timed out") from exc
        raise StructureFetchError(f"Cannot reach AlphaFold DB: {exc.reason}") from exc
    except ValueError as exc:
        if isinstance(exc, StructureFetchError):
            raise
        raise StructureFetchError(f"AlphaFold DB sent an unreadable reply: {exc}") from exc


def _cached_alphafold(target: Path, accession: str) -> FetchedStructure:
    try:
        metadata_path = next(target.glob("*.provenance.json"))
        path = metadata_path.with_name(metadata_path.name.removesuffix(".provenance.json") + ".cif")
        if target.is_symlink() or path.is_symlink() or metadata_path.is_symlink():
            raise ValueError("symlink")
        if path.stat().st_size > MAX_DOWNLOAD_BYTES or metadata_path.stat().st_size > 16384:
            raise ValueError("size limit")
        provenance = json.loads(metadata_path.read_text())
        data = path.read_bytes()
        if (provenance["accession"] != accession or provenance["provider"] != "AlphaFold DB"
                or not str(provenance["url"]).startswith(AF_FILES)
                or provenance["size_bytes"] != len(data)
                or provenance["sha256"] != hashlib.sha256(data).hexdigest()
                or provenance["format"] != "mmcif" or provenance["coordinate_set"] != "predicted_model"
                or datetime.fromisoformat(provenance["retrieved_at"]).tzinfo is None):
            raise ValueError("provenance/hash mismatch")
        _validate_structure(path, provenance["pdb_id"])
    except (OSError, ValueError, KeyError, TypeError, StopIteration) as exc:
        raise StructureFetchError(f"Invalid AlphaFold cache at {target}; preserved without overwrite: {exc}") from exc
    return FetchedStructure(path, provenance, True)


def fetch_alphafold(accession: str, *, cache_root: Path | None = None) -> FetchedStructure:
    """Fetch the AlphaFold DB model for a UniProt accession, or verify and reuse its cache."""
    accession = validate_uniprot_accession(accession)
    root = (cache_root or default_cache_root().parent / "alphafold").resolve()
    root.mkdir(parents=True, exist_ok=True)
    target = root / accession
    if target.exists() or target.is_symlink():
        return _cached_alphafold(target, accession)

    api_url = AF_API.format(accession=accession)
    reply = _get_json(api_url, accession)
    if not isinstance(reply, list) or not reply or not isinstance(reply[0], dict):
        raise StructureFetchError(f"{accession} is not in the AlphaFold DB (empty reply)")
    model = reply[0]
    entry_id, url = str(model.get("modelEntityId", "")), str(model.get("cifUrl", ""))
    if not url.startswith(AF_FILES):
        raise StructureFetchError("AlphaFold DB named a download host outside alphafold.ebi.ac.uk; refusing it")
    if not re.fullmatch(r"AF-" + re.escape(accession) + r"-F[0-9]+", entry_id) or url != f"{AF_FILES}{entry_id}-model_v{model.get('latestVersion')}.cif":
        raise StructureFetchError("AlphaFold DB named an unexpected model file; refusing it")

    stage = Path(tempfile.mkdtemp(prefix=".fetch-", dir=root))
    try:
        staged = stage / f"{entry_id}.cif"
        sha256, size = _download(url, staged, AF_USER_AGENT)
        _validate_structure(staged, entry_id)
        provenance = {
            "provider": "AlphaFold DB", "accession": accession, "pdb_id": entry_id,
            "url": url, "api_url": api_url, "retrieved_at": datetime.now(timezone.utc).isoformat(),
            "sha256": sha256, "size_bytes": size, "format": "mmcif", "coordinate_set": "predicted_model",
            "model_version": model.get("latestVersion"), "mean_plddt": model.get("globalMetricValue"),
            "description": model.get("uniprotDescription"), "organism": model.get("organismScientificName"),
            "gene": model.get("gene"),
        }
        with staged.with_suffix(".provenance.json").open("x") as output:
            json.dump(provenance, output, indent=2)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        try:
            stage.rename(target)
        except OSError:
            if target.exists():
                return _cached_alphafold(target, accession)
            raise
        return FetchedStructure(target / staged.name, provenance, False)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def is_predicted_model(path: Path) -> bool:
    """Whether a structure file is an AlphaFold-style prediction (its B-factors are pLDDT, not B).

    The provenance the fetch wrote is the evidence when it exists; otherwise the AF entry id at the top
    of the file. A PDB file, or any file with a high B-factor, is never taken for a prediction.
    """
    path = Path(path)
    try:
        sidecar = path.with_suffix(".provenance.json")
        if sidecar.is_file() and sidecar.stat().st_size <= 16384:
            return json.loads(sidecar.read_text()).get("coordinate_set") == "predicted_model"
        if path.suffix.lower() not in (".cif", ".mmcif"):
            return False
        with path.open("rb") as handle:
            head = handle.read(4096).decode("ascii", errors="ignore")
        return re.search(r"^_entry\.id\s+AF-[A-Z0-9]+-F\d+\s*$", head, re.MULTILINE) is not None
    except (OSError, ValueError):
        return False
