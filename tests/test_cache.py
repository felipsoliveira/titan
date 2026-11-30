"""The tool cache — keyed on everything that can change the answer."""

from __future__ import annotations

from titan.cache import CacheKey, ToolCache


def key(**overrides) -> CacheKey:
    base = dict(
        tool="propka3",
        input_bytes=b"ATOM      1  N   ALA A   1\n",
        tool_version="25",
        argv=["protein_only.pdb"],
        parameters={"ph": 7.0},
    )
    base.update(overrides)
    return CacheKey.build(**base)


def test_identical_inputs_produce_the_same_key():
    assert key().digest() == key().digest()


def test_different_input_bytes_change_the_key():
    """A cache keyed on the file path would serve a stale answer after an edit."""
    assert key().digest() != key(input_bytes=b"ATOM      1  N   GLY A   1\n").digest()


def test_different_parameters_change_the_key():
    """A pH 7 result must not answer a pH 5 question."""
    assert key().digest() != key(parameters={"ph": 5.0}).digest()


def test_different_tool_version_changes_the_key():
    assert key().digest() != key(tool_version="23.6").digest()


def test_different_arguments_change_the_key():
    assert key().digest() != key(argv=["-build", "protein_only.pdb"]).digest()


def test_roundtrip(tmp_path):
    cache = ToolCache(tmp_path)
    raw = tmp_path / "result.pka"
    raw.write_text("SUMMARY OF THIS PREDICTION\n   HIS   9 A     6.58       6.50\n")

    assert cache.get(key()) is None
    cache.put(
        key(),
        normalized={"pka": {"A:9": 6.58}},
        raw_files={"pka": raw},
        duration_seconds=31.4,
    )

    entry = cache.get(key())
    assert entry is not None
    assert entry.normalized["pka"]["A:9"] == 6.58
    assert entry.duration_seconds == 31.4
    assert cache.stats() == {"hits": 1, "misses": 1}


def test_raw_output_is_preserved_for_provenance(tmp_path):
    """Caching must not cost the ability to show where an answer came from."""
    cache = ToolCache(tmp_path)
    raw = tmp_path / "result.pka"
    raw.write_text("original tool output")

    cache.put(key(), normalized={}, raw_files={"pka": raw})
    entry = cache.get(key())

    assert entry.raw_text("pka") == "original tool output"
    assert entry.raw_path("pka").is_file()


def test_a_missing_raw_file_invalidates_the_entry(tmp_path):
    cache = ToolCache(tmp_path)
    raw = tmp_path / "result.pka"
    raw.write_text("output")
    entry = cache.put(key(), normalized={}, raw_files={"pka": raw})

    entry.raw_path("pka").unlink()
    assert cache.get(key()) is None


def test_a_corrupted_manifest_is_a_miss_not_a_crash(tmp_path):
    cache = ToolCache(tmp_path)
    cache.put(key(), normalized={"pka": {}})
    manifest = cache._entry_dir(key()) / "entry.json"
    manifest.write_text("{ not json")

    assert cache.get(key()) is None


def test_disabling_the_cache_bypasses_it(tmp_path):
    cache = ToolCache(tmp_path, enabled=False)
    cache.put(key(), normalized={"pka": {}})
    assert cache.get(key()) is None


def test_clear_removes_entries(tmp_path):
    cache = ToolCache(tmp_path)
    cache.put(key(), normalized={})
    cache.put(key(input_bytes=b"other"), normalized={})

    assert cache.clear("propka3") == 2
    assert cache.get(key()) is None


def test_key_describes_itself_for_diagnostics():
    text = key().describe()
    assert "propka3" in text
    assert "ph=7.0" in text
