"""Tests for renpy.importer: resources and bytecode (.pyc) loading from game directories and archives."""

import _imp
import importlib.util
import marshal
import os
import py_compile
import struct
import sys
import types
import zlib
from pathlib import Path

import pytest

import renpy
from renpy.compat.pickle import dumps
from renpy.importer import RenpyImporter, RenpyPath, RenpyResourceReader


def test_iterdir_of_a_file_raises():
    """iterdir returned the error from inside a generator, so iterating a file silently gave nothing."""

    with pytest.raises(NotADirectoryError):
        list(RenpyPath("script.rpy", True).iterdir())


@pytest.mark.parametrize("path", ["$game", "$game/"])
def test_files_of_the_game_directory(mocker, path):
    """A module at the top of the game directory got a reader for a path that didn't exist."""

    mocker.patch.object(renpy.loader, "tree", {"data.txt": True, "lib": {"other.txt": True}})

    assert sorted(i.name for i in RenpyResourceReader(path).files().iterdir()) == ["data.txt", "lib"]


# ---------------------------------------------------------------------------
# Helpers and fixtures for RenpyImporter .pyc bytecode tests
# ---------------------------------------------------------------------------


def _write_rpa3(archive_path: Path, files: dict[str, bytes]) -> None:
    """Writes a real RPA-3.0 archive so tests exercise renpy.loader's archive reader."""
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    key = 0x42424242
    header_placeholder = b"RPA-3.0 0000000000000000 00000000\n"
    index: dict[str, list[tuple[int, int, bytes]]] = {}

    with open(archive_path, "wb") as f:
        f.write(header_placeholder)
        for name, data in files.items():
            offset = f.tell()
            f.write(data)
            index[name] = [(offset ^ key, len(data) ^ key, b"")]

        index_offset = f.tell()
        f.write(zlib.compress(dumps(index)))
        f.seek(0)
        f.write(f"RPA-3.0 {index_offset:016x} {key:08x}\n".encode("ascii"))


def _compile_bytes(
    tmp_path: Path,
    source: str,
    rel_name: str,
    invalidation_mode: py_compile.PycInvalidationMode = py_compile.PycInvalidationMode.CHECKED_HASH,
) -> bytes:
    """Compiles Python source to .pyc bytes using the requested PEP 552 invalidation mode."""
    src_path = tmp_path / "_compile_src.py"
    pyc_path = tmp_path / "_compile_out.pyc"
    src_path.write_bytes(source.encode("utf-8"))
    py_compile.compile(
        str(src_path),
        cfile=str(pyc_path),
        dfile=rel_name,
        doraise=True,
        invalidation_mode=invalidation_mode,
    )
    data = pyc_path.read_bytes()
    src_path.unlink()
    pyc_path.unlink()
    return data


def _pycache_rel(rel_py: str) -> str:
    """Returns the PEP 3147 __pycache__ relative path for a .py file."""
    parent, _, base = rel_py.rpartition("/")
    stem = base[:-3]
    tag = sys.implementation.cache_tag
    pyc_name = f"{stem}.{tag}.pyc"
    return f"{parent}/__pycache__/{pyc_name}" if parent else f"__pycache__/{pyc_name}"


def _exec_code(code: types.CodeType) -> dict:
    """Executes a code object in a fresh namespace and returns that namespace."""
    ns: dict = {}
    exec(code, ns)  # noqa: S102
    return ns


@pytest.fixture
def importer_env(tmp_path, mocker):
    """
    Provides an isolated RenpyImporter wired to a temporary game directory.
    Restores loader indexes, config search settings, and any imported test modules.
    """
    basedir = tmp_path / "proj"
    gamedir = basedir / "game"
    gamedir.mkdir(parents=True)

    mocker.patch.object(renpy.config, "basedir", str(basedir))
    mocker.patch.object(renpy.config, "gamedir", str(gamedir))
    mocker.patch.object(renpy.config, "searchpath", ["game"])
    mocker.patch.object(renpy.config, "commondir", None)
    mocker.patch.object(renpy.config, "force_archives", False)
    mocker.patch.object(renpy.config, "file_open_callback", None)
    mocker.patch.object(renpy.config, "search_prefixes", [""])
    mocker.patch.object(renpy.config, "renamed_files", {})

    mocker.patch.object(renpy.loader, "game_files", [])
    mocker.patch.object(renpy.loader, "common_files", [])
    mocker.patch.object(renpy.loader, "arc_files", [])
    mocker.patch.object(renpy.loader, "archives", [])
    mocker.patch.object(renpy.loader, "lower_map", {})
    mocker.patch.object(renpy.loader, "loadable_cache", {})
    mocker.patch.object(renpy.loader, "tree", {})

    importer = RenpyImporter()
    importer.add_prefix("python-packages/")
    importer.add_prefix("")

    added_modules: list[str] = []

    def refresh() -> None:
        """Re-scans the temporary game directory and archives, clearing importer caches."""
        renpy.loader.game_files.clear()
        renpy.loader.common_files.clear()
        renpy.loader.arc_files.clear()
        renpy.loader.archives.clear()
        renpy.loader.lower_map.clear()
        renpy.loader.loadable_cache.clear()
        renpy.loader.tree.clear()
        renpy.loader.index_files()
        importer.invalidate_caches()

    def load_module(fullname: str):
        """Loads a module through this importer via module_from_spec + exec_module."""
        spec = importer.find_spec(fullname, None)
        assert spec is not None
        assert spec.loader is importer
        module = importlib.util.module_from_spec(spec)
        sys.modules[fullname] = module
        added_modules.append(fullname)
        importer.exec_module(module)
        return module

    yield gamedir, importer, refresh, load_module

    for mod_name in added_modules:
        sys.modules.pop(mod_name, None)


# ---------------------------------------------------------------------------
# Sourceless .pyc modules, packages, and namespace packages
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("in_archive", [False, True])
def test_sourceless_sibling_pyc_disk_and_archive(importer_env, tmp_path, mocker, in_archive):
    """Loads a sourceless sibling .pyc from disk or an .rpa archive without calling source_to_code."""
    gamedir, importer, refresh, load_module = importer_env
    pyc_bytes = _compile_bytes(tmp_path, "VALUE = 42\n", "solo.py")

    if in_archive:
        _write_rpa3(gamedir / "mods.rpa", {"solo.pyc": pyc_bytes})
    else:
        (gamedir / "solo.pyc").write_bytes(pyc_bytes)

    refresh()
    mocker.patch.object(importer, "source_to_code", side_effect=AssertionError("should load bytecode"))

    spec = importer.find_spec("solo", None)
    assert spec is not None
    assert spec.origin is not None and spec.origin.endswith("solo.pyc")
    assert spec.cached == spec.origin
    if in_archive:
        assert spec.origin == "$game/solo.pyc"

    assert importer.get_source("solo") is None
    assert importer.is_package("solo") is False

    mod = load_module("solo")
    assert mod.VALUE == 42


@pytest.mark.parametrize("in_archive", [False, True])
def test_sourceless_package_and_namespace_package(importer_env, tmp_path, mocker, in_archive):
    """Supports sourceless packages (with resources) and namespace packages inferred from .pyc files."""
    gamedir, importer, refresh, load_module = importer_env
    pkg_init = _compile_bytes(tmp_path, "TAG = 'pkg'\n", "pkg/__init__.py")
    pkg_sub = _compile_bytes(tmp_path, "NUM = 7\n", "pkg/sub.py")
    ns_leaf = _compile_bytes(tmp_path, "LEAF = 'ok'\n", "ns/leaf.py")
    data_bytes = b"hello-resource"

    if in_archive:
        _write_rpa3(
            gamedir / "packs.rpa",
            {
                "pkg/__init__.pyc": pkg_init,
                "pkg/sub.pyc": pkg_sub,
                "pkg/data.txt": data_bytes,
                "ns/leaf.pyc": ns_leaf,
            },
        )
    else:
        (gamedir / "pkg").mkdir()
        (gamedir / "pkg" / "__init__.pyc").write_bytes(pkg_init)
        (gamedir / "pkg" / "sub.pyc").write_bytes(pkg_sub)
        (gamedir / "pkg" / "data.txt").write_bytes(data_bytes)
        (gamedir / "ns").mkdir()
        (gamedir / "ns" / "leaf.pyc").write_bytes(ns_leaf)

    refresh()
    mocker.patch.object(importer, "source_to_code", side_effect=AssertionError("should load bytecode"))

    assert importer.is_package("pkg") is True
    assert importer.get_source("pkg") is None
    pkg_mod = load_module("pkg")
    assert pkg_mod.TAG == "pkg"
    sub_mod = load_module("pkg.sub")
    assert sub_mod.NUM == 7

    reader = importer.get_resource_reader("pkg")
    assert reader is not None
    assert (reader.files() / "data.txt").read_bytes() == data_bytes

    ns_spec = importer.find_spec("ns", None)
    assert ns_spec is not None
    assert ns_spec.submodule_search_locations is not None
    assert importer.is_package("ns") is True
    assert importer.get_source("ns") is None
    leaf_mod = load_module("ns.leaf")
    assert leaf_mod.LEAF == "ok"


# ---------------------------------------------------------------------------
# Timestamp freshness, sibling fallback, and precedence
# ---------------------------------------------------------------------------


def test_pycache_timestamp_fresh_and_autoreload(importer_env, mocker):
    """Fresh __pycache__ timestamp .pyc loads bytecode and registers the .py source for autoreload."""
    gamedir, importer, refresh, _ = importer_env
    src = gamedir / "tsmod.py"
    src.write_text("V = 'from-py'\n", encoding="utf-8")
    py_compile.compile(str(src), doraise=True, invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)

    refresh()
    mocker.patch.object(importer, "source_to_code", side_effect=AssertionError("should use fresh pyc"))
    add_auto = mocker.patch.object(renpy.loader, "add_auto")

    spec = importer.find_spec("tsmod", None)
    assert spec is not None
    assert spec.origin is not None and spec.origin.endswith("tsmod.py")
    assert spec.cached is not None and "__pycache__" in spec.cached

    code = importer.get_code("tsmod")
    assert _exec_code(code)["V"] == "from-py"
    assert any(Path(call.args[0]) == src for call in add_auto.call_args_list)


@pytest.mark.parametrize("stale_kind", ["mtime", "size"])
def test_pycache_timestamp_stale_falls_back_to_source(importer_env, mocker, stale_kind):
    """Stale mtime or file size in a timestamp .pyc causes fallback to compiling the .py source."""
    gamedir, importer, refresh, _ = importer_env
    src = gamedir / "stale.py"
    src.write_text("V = 1\n", encoding="utf-8")
    cfile = Path(
        py_compile.compile(str(src), doraise=True, invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
    )

    if stale_kind == "mtime":
        st = src.stat()
        os.utime(src, (st.st_atime, st.st_mtime + 10))
        src.write_text("V = 2\n", encoding="utf-8")
        os.utime(src, (st.st_atime, st.st_mtime + 10))
    else:
        raw = bytearray(cfile.read_bytes())
        src.write_text("V = 99\n", encoding="utf-8")
        # Keep mtime matching the header while the size differs.
        pyc_mtime = struct.unpack("<I", raw[8:12])[0]
        os.utime(src, (pyc_mtime, pyc_mtime))

    refresh()
    spy = mocker.spy(importer, "source_to_code")
    code = importer.get_code("stale")
    assert spy.call_count == 1
    expected = 2 if stale_kind == "mtime" else 99
    assert _exec_code(code)["V"] == expected


def test_sibling_pyc_and_pycache_precedence(importer_env, tmp_path, mocker):
    """Prefers __pycache__ over sibling .pyc when fresh, and falls back to sibling before compiling source."""
    gamedir, importer, refresh, _ = importer_env
    src = gamedir / "prec.py"
    src.write_text("WHICH = 'source'\n", encoding="utf-8")
    source_bytes = src.read_bytes()
    source_hash = importlib.util.source_hash(source_bytes)

    def make_checked_pyc(payload_source: str, digest: bytes) -> bytes:
        raw = bytearray(_compile_bytes(tmp_path, payload_source, "prec.py"))
        raw[4:8] = struct.pack("<I", 0b11)
        raw[8:16] = digest
        return bytes(raw)

    pycache_path = gamedir / _pycache_rel("prec.py")
    pycache_path.parent.mkdir(parents=True, exist_ok=True)
    pycache_path.write_bytes(make_checked_pyc("WHICH = 'pycache'\n", source_hash))
    (gamedir / "prec.pyc").write_bytes(make_checked_pyc("WHICH = 'sibling'\n", source_hash))

    refresh()
    mocker.patch.object(importer, "source_to_code", side_effect=AssertionError("should load bytecode"))
    spec = importer.find_spec("prec", None)
    assert spec is not None and spec.cached is not None and "__pycache__" in spec.cached
    assert _exec_code(importer.get_code("prec"))["WHICH"] == "pycache"

    # Corrupt __pycache__ entry; importer must try sibling .pyc before compiling .py.
    pycache_path.write_bytes(b"corrupt")
    assert _exec_code(importer.get_code("prec"))["WHICH"] == "sibling"

    # Remove __pycache__ and verify sibling .pyc alone still loads bytecode.
    pycache_path.unlink()
    refresh()
    assert _exec_code(importer.get_code("prec"))["WHICH"] == "sibling"


# ---------------------------------------------------------------------------
# PEP 552 hash-based .pyc and archived timestamp .pyc
# ---------------------------------------------------------------------------


def test_checked_hash_pyc_in_archive_and_mismatch_fallback(importer_env, tmp_path, mocker):
    """CHECKED_HASH .pyc validates against archived .py source and falls back on mismatch."""
    gamedir, importer, refresh, _ = importer_env
    good_src = b"VAL = 'good'\n"
    good_pyc = _compile_bytes(tmp_path, "VAL = 'good'\n", "hmod.py", py_compile.PycInvalidationMode.CHECKED_HASH)
    other_pyc = _compile_bytes(tmp_path, "VAL = 'stale'\n", "badh.py", py_compile.PycInvalidationMode.CHECKED_HASH)

    _write_rpa3(
        gamedir / "hash.rpa",
        {
            "hmod.py": good_src,
            "hmod.pyc": good_pyc,
            "badh.py": b"VAL = 'fresh-src'\n",
            "badh.pyc": other_pyc,
        },
    )

    refresh()
    no_compile = mocker.patch.object(importer, "source_to_code", side_effect=AssertionError("should use checked hash"))
    assert _exec_code(importer.get_code("hmod"))["VAL"] == "good"
    mocker.stop(no_compile)

    spy = mocker.spy(importer, "source_to_code")
    assert _exec_code(importer.get_code("badh"))["VAL"] == "fresh-src"
    assert spy.call_count == 1


def test_unchecked_hash_pyc_respects_check_hash_based_pycs(importer_env, tmp_path, mocker):
    """UNCHECKED_HASH skips source validation under default mode and validates under 'always'."""
    gamedir, importer, refresh, _ = importer_env
    src = gamedir / "uhash.py"
    src.write_text("VAL = 'compiled'\n", encoding="utf-8")
    uhash_pyc = _compile_bytes(tmp_path, "VAL = 'compiled'\n", "uhash.py", py_compile.PycInvalidationMode.UNCHECKED_HASH)
    (gamedir / "uhash.pyc").write_bytes(uhash_pyc)
    # Diverge source after compiling so hash check would fail if enforced.
    src.write_text("VAL = 'modified'\n", encoding="utf-8")

    refresh()
    mocker.patch.object(_imp, "check_hash_based_pycs", "default")
    no_compile = mocker.patch.object(importer, "source_to_code", side_effect=AssertionError("should skip hash check"))
    assert _exec_code(importer.get_code("uhash"))["VAL"] == "compiled"
    mocker.stop(no_compile)

    mocker.patch.object(_imp, "check_hash_based_pycs", "always")
    spy = mocker.spy(importer, "source_to_code")
    assert _exec_code(importer.get_code("uhash"))["VAL"] == "modified"
    assert spy.call_count == 1


def test_timestamp_pyc_with_archived_source_falls_back(importer_env, tmp_path, mocker):
    """Timestamp .pyc paired with archived .py source has no disk mtime and safely compiles from source."""
    gamedir, importer, refresh, _ = importer_env
    src = tmp_path / "arc_ts.py"
    src.write_text("VAL = 'from-pyc'\n", encoding="utf-8")
    pyc_bytes = Path(
        py_compile.compile(str(src), doraise=True, invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
    ).read_bytes()

    _write_rpa3(
        gamedir / "ts.rpa",
        {
            "arc_ts.py": b"VAL = 'from-archive-src'\n",
            "arc_ts.pyc": pyc_bytes,
        },
    )

    refresh()
    spy = mocker.spy(importer, "source_to_code")
    assert _exec_code(importer.get_code("arc_ts"))["VAL"] == "from-archive-src"
    assert spy.call_count == 1


# ---------------------------------------------------------------------------
# Invalid / corrupt bytecode handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_bytes",
    [
        b"\x00\x01\x02",  # truncated header
        b"BAD!" + b"\x00" * 12 + marshal.dumps(compile("X=1", "x.py", "exec")),  # bad magic
        importlib.util.MAGIC_NUMBER + struct.pack("<I", 0b10) + b"\x00" * 8 + marshal.dumps(compile("X=1", "x.py", "exec")),
        importlib.util.MAGIC_NUMBER + struct.pack("<I", 0b100) + b"\x00" * 8 + marshal.dumps(compile("X=1", "x.py", "exec")),
        importlib.util.MAGIC_NUMBER + struct.pack("<I", 0b01) + b"\x00" * 8 + b"not-valid-marshal",
        importlib.util.MAGIC_NUMBER + struct.pack("<I", 0b01) + b"\x00" * 8 + marshal.dumps("not-a-code-object"),
    ],
    ids=["truncated", "bad-magic", "flags-0b10", "flags-0b100", "corrupt-marshal", "non-code"],
)
def test_invalid_pyc_fallback_vs_sourceless_error(importer_env, mocker, bad_bytes):
    """Invalid .pyc falls back to .py when source exists and raises ImportError when sourceless."""
    gamedir, importer, refresh, _ = importer_env
    (gamedir / "withsrc.py").write_text("OK = True\n", encoding="utf-8")
    (gamedir / "withsrc.pyc").write_bytes(bad_bytes)
    (gamedir / "nosrc.pyc").write_bytes(bad_bytes)

    refresh()

    spy = mocker.spy(importer, "source_to_code")
    assert _exec_code(importer.get_code("withsrc"))["OK"] is True
    assert spy.call_count == 1

    with pytest.raises(ImportError):
        importer.get_code("nosrc")


# ---------------------------------------------------------------------------
# Filtering, PEP 3147 exclusions, and python-packages prefix
# ---------------------------------------------------------------------------


def test_filtering_and_pep3147_exclusions(importer_env, tmp_path):
    """Ignores orphaned __pycache__ entries, wrong cache tags, *_ren.pyc, and dotted sibling .pyc."""
    gamedir, importer, refresh, _ = importer_env
    sample = _compile_bytes(tmp_path, "V = 1\n", "x.py")

    orphan = gamedir / "sub" / _pycache_rel("orphan.py")
    orphan.parent.mkdir(parents=True, exist_ok=True)
    orphan.write_bytes(sample)

    wrong_tag = gamedir / "__pycache__" / "wrong.cpython-311.pyc"
    wrong_tag.parent.mkdir(parents=True, exist_ok=True)
    wrong_tag.write_bytes(sample)

    (gamedir / "ignored_ren.pyc").write_bytes(sample)
    (gamedir / "dotted.cpython-312.pyc").write_bytes(sample)

    refresh()

    assert importer.find_spec("sub.orphan", None) is None
    assert importer.find_spec("sub", None) is None
    assert importer.find_spec("sub.__pycache__", None) is None
    assert importer.find_spec("__pycache__", None) is None
    assert importer.find_spec("wrong", None) is None
    assert importer.find_spec("ignored_ren", None) is None
    assert importer.find_spec("dotted.cpython-312", None) is None
    assert importer.find_spec("dotted", None) is None


def test_python_packages_prefix_loads_pyc(importer_env, tmp_path, mocker):
    """Sourceless and cached .pyc modules inside python-packages/ resolve cleanly."""
    gamedir, importer, refresh, load_module = importer_env
    pp = gamedir / "python-packages"
    pp.mkdir()

    (pp / "pp_solo.pyc").write_bytes(_compile_bytes(tmp_path, "ANS = 11\n", "python-packages/pp_solo.py"))
    cached_src = pp / "pp_cached.py"
    cached_src.write_text("ANS = 22\n", encoding="utf-8")
    py_compile.compile(str(cached_src), doraise=True, invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH)

    refresh()
    mocker.patch.object(importer, "source_to_code", side_effect=AssertionError("should load bytecode"))

    assert load_module("pp_solo").ANS == 11
    assert load_module("pp_cached").ANS == 22
