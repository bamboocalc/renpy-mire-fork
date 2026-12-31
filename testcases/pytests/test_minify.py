# Copyright 2004-2026 Tom Rothamel <pytom@bishoujo.us>
#
# Permission is hereby granted, free of charge, to any person
# obtaining a copy of this software and associated documentation files
# (the "Software"), to deal in the Software without restriction,
# including without limitation the rights to use, copy, modify, merge,
# publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
# NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
# LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
# WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

"""Tests compiler-stage Python/AST minification and slot-2-only market .rpyc compilation."""

import hashlib
import importlib.util
import marshal
import py_compile
import shutil
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

import renpy
from renpy.compat.pickle import dumps, loads
from renpy.minify import compile_minified_python_file, minify_ast, minify_python, minify_python_file
from renpy.script import RPYC_MAGIC, Script

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# minify_python unit tests
# ---------------------------------------------------------------------------


def test_minify_strips_comments_and_blank_lines():
    """Removes standalone, inline, and parenthesized comments while preserving '#' inside strings."""
    source = (
        "# header comment\n"
        "\n"
        "    # indented blank padding\n"
        "x = 1  # inline comment\n"
        "y = '# not a comment'\n"
        "z = (\n"
        "    1 +  # inside parens\n"
        "    2\n"
        ")\n"
    )
    minified = minify_python(source, mode="exec")

    assert "header comment" not in minified
    assert "inline comment" not in minified
    assert "inside parens" not in minified
    assert "'# not a comment'" in minified
    assert "\n\n" not in minified

    orig_ns: dict = {}
    mini_ns: dict = {}
    exec(source, orig_ns)  # noqa: S102
    exec(minified, mini_ns)  # noqa: S102
    assert mini_ns["x"] == orig_ns["x"] == 1
    assert mini_ns["y"] == orig_ns["y"] == "# not a comment"
    assert mini_ns["z"] == orig_ns["z"] == 3


def test_minify_collapses_indentation_and_continuations():
    """Collapses nested indentation to 1 space per level and strips backslash continuations."""
    source = (
        "def outer(a, b):\n"
        "    if a > 0:\n"
        "        total = a + \\\n"
        "            b\n"
        "        return total\n"
        "    return 0\n"
        "res = outer(2, 5)\n"
    )
    minified = minify_python(source, mode="exec")

    assert "def outer(a,b):\n if a>0:\n  total=a+b\n  return total\n return 0\nres=outer(2,5)\n" == minified

    ns: dict = {}
    exec(minified, ns)  # noqa: S102
    assert ns["res"] == 7


@pytest.mark.parametrize(
    ("source", "expected_present", "expected_absent"),
    [
        (
            '"""Module doc."""\nx = 1\n',
            "x=1",
            "Module doc.",
        ),
        (
            '"""Only module doc."""\n',
            "",
            "Only module doc.",
        ),
        (
            '"""Module doc."""\nfrom __future__ import annotations\ndef f(x: Foo) -> int:\n    return 1\n',
            "from __future__ import annotations",
            "Module doc.",
        ),
        (
            'def f():\n    """Func doc."""\n    return 42\n',
            "return 42",
            "Func doc.",
        ),
        (
            'async def af():\n    """Async doc."""\n    return 7\n',
            "return 7",
            "Async doc.",
        ),
        (
            'class C:\n    """Class doc."""\n    val = 3\n',
            "val=3",
            "Class doc.",
        ),
        (
            'def only_doc():\n    """Only func doc."""\n',
            "pass",
            "Only func doc.",
        ),
        (
            'def inline_only(): "Inline only doc."',
            "def inline_only():pass",
            "Inline only doc.",
        ),
        (
            'def inline_semi(): "Drop me"; return 9',
            "def inline_semi():return 9",
            "Drop me",
        ),
        (
            'class EmptyClass:\n    """Only class doc."""\n',
            "pass",
            "Only class doc.",
        ),
        (
            'def concat_doc():\n    "part one " "part two"\n    return 5\n',
            "return 5",
            "part one",
        ),
        (
            'def 日本語(): "doc with non-ascii"; return 11\n',
            "def 日本語():return 11",
            "doc with non-ascii",
        ),
    ],
)
def test_minify_strips_docstrings(source, expected_present, expected_absent):
    """Strips module, function, async function, and class docstrings while keeping valid syntax."""
    minified = minify_python(source, mode="exec", strip_docstrings=True)

    assert expected_absent not in minified
    if expected_present:
        assert expected_present in minified
    else:
        assert minified == ""

    orig_ns: dict = {}
    mini_ns: dict = {}
    exec(source, orig_ns)  # noqa: S102
    exec(minified, mini_ns)  # noqa: S102

    for key in ("x",):
        if key in orig_ns:
            assert mini_ns[key] == orig_ns[key]

    if "f" in orig_ns and orig_ns["f"].__code__.co_argcount == 0:
        assert mini_ns["f"]() == orig_ns["f"]()
    if "inline_semi" in orig_ns:
        assert mini_ns["inline_semi"]() == orig_ns["inline_semi"]()
    if "concat_doc" in orig_ns:
        assert mini_ns["concat_doc"]() == orig_ns["concat_doc"]()
    if "日本語" in orig_ns:
        assert mini_ns["日本語"]() == orig_ns["日本語"]()
    if "only_doc" in orig_ns:
        assert mini_ns["only_doc"]() is None
    if "inline_only" in orig_ns:
        assert mini_ns["inline_only"]() is None


def test_minify_preserves_non_docstring_strings_and_eval():
    """Never strips string literals in eval mode or value-producing string expressions."""
    assert minify_python('"hello   world"', mode="eval") == '"hello   world"'
    assert minify_python('  "keep me"  ', mode="eval") == '"keep me"'

    source = 'msg = "hello   world"\ndef get():\n    return "value"\n'
    minified = minify_python(source, mode="exec", strip_docstrings=True)
    ns: dict = {}
    exec(minified, ns)  # noqa: S102
    assert ns["msg"] == "hello   world"
    assert ns["get"]() == "value"


def test_minify_preserves_parenthesized_docstring_expression():
    """Does not drop a parenthesized string literal leaving stray empty parentheses."""
    source = 'def f():\n    ("keep")\n    return 1\n'
    minified = minify_python(source, mode="exec", strip_docstrings=True)
    ns: dict = {}
    exec(minified, ns)  # noqa: S102
    assert ns["f"]() == 1


def test_minify_preserves_pep701_fstrings():
    """Preserves escaped braces, debug expressions, format specs, nesting, and multiline f-strings."""
    source = (
        "x = 3\n"
        "y = 42\n"
        "a = 'hi'\n"
        's1 = f"{{a}} {{{x}}}"\n'
        's2 = f"{x + 1 = }"\n'
        's3 = f"{y: >10}"\n'
        """s4 = f"{f'{a}'}"\n"""
        's5 = f"""line1\nline2 {x}"""\n'
        'def greet():\n    return f"hi {a}"\n'
    )
    minified = minify_python(source, mode="exec")

    orig_ns: dict = {}
    mini_ns: dict = {}
    exec(source, orig_ns)  # noqa: S102
    exec(minified, mini_ns)  # noqa: S102

    for key in ("s1", "s2", "s3", "s4", "s5"):
        assert mini_ns[key] == orig_ns[key]
    assert mini_ns["greet"]() == orig_ns["greet"]()


def test_minify_preserves_required_token_spacing():
    """Keeps spaces needed between numbers/dots, keywords/prefixed strings, and mergeable operators."""
    source = (
        "a = (1).bit_length()\n"
        "b = 1 .bit_length()\n"
        "c = 1 if True else 2\n"
        'def ret_raw():\n    return r"raw"\n'
        'def ret_bytes():\n    return b"bytes"\n'
        "def check(x, y):\n"
        "    return (x is not None) and (x not in y) and (x == 1) and (x != 2)\n"
        "def matcher(v):\n"
        "    match v:\n"
        "        case 1:\n"
        "            return 'one'\n"
        "        case _:\n"
        "            return 'other'\n"
    )
    minified = minify_python(source, mode="exec")

    orig_ns: dict = {}
    mini_ns: dict = {}
    exec(source, orig_ns)  # noqa: S102
    exec(minified, mini_ns)  # noqa: S102

    assert mini_ns["a"] == orig_ns["a"] == 1
    assert mini_ns["b"] == orig_ns["b"] == 1
    assert mini_ns["c"] == orig_ns["c"] == 1
    assert mini_ns["ret_raw"]() == orig_ns["ret_raw"]() == "raw"
    assert mini_ns["ret_bytes"]() == orig_ns["ret_bytes"]() == b"bytes"
    assert mini_ns["check"](1, [2, 3]) is True
    assert mini_ns["matcher"](1) == "one"
    assert mini_ns["matcher"](9) == "other"


def test_minify_leading_blank_line_indented_block():
    """Dedents PyCode-style blocks that start with indented blank lines from _process_python_block."""
    source = "    \n    \n    def f():\n        # comment\n        return 12\n    val = f()\n"
    minified = minify_python(source, mode="exec")

    assert minified == "def f():\n return 12\nval=f()\n"
    ns: dict = {}
    exec(minified, ns)  # noqa: S102
    assert ns["val"] == 12


def test_minify_multiline_eval():
    """Collapses multiline eval expressions without breaking syntax."""
    source = "(\n    1 +\n    2  # comment\n)"
    minified = minify_python(source, mode="eval")
    assert "comment" not in minified
    assert eval(minified) == 3

    implicit = "1 +\n    2"
    minified_implicit = minify_python(implicit, mode="eval")
    assert eval(f"({minified_implicit})") == 3


def test_minify_invalid_syntax_fallback():
    """Returns the original source unchanged when given invalid Python syntax."""
    bad = "def broken(:\n    pass\n"
    assert minify_python(bad, mode="exec") == bad

    bad_eval = "1 +"
    assert minify_python(bad_eval, mode="eval") == bad_eval


def test_minify_python_file_encoding_cookie(tmp_path):
    """Honors PEP 263 encoding cookies, writes UTF-8 output, and leaves the source file untouched."""
    src = tmp_path / "latin_mod.py"
    dst = tmp_path / "out" / "latin_mod.py"
    raw = '# -*- coding: latin-1 -*-\n"""Mod doc."""\n# comment\nLABEL = "caf\xe9"\n'.encode("latin-1")
    src.write_bytes(raw)

    minify_python_file(str(src), str(dst))

    assert src.read_bytes() == raw
    out_text = dst.read_text(encoding="utf-8")
    assert "Mod doc." not in out_text
    assert "comment" not in out_text
    assert 'LABEL="café"' in out_text


def _collect_code_consts(code) -> set:
    """Recursively collects constants from a code object and its nested code objects."""
    consts = set()
    for c in code.co_consts:
        if hasattr(c, "co_consts"):
            consts.update(_collect_code_consts(c))
        else:
            consts.add(c)
    return consts


def test_compile_minified_python_file(tmp_path):
    """Compiles minified PEP 263 source to deterministic CHECKED_HASH .pyc without docstrings."""
    src = tmp_path / "latin_mod.py"
    dst_pyc = tmp_path / "out" / "latin_mod.pyc"
    raw = (
        '# -*- coding: latin-1 -*-\n'
        '"""Module doc secret."""\n'
        '# secret comment\n'
        'LABEL = "caf\xe9"\n'
        'def greet():\n'
        '    """Function doc secret."""\n'
        '    return LABEL\n'
    ).encode("latin-1")
    src.write_bytes(raw)

    compile_minified_python_file(str(src), str(dst_pyc), dfile="latin_mod.py")

    pyc_bytes = dst_pyc.read_bytes()
    assert pyc_bytes[:4] == importlib.util.MAGIC_NUMBER
    assert struct.unpack("<I", pyc_bytes[4:8])[0] == 0b11
    code = marshal.loads(pyc_bytes[16:])
    assert code.co_filename == "latin_mod.py"

    consts = _collect_code_consts(code)
    assert "Module doc secret." not in consts
    assert "Function doc secret." not in consts

    ns: dict = {}
    exec(code, ns)  # noqa: S102
    assert ns["LABEL"] == "café"
    assert ns["greet"]() == "café"

    bad_src = tmp_path / "bad.py"
    bad_src.write_text("def broken(:\n    pass\n", encoding="utf-8")
    with pytest.raises(py_compile.PyCompileError):
        compile_minified_python_file(str(bad_src), str(tmp_path / "out" / "bad.pyc"))


# ---------------------------------------------------------------------------
# AST minification & slot-2-only .rpyc tests
# ---------------------------------------------------------------------------


def _collect_pycode_and_pyexpr(obj):
    """Collects reachable PyCode and PyExpr instances from an AST graph."""
    pycodes = []
    pyexprs = []
    seen = set()

    def walk(x):
        if x is None or isinstance(x, (int, float, bool, bytes)):
            return
        if type(x) is str:
            return
        if isinstance(x, renpy.astsupport.PyExpr):
            pyexprs.append(x)
            return
        if id(x) in seen:
            return
        seen.add(id(x))
        if isinstance(x, renpy.ast.PyCode):
            pycodes.append(x)
            return
        if isinstance(x, (list, tuple, set)):
            for item in x:
                walk(item)
        elif isinstance(x, dict):
            for k, v in x.items():
                walk(k)
                walk(v)
        elif isinstance(x, renpy.cslots.CObject):
            for f in type(x)._cslot_fields:
                try:
                    walk(getattr(x, f))
                except AttributeError:
                    pass
        elif type(x).__module__.startswith("renpy.") and hasattr(x, "__dict__"):
            for v in x.__dict__.values():
                walk(v)

    walk(obj)
    return pycodes, pyexprs


def _collect_translate_ids(stmts):
    """Returns (node.name, node.identifier) for all Translate nodes in stmts."""
    ids = []
    seen = set()

    def walk(x):
        if isinstance(x, list):
            for item in x:
                walk(item)
        elif isinstance(x, renpy.ast.Node):
            if id(x) in seen:
                return
            seen.add(id(x))
            if isinstance(x, renpy.ast.Translate):
                ids.append((x.name, x.identifier))
            for f in type(x)._cslot_fields:
                try:
                    walk(getattr(x, f))
                except AttributeError:
                    pass

    walk(stmts)
    return ids


def _make_script() -> Script:
    """Creates a minimal Script instance without scanning the real game."""
    script = Script.__new__(Script)
    script.namemap = {}
    script.all_pycode = []
    script.record_pycode = True
    script.serial = 0
    script.translator = renpy.translation.ScriptTranslator()
    return script


def test_minify_ast_and_slot2_rpyc(tmp_path, mocker):
    """Preserves node names and translation IDs, minifies PyCode/PyExpr, and round-trips slot-2-only .rpyc."""
    rpy_text = (
        "init python:\n"
        '    """Init docstring."""\n'
        "    # init comment\n"
        "    def add_vals(a, b):\n"
        '        """Add docstring."""\n'
        "        return a + b\n"
        "\n"
        "define test_val = (1 +   2)\n"
        "\n"
        "transform test_tf:\n"
        "    alpha (0.5 +   0.5)\n"
        "\n"
        "screen test_scr(x):\n"
        "    $ y = x +   1\n"
        "    if (y >   0):\n"
        '        text "[y]"\n'
        "\n"
        "label start:\n"
        "    python:\n"
        "        # runtime comment\n"
        "        total = add_vals(1,   2)\n"
        '    e "Hello" (what_color = "#fff")\n'
        "    return\n"
    )
    rpy_path = tmp_path / "sample.rpy"
    rpy_path.write_text(rpy_text, encoding="utf-8")

    script = _make_script()
    mocker.patch.object(renpy.game, "script", script)
    mocker.patch.object(renpy.parser, "parse_errors", [])
    slparser = renpy.sl2.slparser
    mocker.patch.dict(
        slparser.statements["screen"].children,
        {
            "$": slparser.statements["$"],
            "if": slparser.statements["if"],
            "text": slparser.statements["text"],
        },
    )
    mocker.patch.dict(
        slparser.statements["if"].children,
        {
            "text": slparser.statements["text"],
        },
    )

    renpy.parser.parsed_expressions = []
    stmts = renpy.parser.parse(str(rpy_path), rpy_text)
    expressions = renpy.parser.parsed_expressions
    renpy.parser.parsed_expressions = []

    assert stmts is not None, renpy.parser.parse_errors
    script.assign_names(stmts, "sample.rpy")
    script.static_transforms(stmts)

    names_before = [s.name for s in stmts]
    tl_before = _collect_translate_ids(stmts)

    minify_ast(stmts, expressions)

    assert [s.name for s in stmts] == names_before
    assert _collect_translate_ids(stmts) == tl_before

    pycodes, pyexprs = _collect_pycode_and_pyexpr(stmts)
    assert pycodes
    for pc in pycodes:
        assert "Init docstring." not in str(pc.source)
        assert "Add docstring." not in str(pc.source)
        assert "init comment" not in str(pc.source)
        assert "runtime comment" not in str(pc.source)
        assert pc.hashcode == (renpy.astsupport.hash32(str(pc.source)) & 0x7FFFFFFF)
        assert pc.col_offset == 0

    assert any(str(pc.source) in ("(1+2)", "1+2") for pc in pycodes)
    assert any(str(e) in ("(0.5+0.5)", "0.5+0.5") for e in pyexprs)
    assert all("   " not in str(e) for e in pyexprs)

    # Write slot-2-only .rpyc using header_index=0 and verify read_rpyc_data loads it cleanly.
    rpyc_path = tmp_path / "sample.rpyc"
    payload = dumps(({"version": renpy.script.script_version, "key": "unlocked", "expressions": expressions}, stmts))
    digest = hashlib.md5(rpy_path.read_bytes() + RPYC_MAGIC).digest()

    with open(rpyc_path, "wb") as f:
        script.write_rpyc_header(f)
        script.write_rpyc_data(f, 2, payload, header_index=0)
        script.write_rpyc_md5(f, digest)

    with open(rpyc_path, "rb") as f:
        assert script.read_rpyc_data(f, 1) is None
        f.seek(0)
        loaded_bytes = script.read_rpyc_data(f, 2)
        assert loaded_bytes is not None
        loaded_data, loaded_stmts = loads(loaded_bytes)

    assert loaded_data["version"] == renpy.script.script_version
    loaded_pycodes, _ = _collect_pycode_and_pyexpr(loaded_stmts)
    assert len(loaded_pycodes) == len(pycodes)
    for pc in loaded_pycodes:
        compile(str(pc.source), "<test>", "eval" if pc.mode == "eval" else "exec")


# ---------------------------------------------------------------------------
# End-to-end CLI compile --minify-output & market package tests
# ---------------------------------------------------------------------------


def _write_mini_project(proj_dir: Path) -> None:
    """Creates a minimal Ren'Py project with .rpy, _ren.py, and .py files."""
    game = proj_dir / "game"
    game.mkdir(parents=True)

    (game / "options.rpy").write_text(
        'define config.name = "MinifyTest"\n'
        'define config.version = "1.0"\n'
        'define build.name = "MinifyTest"\n'
        "init python:\n"
        '    """Options docstring."""\n'
        "    # options comment\n"
        '    build.directory_name = "MinifyTest-1.0"\n'
        '    build.executable_name = "MinifyTest"\n',
        encoding="utf-8",
    )

    (game / "script.rpy").write_text(
        "init python:\n"
        '    """Script docstring."""\n'
        "    # script comment\n"
        "    import helper\n"
        "    RESULT = helper.compute(2,   3)\n"
        "\n"
        "label start:\n"
        "    return\n",
        encoding="utf-8",
    )

    (game / "mod_ren.py").write_text(
        '"""renpy\n'
        "init python:\n"
        '"""\n'
        '"""Mod ren docstring."""\n'
        "# mod ren comment\n"
        "def mod_fn(x):\n"
        '    """Mod fn docstring."""\n'
        "    return x * 2\n",
        encoding="utf-8",
    )

    (game / "helper.py").write_text(
        '"""Helper module docstring."""\n'
        "# helper comment\n"
        "def compute(a, b):\n"
        '    """Compute sum."""\n'
        "    return a + b\n",
        encoding="utf-8",
    )


def test_compile_minify_output_end_to_end(tmp_path, mocker):
    """Runs renpy.py compile --minify-output, checks source immutability, slot-2-only output, and rpyc-only startup."""
    proj = tmp_path / "proj"
    minify_out = tmp_path / "minified"
    _write_mini_project(proj)

    orig_files = {
        name: (proj / "game" / name).read_bytes()
        for name in ("options.rpy", "script.rpy", "mod_ren.py", "helper.py")
    }
    orig_mtimes = {
        name: (proj / "game" / name).stat().st_mtime_ns
        for name in orig_files
    }

    proc = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            str(REPO_ROOT / "renpy.py"),
            str(proj),
            "compile",
            "--minify-output",
            str(minify_out),
        ],
        check=False,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"compile failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    # Source project files must be untouched and no .rpyc or cache should be written in game/.
    for name, content in orig_files.items():
        path = proj / "game" / name
        assert path.read_bytes() == content
        assert path.stat().st_mtime_ns == orig_mtimes[name]

    assert not list((proj / "game").rglob("*.rpyc"))
    assert not (proj / "game" / "cache").exists()

    # Minified .rpyc files must be slot-2-only and free of comments/docstrings.
    script = _make_script()
    mocker.patch.object(renpy.game, "script", script)
    for rpyc_name in ("options.rpyc", "script.rpyc", "mod.rpyc"):
        rpyc_path = minify_out / rpyc_name
        assert rpyc_path.is_file(), f"Missing {rpyc_path}"

        with open(rpyc_path, "rb") as f:
            assert script.read_rpyc_data(f, 1) is None
            f.seek(0)
            raw = script.read_rpyc_data(f, 2)
            assert raw is not None

        _data, stmts = loads(raw)
        pycodes, _ = _collect_pycode_and_pyexpr(stmts)
        joined = "\n".join(str(pc.source) for pc in pycodes)
        assert "docstring" not in joined.lower()
        assert "comment" not in joined.lower()

    assert list((minify_out / "cache").glob("bytecode-*.rpyb"))

    # Assemble an .rpyc + sourceless .pyc game directory and verify Ren'Py boots and quits cleanly.
    rpyc_game = tmp_path / "rpyc_only" / "game"
    shutil.copytree(minify_out, rpyc_game)
    compile_minified_python_file(str(proj / "game" / "helper.py"), str(rpyc_game / "helper.pyc"), dfile="helper.py")
    assert not (rpyc_game / "helper.py").exists()

    run_proc = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            str(REPO_ROOT / "renpy.py"),
            str(tmp_path / "rpyc_only"),
            "quit",
        ],
        check=False,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run_proc.returncode == 0, f"rpyc-only quit failed:\nSTDOUT:\n{run_proc.stdout}\nSTDERR:\n{run_proc.stderr}"


def test_distribute_market_minify_cli(tmp_path):
    """Builds a market package with --minify-market and verifies source exclusion and minification."""
    proj = tmp_path / "dist_proj"
    dest = tmp_path / "dists"
    _write_mini_project(proj)

    orig_script = (proj / "game" / "script.rpy").read_bytes()
    orig_helper = (proj / "game" / "helper.py").read_bytes()

    proc = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            str(REPO_ROOT / "renpy.py"),
            str(REPO_ROOT / "launcher"),
            "distribute",
            "--package",
            "market",
            "--minify-market",
            "--destination",
            str(dest),
            str(proj),
        ],
        check=False,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0 and any(
        msg in (proc.stdout + proc.stderr)
        for msg in ("No such file or directory", "FileNotFoundError", "lib/py3-")
    ):
        pytest.skip(f"SDK platform binaries unavailable for full market distribute: {proc.stderr[-300:]}")

    assert proc.returncode == 0, f"distribute failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    # Source files untouched.
    assert (proj / "game" / "script.rpy").read_bytes() == orig_script
    assert (proj / "game" / "helper.py").read_bytes() == orig_helper

    zips = list(dest.glob("*-market.zip"))
    assert len(zips) == 1

    with zipfile.ZipFile(zips[0], "r") as zf:
        names = set(zf.namelist())
        assert "game/script.rpy" not in names
        assert "game/mod_ren.py" not in names
        assert "game/options.rpy" not in names
        assert "game/script.rpyc" in names
        assert "game/mod.rpyc" in names
        assert "game/helper.py" not in names
        assert "game/helper.pyc" in names

        helper_pyc = zf.read("game/helper.pyc")
        assert helper_pyc[:4] == importlib.util.MAGIC_NUMBER
        assert struct.unpack("<I", helper_pyc[4:8])[0] == 0b11
        helper_code = marshal.loads(helper_pyc[16:])
        helper_consts = _collect_code_consts(helper_code)
        assert "Helper module docstring." not in helper_consts
        assert "Compute sum." not in helper_consts
        ns: dict = {}
        exec(helper_code, ns)  # noqa: S102
        assert ns["compute"](2, 3) == 5

        rpyc_tmp = tmp_path / "extracted_script.rpyc"
        rpyc_tmp.write_bytes(zf.read("game/script.rpyc"))

    script = _make_script()
    with open(rpyc_tmp, "rb") as f:
        assert script.read_rpyc_data(f, 1) is None
        f.seek(0)
        assert script.read_rpyc_data(f, 2) is not None


def test_minify_ast_preserves_rest_string_literals(tmp_path, mocker):
    """Rest-of-line expressions tagged as exec by lexer.rest() keep string literals and avoid trailing newlines."""
    rpy_text = (
        "screen s():\n"
        '    default shield = "closed"\n'
        "    default mode = None\n"
        '    default label = "hello  world"  # comment\n'
        "\n"
        "label l:\n"
        '    return "done"  # comment\n'
    )
    rpy_path = tmp_path / "rest_expr.rpy"
    rpy_path.write_text(rpy_text, encoding="utf-8")

    script = _make_script()
    mocker.patch.object(renpy.game, "script", script)
    mocker.patch.object(renpy.parser, "parse_errors", [])
    slparser = renpy.sl2.slparser
    mocker.patch.dict(
        slparser.statements["screen"].children,
        {"default": slparser.statements["default"]},
    )

    renpy.parser.parsed_expressions = []
    stmts = renpy.parser.parse(str(rpy_path), rpy_text)
    expressions = renpy.parser.parsed_expressions
    renpy.parser.parsed_expressions = []

    assert stmts is not None, renpy.parser.parse_errors
    script.assign_names(stmts, "rest_expr.rpy")
    script.static_transforms(stmts)
    minify_ast(stmts, expressions)

    defaults: dict[str, str] = {}
    returns: list[str] = []

    def walk(obj):
        if isinstance(obj, renpy.sl2.slast.SLDefault):
            defaults[obj.variable] = str(obj.expression)
        elif isinstance(obj, renpy.ast.Return) and obj.expression is not None:
            returns.append(str(obj.expression))
        elif isinstance(obj, list):
            for item in obj:
                walk(item)
        elif isinstance(obj, (renpy.ast.Init, renpy.ast.Label)):
            walk(obj.block)
        elif isinstance(obj, renpy.ast.Screen):
            walk(obj.screen)
        elif isinstance(obj, renpy.sl2.slast.SLScreen):
            walk(obj.children)

    walk(stmts)

    assert defaults == {
        "shield": '"closed"',
        "mode": "None",
        "label": '"hello  world"',
    }
    assert returns == ['"done"']
    for expr in [*defaults.values(), *returns]:
        compile(expr, "<test>", "eval")
