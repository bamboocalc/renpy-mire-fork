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

# Compiler-stage Python and AST minification for market distribution builds.

import ast
import io
import os
import py_compile
import tempfile
import textwrap
import tokenize
from typing import Any, Literal

import renpy

# Operator pairs that would merge into a different token if emitted without a space.
_MERGEABLE_OPS = frozenset({
    "==", "!=", "<=", ">=", "//", "**", "<<", ">>",
    "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "@=",
    ":=", "->", "..", "//=", "**=", "<<=", ">>=",
})

_WORD_TYPES = frozenset(
    t for t in (
        tokenize.NAME,
        tokenize.NUMBER,
        getattr(tokenize, "SOFT_KEYWORD", None),
        getattr(tokenize, "ASYNC", None),
        getattr(tokenize, "AWAIT", None),
    )
    if t is not None
)

_STRING_START_TYPES = frozenset(
    t for t in (
        tokenize.STRING,
        getattr(tokenize, "FSTRING_START", None),
    )
    if t is not None
)

_FSTRING_START = getattr(tokenize, "FSTRING_START", None)
_FSTRING_END = getattr(tokenize, "FSTRING_END", None)


def _needs_space(prev_type: int, prev_str: str, cur_type: int, cur_str: str) -> bool:
    """
    Returns True if a single space is required between two adjacent tokens on
    the same logical line to preserve tokenization.
    """

    if prev_type in _WORD_TYPES:
        if cur_type in _WORD_TYPES:
            return True
        if cur_type in _STRING_START_TYPES and cur_str and cur_str[0].isalpha():
            return True

    if prev_type == tokenize.NUMBER and cur_str == ".":
        return True

    return prev_type == tokenize.OP and cur_type == tokenize.OP and (prev_str + cur_str) in _MERGEABLE_OPS


def _byte_to_char_col(encoded_lines: list[bytes], lineno: int, byte_col: int) -> int:
    """
    Converts a 1-indexed line number and UTF-8 byte column offset (as reported
    by ``ast``) into a character column offset (as reported by ``tokenize``).
    """

    return len(encoded_lines[lineno - 1][:byte_col].decode("utf-8"))


def _find_docstring_spans(
    source: str,
) -> tuple[list[tuple[tuple[int, int], tuple[int, int]]], list[tuple[tuple[int, int], tuple[int, int]]]]:
    """
    Parses ``source`` and locates module, function, async function, and class
    docstring spans as ``((start_line, start_char_col), (end_line, end_char_col))``.

    Returns ``(drop_spans, pass_spans)``. Docstrings that are the sole statement
    of a function or class body go into ``pass_spans`` so they can be replaced
    with ``pass``; all others (including module-only docstrings) go into
    ``drop_spans``.
    """

    tree = ast.parse(source)
    encoded_lines = [line.encode("utf-8") for line in source.splitlines(keepends=True)]

    drop_spans: list[tuple[tuple[int, int], tuple[int, int]]] = []
    pass_spans: list[tuple[tuple[int, int], tuple[int, int]]] = []

    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue

        if not node.body:
            continue

        first = node.body[0]
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
            and first.end_lineno is not None
            and first.end_col_offset is not None
        ):
            start = (first.lineno, _byte_to_char_col(encoded_lines, first.lineno, first.col_offset))
            end = (first.end_lineno, _byte_to_char_col(encoded_lines, first.end_lineno, first.end_col_offset))

            if len(node.body) == 1 and not isinstance(node, ast.Module):
                pass_spans.append((start, end))
            else:
                drop_spans.append((start, end))

    return drop_spans, pass_spans


def _normalize_block(source: str) -> str:
    """
    Strips leading/trailing whitespace-only lines and dedents a Python block.
    """

    lines = source.splitlines(keepends=True)

    start = 0
    while start < len(lines) and not lines[start].strip():
        start += 1

    end = len(lines)
    while end > start and not lines[end - 1].strip():
        end -= 1

    return textwrap.dedent("".join(lines[start:end]))


def _line_start_offsets(source: str) -> list[int]:
    """
    Returns a list mapping 0-indexed line numbers to their starting character
    offset within ``source``.
    """

    offsets = []
    pos = 0
    for line in source.splitlines(keepends=True):
        offsets.append(pos)
        pos += len(line)
    return offsets


def minify_python(
    source: str,
    mode: Literal["eval", "exec", "hide"] = "exec",
    strip_docstrings: bool = True,
) -> str:
    """
    Removes comments, optional docstrings, blank lines, and unnecessary
    whitespace/indentation from Python source code.

    Falls back to returning ``source`` unchanged if parsing or tokenization
    fails or if the minified output fails syntax validation.
    """

    if not source or not source.strip():
        return "" if mode != "eval" else source

    if mode == "eval":
        strip_docstrings = False
        work = source.strip()

        if "\n" in work:
            try:
                ast.parse(work, mode="eval")
            except SyntaxError:
                try:
                    ast.parse(f"({work})", mode="eval")
                except SyntaxError:
                    return source
    else:
        work = _normalize_block(source)
        if not work:
            return ""

    drop_map: dict[tuple[int, int], tuple[int, int]] = {}
    pass_map: dict[tuple[int, int], tuple[int, int]] = {}

    if strip_docstrings and mode != "eval":
        try:
            drop_spans, pass_spans = _find_docstring_spans(work)
        except SyntaxError:
            return source

        for start, end in drop_spans:
            drop_map[start] = end

        for start, end in pass_spans:
            pass_map[start] = end

    line_starts = _line_start_offsets(work)

    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(work).readline))
    except (tokenize.TokenError, IndentationError):
        return source

    out: list[str] = []
    indent_level = 0
    line_has_token = False
    prev_type: int | None = None
    prev_str = ""

    # PEP 701 f-string tracking: slice raw source verbatim so escaped braces,
    # debug expressions, format specs, and nested/multiline f-strings survive.
    fstring_depth = 0
    fstring_start: tuple[int, int] | None = None

    # Active docstring span tracking.
    active_end: tuple[int, int] | None = None
    active_is_pass = False
    just_dropped_stmt = False

    def emit(tok_type: int, tok_str: str) -> None:
        nonlocal line_has_token, prev_type, prev_str

        if not line_has_token:
            if indent_level:
                out.append(" " * indent_level)
            line_has_token = True
        elif prev_type is not None and _needs_space(prev_type, prev_str, tok_type, tok_str):
            out.append(" ")

        out.append(tok_str)
        prev_type = tok_type
        prev_str = tok_str

    for tok in tokens:
        tok_type = tok.type
        tok_str = tok.string
        tok_start = tok.start
        tok_end = tok.end

        # Skip trivia tokens.
        if tok_type in (tokenize.ENCODING, tokenize.COMMENT, tokenize.NL, tokenize.ENDMARKER):
            continue

        # Handle raw f-string accumulation.
        if fstring_depth > 0:
            if tok_type == _FSTRING_START:
                fstring_depth += 1
            elif tok_type == _FSTRING_END:
                fstring_depth -= 1
                if fstring_depth == 0 and fstring_start is not None:
                    start_off = line_starts[fstring_start[0] - 1] + fstring_start[1]
                    end_off = line_starts[tok_end[0] - 1] + tok_end[1]
                    raw_fstr = work[start_off:end_off]
                    fstring_start = None
                    emit(_FSTRING_START, raw_fstr)
            continue

        # Track remaining tokens inside an active docstring span.
        if active_end is not None:
            if tok_start < active_end:
                continue
            active_end = None
            if not active_is_pass:
                just_dropped_stmt = True
            active_is_pass = False

        # Drop trailing semicolon immediately after a dropped docstring statement.
        if just_dropped_stmt:
            just_dropped_stmt = False
            if tok_type == tokenize.OP and tok_str == ";":
                continue

        if tok_type == tokenize.INDENT:
            indent_level += 1
            continue

        if tok_type == tokenize.DEDENT:
            indent_level -= 1
            continue

        if tok_type == tokenize.NEWLINE:
            if line_has_token:
                out.append("\n")
                line_has_token = False
                prev_type = None
                prev_str = ""
            continue

        # Check docstring spans only when the token at the span start is a STRING
        # (guards against parenthesized expressions like ("doc")).
        if tok_type == tokenize.STRING:
            if tok_start in drop_map:
                span_end = drop_map[tok_start]
                if tok_end < span_end:
                    active_end = span_end
                    active_is_pass = False
                else:
                    just_dropped_stmt = True
                continue

            if tok_start in pass_map:
                span_end = pass_map[tok_start]
                emit(tokenize.NAME, "pass")
                if tok_end < span_end:
                    active_end = span_end
                    active_is_pass = True
                continue

        # Enter PEP 701 f-string verbatim slicing mode.
        if _FSTRING_START is not None and tok_type == _FSTRING_START:
            fstring_depth = 1
            fstring_start = tok_start
            continue

        emit(tok_type, tok_str)

    result = "".join(out)
    if mode == "eval":
        result = result.rstrip("\n")

    if not result:
        return "" if mode != "eval" else source

    # Defensive syntax check before returning minified code.
    check_mode = "eval" if mode == "eval" else "exec"
    try:
        compile(result, "<minify>", check_mode, ast.PyCF_ONLY_AST)
    except SyntaxError:
        return source

    return result


def minify_python_file(src_path: str, dst_path: str) -> None:
    """
    Reads a Python source file (honoring PEP 263 encoding cookies), minifies it
    with docstrings stripped, and writes the UTF-8 result to ``dst_path``.
    """

    with tokenize.open(src_path) as f:
        source = f.read()

    minified = minify_python(source, mode="exec", strip_docstrings=True)

    parent = os.path.dirname(dst_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    with open(dst_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(minified)


def compile_minified_python_file(
    src_path: str,
    dst_pyc_path: str,
    dfile: str | None = None,
    minified_py_path: str | None = None,
) -> None:
    """
    Minifies a Python source file and compiles it into a deterministic PEP 552
    ``CHECKED_HASH`` ``.pyc`` file at ``dst_pyc_path``.

    If ``minified_py_path`` is provided, the minified source is kept there;
    otherwise a temporary file in ``dst_pyc_path``'s parent directory is used
    and removed after compilation.
    """

    parent = os.path.dirname(dst_pyc_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    temp_py_path: str | None = None
    if minified_py_path is not None:
        py_path = minified_py_path
    else:
        fd, temp_py_path = tempfile.mkstemp(suffix=".py", dir=parent or None)
        os.close(fd)
        py_path = temp_py_path

    try:
        minify_python_file(src_path, py_path)
        py_compile.compile(
            py_path,
            cfile=dst_pyc_path,
            dfile=dfile,
            doraise=True,
            optimize=0,
            invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH,
        )
    finally:
        if temp_py_path is not None:
            try:
                os.unlink(temp_py_path)
            except OSError:
                pass


def _is_eval_expr(source: str) -> bool:
    """
    Returns True if ``source`` parses as a single Python expression.
    """

    work = source.strip()
    if not work:
        return False

    try:
        ast.parse(work, mode="eval")
        return True
    except SyntaxError:
        if "\n" in work:
            try:
                ast.parse(f"({work})", mode="eval")
                return True
            except SyntaxError:
                return False
        return False


def minify_ast(
    stmts: list[Any],
    expressions: list[tuple[Any, str]] | None = None,
) -> None:
    """
    Minifies all ``PyCode`` and ``PyExpr`` objects reachable from ``stmts`` and
    ``expressions`` in place.

    Should be called after ``merge_names`` and ``static_transforms`` so save
    compatibility node names and translation IDs remain unchanged.
    """

    context_map: dict[int, str] = {}
    if expressions is not None:
        for expr, ctx in expressions:
            context_map[id(expr)] = ctx

    pyexpr_cache: dict[int, renpy.astsupport.PyExpr] = {}
    seen: set[int] = set()

    def minify_pyexpr(obj: renpy.astsupport.PyExpr) -> renpy.astsupport.PyExpr:
        obj_id = id(obj)
        cached = pyexpr_cache.get(obj_id)
        if cached is not None:
            return cached

        raw = str(obj)
        # lexer.rest() tags rest-of-line expressions (SLDefault, Return) as "exec";
        # never strip string literals as docstrings on PyExpr values.
        if context_map.get(obj_id) == "exec" and not _is_eval_expr(raw):
            minified = minify_python(raw, mode="exec", strip_docstrings=False)
        else:
            minified = minify_python(raw, mode="eval", strip_docstrings=False)

        if minified != raw:
            rv = renpy.astsupport.PyExpr(
                minified,
                obj.filename,
                obj.linenumber,
                obj.py,
                renpy.astsupport.hash32(minified),
                0,
            )
        else:
            rv = obj

        pyexpr_cache[obj_id] = rv
        return rv

    def walk(obj: Any) -> Any:
        if obj is None:
            return obj

        obj_type = type(obj)
        if obj_type is str or obj_type is int or obj_type is float or obj_type is bool or obj_type is bytes:
            return obj

        if isinstance(obj, renpy.astsupport.PyExpr):
            return minify_pyexpr(obj)

        obj_id = id(obj)
        if obj_id in seen:
            return obj
        seen.add(obj_id)

        if isinstance(obj, renpy.ast.PyCode):
            raw = str(obj.source)
            minified = minify_python(raw, mode=obj.mode, strip_docstrings=(obj.mode != "eval"))
            if minified != raw:
                if isinstance(obj.source, renpy.astsupport.PyExpr):
                    obj.source = renpy.astsupport.PyExpr(
                        minified,
                        obj.source.filename,
                        obj.source.linenumber,
                        obj.source.py,
                        renpy.astsupport.hash32(minified),
                        0,
                    )
                else:
                    obj.source = minified

                obj.hashcode = renpy.astsupport.hash32(minified)
                obj.col_offset = 0
            return obj

        if isinstance(obj, list):
            for i in range(len(obj)):
                v = obj[i]
                nv = walk(v)
                if nv is not v:
                    obj[i] = nv
            return obj

        if isinstance(obj, tuple):
            changed = False
            new_items = []
            for v in obj:
                nv = walk(v)
                if nv is not v:
                    changed = True
                new_items.append(nv)
            if changed:
                if hasattr(obj, "_fields"):
                    return obj_type(*new_items)
                return tuple(new_items)
            return obj

        if isinstance(obj, dict):
            changed = False
            new_items = []
            for k, v in obj.items():
                nk = walk(k)
                nv = walk(v)
                if nk is not k or nv is not v:
                    changed = True
                new_items.append((nk, nv))
            if changed:
                obj.clear()
                obj.update(new_items)
            return obj

        if isinstance(obj, set):
            changed = False
            new_items = []
            for v in obj:
                nv = walk(v)
                if nv is not v:
                    changed = True
                new_items.append(nv)
            if changed:
                obj.clear()
                obj.update(new_items)
            return obj

        if isinstance(obj, renpy.cslots.CObject):
            for field in obj_type._cslot_fields:
                try:
                    val = getattr(obj, field)
                except AttributeError:
                    continue
                nv = walk(val)
                if nv is not val:
                    setattr(obj, field, nv)

            if hasattr(obj, "__dict__"):
                for k, val in list(obj.__dict__.items()):
                    nv = walk(val)
                    if nv is not val:
                        setattr(obj, k, nv)

            return obj

        if obj_type.__module__.startswith("renpy."):
            if hasattr(obj, "__dict__"):
                for k, val in list(obj.__dict__.items()):
                    nv = walk(val)
                    if nv is not val:
                        setattr(obj, k, nv)

            for cls in obj_type.__mro__:
                slots = cls.__dict__.get("__slots__")
                if not slots:
                    continue
                if isinstance(slots, str):
                    slots = (slots,)
                for slot in slots:
                    if slot in ("__dict__", "__weakref__"):
                        continue
                    try:
                        val = getattr(obj, slot)
                    except AttributeError:
                        continue
                    nv = walk(val)
                    if nv is not val:
                        setattr(obj, slot, nv)

        return obj

    walk(stmts)

    if expressions is not None:
        for i in range(len(expressions)):
            expr, ctx = expressions[i]
            new_expr = walk(expr)
            if new_expr is not expr:
                expressions[i] = (new_expr, ctx)
