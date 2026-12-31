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

import importlib.abc
import importlib.machinery
import importlib.resources.abc
import importlib.util
import io
import marshal
import os
import pathlib
import struct
import sys
import types
import unicodedata
from collections.abc import Callable
from typing import NamedTuple

import renpy
from renpy.loader import TreeEntry

PREFER_LOADER: bool = False
"This can be set to True to prefer the Ren'Py loader for Python imports, for testing purposes."

if PREFER_LOADER:
    print("Using Ren'Py loader for Python imports.")

# Package Resources


class RenpyPath(importlib.resources.abc.Traversable):
    """
    A class that represents a traversable resource in a Ren'Py package.
    """

    path: str
    "The path to the resource, relative to the game directory."

    tree: TreeEntry | None
    "The tree structure of the resource, or None if it is a file."

    def __init__(self, path: str, tree: TreeEntry | None):
        self.path = path
        self.tree = tree

    @property
    def name(self) -> str:
        return self.path.rpartition("/")[2]

    def iterdir(self):
        if not isinstance(self.tree, dict):
            raise NotADirectoryError(f"Not a directory: {self.path}")

        for name, entry in self.tree.items():
            yield RenpyPath(self.path + "/" + name, entry)

    def is_dir(self) -> bool:
        return isinstance(self.tree, dict)

    def is_file(self) -> bool:
        return self.tree is True

    def __truediv__(self, other: str) -> "RenpyPath":
        path = f"{self.path}/{other}"

        if isinstance(self.tree, dict):
            return RenpyPath(path, self.tree.get(other, None))
        else:
            return RenpyPath(path, None)

    def joinpath(self, *args: str) -> "RenpyPath":
        rv = self

        for i in args:
            for j in i.strip("/").split("/"):
                rv = rv / j

        return rv

    def open(self, mode: str = "r", *args, **kwargs) -> io.BufferedReader | io.TextIOWrapper:  # type:ignore[reportIncompatibleMethodOverride]
        """
        Opens the resource for reading.
        """
        if not self.is_file():
            raise NotADirectoryError(f"Not a file: {self.path}")

        f = renpy.loader.load(self.path)

        if mode == "r":
            return io.TextIOWrapper(f, *args, **kwargs)
        else:
            return f

    def read_text(self, encoding=None) -> str:
        with self.open("r", encoding=encoding) as f:
            assert isinstance(f, io.TextIOWrapper)
            return f.read()

    def read_bytes(self) -> bytes:
        with self.open("rb") as f:
            assert isinstance(f, io.BufferedReader)
            return f.read()


class RenpyResourceReader(importlib.resources.abc.TraversableResources):
    def __init__(self, path: str):
        self.path = path

    def files(self) -> importlib.resources.abc.Traversable:
        """
        Returns a Traversable object representing the resource.
        """

        # A module at the top of the game directory has "$game" as its package directory.
        if self.path != "$game" and not self.path.startswith("$game/"):
            return pathlib.Path(self.path)

        path = self.path[6:]

        rv = RenpyPath("", renpy.loader.tree)  # type:ignore[reportAbstractUsage]

        for i in path.split("/"):
            if i:
                rv = rv / i

        return rv


# Bytecode helpers


def _get_pycache_suffix() -> str | None:
    cache_tag = sys.implementation.cache_tag
    if not cache_tag:
        return None

    if sys.flags.optimize:
        return f".{cache_tag}.opt-{sys.flags.optimize}.pyc"

    return f".{cache_tag}.pyc"


def _get_check_hash_based_pycs() -> str:
    # Imported lazily so renpy.Backup does not try to pickle a built-in module.
    import _imp

    return getattr(_imp, "check_hash_based_pycs", "default")


# Module Loading
class RenpyImporter(importlib.abc.MetaPathFinder, importlib.abc.InspectLoader):
    """
    A meta-path importer, that tries to load pure Python modules from the places
    where Ren'Py searches for data files.
    """

    def __init__(self):
        self.prefixes: list[str] = []
        "List of prefixes where modules can be found."

        self._finder_cache: dict[str, RenpyImporter._ModuleInfo] | None = None
        """
        A dict from module name to module info of that module for all paths that
        can be loaded with this importer.
        """

    def add_prefix(self, prefix: str):
        if prefix and not prefix.endswith("/"):
            prefix = prefix + "/"

        if prefix in self.prefixes:
            return

        self.prefixes.append(prefix)
        self.invalidate_caches()

    class _ModuleInfo(NamedTuple):
        filename: str
        is_package: bool
        is_namespace: bool
        source_filename: str | None = None
        bytecode_filenames: tuple[str, ...] = ()

    def _cache_entries(self) -> dict[str, _ModuleInfo]:
        if self._finder_cache is not None:
            return self._finder_cache

        if not renpy.loader.game_files:
            renpy.loader.scandirfiles()

        pycache_suffix = _get_pycache_suffix()
        sources: dict[tuple[str, str], str] = {}
        pycache_pycs: dict[tuple[str, str], str] = {}
        sibling_pycs: dict[tuple[str, str], str] = {}

        for _, fn in renpy.loader.game_files:
            dir_path, _, basename = fn.rpartition("/")
            dir_parts = dir_path.split("/") if dir_path else []

            if fn.endswith(".py") and not fn.endswith("_ren.py"):
                if "__pycache__" in dir_parts:
                    continue
                stem = basename[:-3]
                if stem:
                    sources[(dir_path, stem)] = fn
            elif (
                pycache_suffix is not None
                and dir_parts
                and dir_parts[-1] == "__pycache__"
                and "__pycache__" not in dir_parts[:-1]
            ):
                if basename.endswith(pycache_suffix):
                    stem = basename[: -len(pycache_suffix)]
                    if stem and not stem.endswith("_ren") and "." not in stem:
                        parent_dir = "/".join(dir_parts[:-1])
                        pycache_pycs[(parent_dir, stem)] = fn
            elif fn.endswith(".pyc") and not fn.endswith("_ren.pyc"):
                if "__pycache__" in dir_parts:
                    continue
                stem = basename[:-4]
                if stem and "." not in stem:
                    sibling_pycs[(dir_path, stem)] = fn

        # PEP 3147: orphaned __pycache__/*.pyc files do not expose modules or namespaces.
        all_keys = sources.keys() | sibling_pycs.keys()
        cache: dict[str, RenpyImporter._ModuleInfo] = {}

        def make_module_info(key: tuple[str, str], is_package: bool) -> RenpyImporter._ModuleInfo:
            source = sources.get(key)
            candidates: list[str] = []
            if source is not None and key in pycache_pycs:
                candidates.append(pycache_pycs[key])
            if key in sibling_pycs:
                candidates.append(sibling_pycs[key])
            bytecodes = tuple(candidates)
            primary = source if source is not None else bytecodes[0]
            return RenpyImporter._ModuleInfo(primary, is_package, False, source, bytecodes)

        # 1. Namespace packages (lowest precedence).
        for dir_path, _stem in all_keys:
            cur = dir_path
            while cur:
                if (cur, "__init__") not in all_keys:
                    cache[cur.replace("/", ".")] = RenpyImporter._ModuleInfo(cur + "/", True, True)
                cur = cur.rpartition("/")[0]

        # 2. Regular modules.
        for key in all_keys:
            dir_path, stem = key
            if dir_path and stem == "__init__":
                continue
            mod_name = f"{dir_path.replace('/', '.')}.{stem}" if dir_path else stem
            cache[mod_name] = make_module_info(key, False)

        # 3. Real packages (highest precedence).
        for key in all_keys:
            dir_path, stem = key
            if dir_path and stem == "__init__":
                cache[dir_path.replace("/", ".")] = make_module_info(key, True)

        self._finder_cache = cache
        return cache

    def _get_module_info(self, fullname: str) -> _ModuleInfo | None:
        cache_entries = self._cache_entries()

        for prefix in self.prefixes:
            prefix = prefix.replace("/", ".")
            if rv := cache_entries.get(prefix + fullname):
                return rv

        return None

    def _resolve_path(self, filename: str) -> str:
        resolved = renpy.loader.transpath(filename)

        if PREFER_LOADER:
            resolved = None

        if resolved is None:
            resolved = "$game/" + filename

        return resolved

    def _get_source_disk_path(self, source_filename: str) -> str | None:
        if renpy.config.force_archives or renpy.config.file_open_callback or renpy.config.search_prefixes != [""]:
            return None

        if renpy.config.renamed_files:
            lower_name = unicodedata.normalize("NFC", source_filename.lower())
            if lower_name in renpy.config.renamed_files:
                return None

        return renpy.loader.transpath(source_filename)

    def _load_bytecode(
        self,
        fullname: str,
        pyc_filename: str,
        source_filename: str | None,
        get_source_bytes: Callable[[], bytes],
    ) -> types.CodeType | None:
        def fail(reason: str, exc: BaseException | None = None) -> None:
            if source_filename is None:
                if exc is not None:
                    raise ImportError(reason, name=fullname, path=pyc_filename) from exc
                raise ImportError(reason, name=fullname, path=pyc_filename)

        try:
            with renpy.loader.load(pyc_filename, tl=False) as f:
                pyc_data = f.read()
        except OSError as e:
            return fail(f"could not read bytecode for {fullname!r}", e)

        if len(pyc_data) < 16:
            return fail(f"truncated bytecode in {fullname!r}")

        if pyc_data[:4] != importlib.util.MAGIC_NUMBER:
            return fail(f"bad magic number in {fullname!r}: {pyc_data[:4]!r}")

        flags = struct.unpack("<I", pyc_data[4:8])[0]
        if (flags & ~0b11) != 0 or (flags & 0b11) == 0b10:
            return fail(f"invalid bytecode flags in {fullname!r}: {flags:#x}")

        if source_filename is not None:
            if flags & 1:
                mode = _get_check_hash_based_pycs()
                check_source = (mode == "always") or (mode == "default" and bool(flags & 2))
                if check_source:
                    source_bytes = get_source_bytes()
                    if pyc_data[8:16] != importlib.util.source_hash(source_bytes):
                        return None
                else:
                    if source_path := self._get_source_disk_path(source_filename):
                        renpy.loader.add_auto(source_path)
            else:
                source_path = self._get_source_disk_path(source_filename)
                if source_path is None:
                    return None
                try:
                    st = os.stat(source_path)
                except OSError:
                    return None
                pyc_mtime, pyc_size = struct.unpack("<II", pyc_data[8:16])
                if (int(st.st_mtime) & 0xFFFFFFFF) != pyc_mtime or (st.st_size & 0xFFFFFFFF) != pyc_size:
                    return None
                renpy.loader.add_auto(source_path)

        try:
            code = marshal.loads(pyc_data[16:])
        except (EOFError, ValueError, TypeError) as e:
            return fail(f"invalid bytecode in {fullname!r}", e)

        if not isinstance(code, types.CodeType):
            return fail(f"bytecode in {fullname!r} is not a code object")

        return code

    # MetaPathFinder interface
    def invalidate_caches(self):
        self._finder_cache = None

    def find_spec(self, fullname, path, target=None):
        if module_info := self._get_module_info(fullname):
            spec = importlib.machinery.ModuleSpec(
                name=fullname,
                loader=self,
                is_package=module_info.is_package,
            )

            spec.has_location = True

            filename = self._resolve_path(module_info.filename)

            if module_info.is_namespace:
                spec.submodule_search_locations = [filename]

            elif module_info.is_package:
                spec.submodule_search_locations = [filename.rpartition("/")[0]]

            if not module_info.is_namespace:
                spec.origin = filename
                if module_info.bytecode_filenames:
                    spec.cached = self._resolve_path(module_info.bytecode_filenames[0])
                elif module_info.source_filename is not None:
                    spec.cached = filename + "c"
                else:
                    spec.cached = filename

            return spec

    def get_resource_reader(self, fullname: str) -> RenpyResourceReader | None:
        if module_info := self._get_module_info(fullname):
            filename = self._resolve_path(module_info.filename)

            if module_info.is_namespace:
                return RenpyResourceReader(filename)
            else:
                # For non-namespace modules, we return a reader for the package directory.
                package_dir = filename.rpartition("/")[0]
                return RenpyResourceReader(package_dir)

    # InspectLoader interface
    def is_package(self, fullname: str) -> bool:
        if module_info := self._get_module_info(fullname):
            return module_info.is_package
        else:
            raise ImportError

    def get_source(self, fullname: str) -> str | None:
        module_info = self._get_module_info(fullname)
        if module_info is None:
            raise ImportError

        if module_info.is_namespace or module_info.source_filename is None:
            return None

        with renpy.loader.load(module_info.source_filename, tl=False) as f:
            bindata = f.read()

        return importlib.util.decode_source(bindata)

    def get_code(self, fullname: str):
        module_info = self._get_module_info(fullname)
        if module_info is None:
            raise ImportError

        if module_info.is_namespace:
            return compile("", module_info.filename, "exec", dont_inherit=True)

        source_bytes: bytes | None = None

        def get_source_bytes() -> bytes:
            nonlocal source_bytes
            if source_bytes is None:
                assert module_info.source_filename is not None
                with renpy.loader.load(module_info.source_filename, tl=False) as f:
                    source_bytes = f.read()
            return source_bytes

        for pyc_filename in module_info.bytecode_filenames:
            code = self._load_bytecode(fullname, pyc_filename, module_info.source_filename, get_source_bytes)
            if code is not None:
                return code

        if module_info.source_filename is None:
            raise ImportError(f"cannot load bytecode for {fullname!r}", name=fullname)

        return self.source_to_code(get_source_bytes(), module_info.source_filename)

    def get_data(self, path: str):
        path = path.replace("\\", "/")

        if path.startswith("$game/"):
            path = path[6:]

            try:
                return renpy.loader.load(path, tl=False).read()
            except Exception as e:
                raise OSError(f"Could not open {path!r}.") from e

        else:
            with open(path, "rb") as f:
                return f.read()


meta_backup = []


def add_python_directory(path: str):
    """
    :doc: other

    Adds `path` to the list of paths searched for Python modules and packages.
    The path should be a string relative to the game directory. This must be
    called before an import statement.
    """

    for importer in sys.meta_path:
        if isinstance(importer, RenpyImporter):
            importer.add_prefix(path)


def init_importer():
    meta_backup[:] = sys.meta_path

    sys.meta_path.insert(0, RenpyImporter())

    add_python_directory("python-packages/")
    add_python_directory("")


def quit_importer():
    sys.meta_path[:] = meta_backup
