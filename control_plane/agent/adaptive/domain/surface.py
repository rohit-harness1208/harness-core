"""What tool code may touch: the standard-library surface, as data.

Two layers read it. The static gate refuses source that imports anything
outside ``STDLIB_PURE`` or names a ``FORBIDDEN_ATTRS`` member. The executor's
harness enforces the same at run time: an import guard that serves only these
modules, and *proxies* that expose only their public, non-module names, minus
``HIDDEN``. The proxies exist because an allowed module is a door to every
module it imports itself (``uuid.os``, ``typing.sys``, ``json.codecs``): the AST
check alone can not enumerate them, so the run-time view does not contain them.

Pure data, standard library only.
"""

from __future__ import annotations

STDLIB_PURE = frozenset(
    {
        "json", "math", "re", "datetime", "time", "statistics", "itertools",
        "functools", "collections", "collections.abc", "decimal", "fractions",
        "string", "textwrap", "html", "typing", "dataclasses", "enum", "uuid",
        "random", "hashlib", "base64", "copy", "operator", "unicodedata",
        "urllib.parse", "calendar", "heapq", "bisect", "difflib", "csv",
        "zoneinfo", "numbers", "secrets", "binascii", "struct",
    }
)  # fmt: skip

#: Public names of an allowed module that are still dangerous: dynamic attribute
#: access (``attrgetter``), evaluation of annotation strings (``get_type_hints``,
#: ``ForwardRef``, ``singledispatch`` resolve them), host processes (``uuid1``
#: and ``getnode`` shell out), host files (``zoneinfo`` search path).
HIDDEN: dict[str, frozenset[str]] = {
    "operator": frozenset({"attrgetter", "methodcaller"}),
    "typing": frozenset(
        {"get_type_hints", "ForwardRef", "evaluate_forward_ref", "get_overloads"}
    ),
    "functools": frozenset({"singledispatch", "singledispatchmethod"}),
    "uuid": frozenset({"getnode", "uuid1"}),
    "zoneinfo": frozenset({"reset_tzpath", "available_timezones", "TZPATH"}),
    "string": frozenset({"Formatter"}),
}  # fmt: skip

#: Attribute names refused wherever they appear (modules reachable through an
#: allowed module, interpreter internals, dangerous callables).
FORBIDDEN_MODULE_ATTRS = frozenset(
    {
        "os", "sys", "builtins", "subprocess", "socket", "io", "codecs", "types",
        "importlib", "ctypes", "threading", "shutil", "pathlib", "tempfile",
        "inspect", "gc", "signal", "multiprocessing", "warnings", "locale",
        "posix", "nt", "linecache", "traceback", "weakref", "contextlib",
    }
)  # fmt: skip
FORBIDDEN_ATTRS = frozenset(
    {
        "f_globals", "f_locals", "f_back", "f_builtins", "gi_frame", "gi_code",
        "cr_frame", "cr_code", "ag_frame", "tb_frame", "tb_next", "mro",
        "func_globals", "format_map", "Formatter", "system", "popen",
        "attrgetter", "methodcaller", "get_type_hints", "ForwardRef",
        "evaluate_forward_ref", "singledispatch", "singledispatchmethod",
        "getnode", "uuid1", "reset_tzpath", "available_timezones",
    }
    | FORBIDDEN_MODULE_ATTRS
)  # fmt: skip
#: Single-underscore attributes that are public API (namedtuple, enum).
PRIVATE_OK = frozenset(
    {"_asdict", "_replace", "_fields", "_make", "_field_defaults", "_value_", "_name_"}
)

#: Builtins the tool's namespace does not get at run time.
BANNED_BUILTINS = frozenset(
    {
        "open", "eval", "exec", "compile", "input", "breakpoint", "help", "exit",
        "quit", "globals", "locals", "vars", "getattr", "setattr", "delattr",
        "memoryview", "copyright", "credits", "license",
    }
)  # fmt: skip

__all__ = [
    "BANNED_BUILTINS",
    "FORBIDDEN_ATTRS",
    "FORBIDDEN_MODULE_ATTRS",
    "HIDDEN",
    "PRIVATE_OK",
    "STDLIB_PURE",
]
