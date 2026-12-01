"""Generate the leanest valid client pack: ``python -m control_plane.clients.new``.

::

    python -m control_plane.clients.new acme                    # clients/acme/
    python -m control_plane.clients.new acme --dest ../packs    # ../packs/acme/
    python -m control_plane.clients.new acme --with-extensions  # + extensions.py

Generates ``config.yaml`` (fully commented, two active keys besides the name),
``seeds.json`` (one starter tool), ``prompts/base.md`` and, on request, an
``extensions.py`` with a working example. The files come from
``control_plane/clients/_template/*.tmpl``; nothing is copied from another
client, which is the point: a new client starts from defaults, not from the
last client's 20k lines.
"""

from __future__ import annotations

import argparse
import keyword
import os
import re
import sys
from pathlib import Path

from control_plane.tenancy.schema import SCHEMA_FILE
from control_plane.tenancy.services.packs import CLIENTS_DIR

TEMPLATE_DIR = CLIENTS_DIR / "_template"
NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")


class ScaffoldError(ValueError):
    """The pack cannot be generated (bad name, folder in the way)."""


def check_name(name: str) -> str:
    if not NAME_PATTERN.match(name) or keyword.iskeyword(name):
        raise ScaffoldError(
            f"{name!r} is not a usable client name: use lowercase letters, digits "
            "and underscores, starting with a letter (it becomes a Python package "
            "and the TENANT_NAME), e.g. my_client or my_client_eu"
        )
    return name


def new_pack(
    name: str, dest: Path | None = None, *, with_extensions: bool = False
) -> list[Path]:
    """Write the pack ``name`` under ``dest`` (default: ``clients/``).

    Returns the files written. Refuses to touch an existing non-empty folder.
    """
    check_name(name)
    root = Path(dest) if dest else CLIENTS_DIR
    pack = root / name
    if pack.exists() and any(pack.iterdir()):
        raise ScaffoldError(f"{pack} already exists and is not empty")
    schema = os.path.relpath(SCHEMA_FILE, pack.resolve())
    values = {
        "__NAME__": name,
        "__CLASS__": "".join(part.capitalize() for part in name.split("_")),
        "__SCHEMA__": schema,
    }
    files = [
        ("config.yaml.tmpl", "config.yaml"),
        ("seeds.json.tmpl", "seeds.json"),
        ("prompts/base.md.tmpl", "prompts/base.md"),
    ]
    if with_extensions:
        files.append(("extensions.py.tmpl", "extensions.py"))
    written = []
    (pack / "prompts").mkdir(parents=True, exist_ok=True)
    init = pack / "__init__.py"
    init.write_text(f'"""The {name} client pack."""\n', encoding="utf-8")
    written.append(init)
    for source, target in files:
        text = (TEMPLATE_DIR / source).read_text(encoding="utf-8")
        for key, value in values.items():
            text = text.replace(key, value)
        out = pack / target
        out.write_text(text, encoding="utf-8")
        written.append(out)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m control_plane.clients.new",
        description="Generate the leanest valid client pack.",
    )
    parser.add_argument("name", help="client name, e.g. my_client")
    parser.add_argument(
        "--dest", type=Path, help="folder to create it in (default: clients/)"
    )
    parser.add_argument(
        "--with-extensions", action="store_true", help="add extensions.py"
    )
    args = parser.parse_args(argv)
    try:
        written = new_pack(args.name, args.dest, with_extensions=args.with_extensions)
    except ScaffoldError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for path in written:
        print(f"created {path}")
    print(
        f"\nNext: python -m control_plane.clients.check {args.name}"
        + (f" (pack folder: {args.dest / args.name})" if args.dest else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
