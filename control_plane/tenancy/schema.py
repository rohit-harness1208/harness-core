"""JSON Schema and a key reference for ``clients/<name>/config.yaml``.

::

    python -m control_plane.tenancy.schema                  # JSON Schema to stdout
    python -m control_plane.tenancy.schema --out FILE       # write it
    python -m control_plane.tenancy.schema --check FILE     # exit 1 if FILE is stale
    python -m control_plane.tenancy.schema --markdown       # the key reference
    python -m control_plane.tenancy.schema --sync-readme    # refresh clients/README.md

The schema is generated from ``ClientConfig`` (the one source of truth) and
committed as ``control_plane/clients/config.schema.json`` so editors can
validate and complete a pack's config (``# yaml-language-server: $schema=...``).
A test fails when the committed file is stale; regenerate it with ``--out``.
The README's config reference is the ``--markdown`` output.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from control_plane.tenancy.domain.client_config import ClientConfig

SCHEMA_FILE = Path(__file__).resolve().parents[1] / "clients" / "config.schema.json"
SCHEMA_ID = "https://acme.dev/schemas/client-config.json"


def client_config_schema() -> dict[str, Any]:
    """The JSON Schema of a pack's ``config.yaml`` (defaults included)."""
    schema = ClientConfig.model_json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["$id"] = SCHEMA_ID
    schema["title"] = "Harness client pack config.yaml"
    return schema


def schema_text() -> str:
    return json.dumps(client_config_schema(), indent=2, sort_keys=True) + "\n"


def _resolve(node: dict[str, Any], defs: dict[str, Any]) -> dict[str, Any]:
    ref = node.get("$ref")
    if ref:
        merged = dict(defs[ref.rsplit("/", 1)[-1]])
        merged.update({k: v for k, v in node.items() if k != "$ref"})
        return merged
    for key in ("anyOf", "oneOf"):
        options = [o for o in node.get(key, []) if o.get("type") != "null"]
        if len(options) == 1 and len(node.get(key, [])) == 2:
            return {
                **{k: v for k, v in node.items() if k != key},
                **_resolve(options[0], defs),
            }
    return node


def _type_of(node: dict[str, Any], defs: dict[str, Any]) -> str:
    node = _resolve(node, defs)
    if "enum" in node:
        return " or ".join(repr(v) for v in node["enum"])
    kind = node.get("type", "object")
    if kind == "array":
        item = _type_of(node.get("items", {}), defs)
        return f"list of {item}"
    if kind == "object" and "properties" in node:
        return "section"
    return str(kind)


def _rows(
    node: dict[str, Any], defs: dict[str, Any], prefix: str = ""
) -> list[tuple[str, str, str, str]]:
    rows = []
    for name, raw in node.get("properties", {}).items():
        prop = _resolve(raw, defs)
        key = f"{prefix}{name}"
        default = json.dumps(prop["default"]) if "default" in prop else "required"
        text = " ".join(str(prop.get("description", "")).split())
        text = re.split(r"(?<=[a-z\)])\. (?=[A-Z])", text)[0].rstrip(".")[:200]
        sub = prop
        if prop.get("type") == "array":
            sub = _resolve(prop.get("items", {}), defs)
        if sub.get("properties"):
            rows.append((key, "section", "", text))
            rows += _rows(sub, defs, f"{key}.")
        else:
            rows.append((key, _type_of(raw, defs), default, text))
    return rows


def markdown_reference() -> str:
    """A table of every config key: type, default, what it does."""
    schema = client_config_schema()
    rows = _rows(schema, schema.get("$defs", {}))
    lines = ["| key | type | default | meaning |", "| --- | --- | --- | --- |"]
    for key, kind, default, text in rows:
        shown = f"`{default}`" if default else ""
        lines.append(f"| `{key}` | {kind} | {shown} | {text} |")
    return "\n".join(lines) + "\n"


README_FILE = SCHEMA_FILE.with_name("README.md")
README_START, README_END = (
    "<!-- config-reference:start -->",
    "<!-- config-reference:end -->",
)


def synced_readme(text: str) -> str:
    """``text`` (the clients README) with its config reference regenerated."""
    head, _, rest = text.partition(README_START)
    _, _, tail = rest.partition(README_END)
    return f"{head}{README_START}\n{markdown_reference()}{README_END}{tail}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m control_plane.tenancy.schema")
    parser.add_argument("--out", type=Path, help="write the JSON Schema to FILE")
    parser.add_argument("--check", type=Path, help="exit 1 when FILE is not current")
    parser.add_argument(
        "--sync-readme", action="store_true", help="regenerate the README's reference"
    )
    parser.add_argument("--markdown", action="store_true", help="print the reference")
    args = parser.parse_args(argv)
    if args.sync_readme:
        README_FILE.write_text(
            synced_readme(README_FILE.read_text(encoding="utf-8")), encoding="utf-8"
        )
        return 0
    if args.check:
        current = args.check.read_text(encoding="utf-8") if args.check.is_file() else ""
        if current != schema_text():
            print(
                f"{args.check} is stale; regenerate it with: "
                f"python -m control_plane.tenancy.schema --out {args.check}",
                file=sys.stderr,
            )
            return 1
        return 0
    if args.out:
        args.out.write_text(schema_text(), encoding="utf-8")
        return 0
    sys.stdout.write(markdown_reference() if args.markdown else schema_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
