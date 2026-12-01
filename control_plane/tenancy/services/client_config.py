"""Load a client's ``config.yaml`` into a ``ClientConfig``.

Nothing is read at import time. Each client is loaded once per process (the
result is cached) in three layers, later ones winning:

1. core defaults (the defaults of ``ClientConfig``; a pack only says what
   differs),
2. the pack's ``config.yaml`` (plus ``llm_models.json`` next to it),
3. the deployment's environment: ``CLIENT_CONFIG__<KEY>[__<SUBKEY>...]``, e.g.
   ``CLIENT_CONFIG__ADAPTIVE__LEARNER=true`` or
   ``CLIENT_CONFIG__TOOL_STORE=db``. The value is read as YAML, so ``true``,
   ``3`` and ``[a, b]`` mean what they look like. This is for what differs per
   environment of one client (dev vs prod), never for secrets.

A bad config reports every problem at once, each naming the key and saying how
to fix it (``ClientConfigError.problems``). A pack that declares ``sdk:`` is
refused when this core's SDK is outside the range.
"""

from __future__ import annotations

import difflib
import json
import typing
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ValidationError

from control_plane.config.process_env import client_config_environ
from control_plane.tenancy.domain.client_config import ClientConfig
from control_plane.tenancy.domain.sdk_version import SdkIncompatible, check_sdk_compat
from control_plane.tenancy.services.packs import (
    CLIENTS_DIR,
    CONFIG_FILE,
    pack_locations,
)

# Optional, next to config.yaml: the client's per-use-case model config.
LLM_MODELS_FILE = "llm_models.json"
ENV_PREFIX = "CLIENT_CONFIG__"


@dataclass(frozen=True)
class ConfigProblem:
    """One thing wrong with a config: the key, what is wrong, how to fix it."""

    key: str
    message: str
    fix: str = ""

    def __str__(self) -> str:
        text = f"{self.key}: {self.message}"
        return f"{text}. Fix: {self.fix}" if self.fix else text


class ClientConfigError(ValueError):
    """A client's config.yaml is missing, unreadable or invalid."""

    def __init__(self, message: str, problems: tuple[ConfigProblem, ...] = ()) -> None:
        super().__init__(message)
        self.problems = problems


def client_names(clients_dir: Path = CLIENTS_DIR) -> list[str]:
    """Clients with a config.yaml: folders of ``clients_dir`` and, for the
    default folder, packs from the ``control_plane.client_packs`` entry point."""
    return sorted(pack_locations(clients_dir))


# ---------- layering ----------


def _deep_merge(base: dict[str, Any], over: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in over.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def env_layer(
    environ: Mapping[str, str],
) -> tuple[dict[str, Any], dict[str, str], list[ConfigProblem]]:
    """The ``CLIENT_CONFIG__`` variables as a nested dict, which variable set
    each dotted key, and any variable whose value is not valid YAML."""
    data: dict[str, Any] = {}
    origins: dict[str, str] = {}
    problems: list[ConfigProblem] = []
    for var, raw in sorted(environ.items()):
        if not var.startswith(ENV_PREFIX) or var == ENV_PREFIX:
            continue
        path = [p.lower() for p in var[len(ENV_PREFIX) :].split("__") if p]
        try:
            value = yaml.safe_load(raw)
        except yaml.YAMLError:
            problems.append(
                ConfigProblem(
                    var,
                    f"value {raw!r} is not valid YAML",
                    "write scalars as-is (true, 3, text) and lists as [a, b]",
                )
            )
            continue
        node = data
        for part in path[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                break
        else:
            node[path[-1]] = value
            origins[".".join(path)] = var
    return data, origins, problems


# ---------- friendly validation errors ----------


def _model_in(annotation: Any) -> type[BaseModel] | None:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    for arg in typing.get_args(annotation):
        if arg is type(None) or isinstance(arg, (str, int)):
            continue
        found = _model_in(arg)
        if found is not None:
            return found
    return None


def _model_at(loc: tuple[Any, ...]) -> type[BaseModel]:
    """The model whose field the last element of ``loc`` names."""
    model: type[BaseModel] = ClientConfig
    for part in loc[:-1]:
        if isinstance(part, int):
            continue
        field = model.model_fields.get(part)
        nested = _model_in(field.annotation) if field else None
        if nested is None:
            break
        model = nested
    return model


def problems_from(
    exc: ValidationError, origins: Mapping[str, str]
) -> list[ConfigProblem]:
    """Pydantic's errors as problems that name the key and suggest the fix."""
    problems = []
    for error in exc.errors():
        loc = tuple(error["loc"])
        key = ".".join(str(p) for p in loc) or "(whole file)"
        kind, message = error["type"], error["msg"]
        fix = ""
        if kind == "extra_forbidden":
            fields = list(_model_at(loc).model_fields)
            near = difflib.get_close_matches(str(loc[-1]), fields, n=1, cutoff=0.6)
            fix = (
                f"did you mean {near[0]!r}?"
                if near
                else f"remove it, or use one of: {', '.join(sorted(fields))}"
            )
        elif kind == "missing":
            fix = f"add `{loc[-1] if loc else 'name'}:` (see the schema for its type)"
        elif kind == "literal_error":
            fix = f"use one of: {error.get('ctx', {}).get('expected', '?')}"
        elif kind.startswith("value_error"):
            message = message.removeprefix("Value error, ")
        elif kind.endswith("_type") or kind.endswith("_parsing"):
            fix = "check the value's type against the schema"
        origin = origins.get(key)
        if origin:
            message += f" (set by environment variable {origin})"
        problems.append(ConfigProblem(key, message, fix))
    return problems


def _format(source: str, problems: list[ConfigProblem]) -> str:
    count = len(problems)
    lines = "\n".join(f"  - {p}" for p in problems)
    return f"Invalid client config {source} ({count} problem{'s' * (count != 1)}):\n{lines}"


def build_client_config(
    data: Any,
    *,
    source: str = CONFIG_FILE,
    environ: Mapping[str, str] | None = None,
    expected_name: str | None = None,
) -> ClientConfig:
    """Layer ``data`` (the parsed config.yaml) under the environment and validate.

    Raises ``ClientConfigError`` listing every problem found.
    """
    if data is None:
        data = {}
    if not isinstance(data, dict):
        problem = ConfigProblem(
            "(whole file)",
            f"expected a mapping of keys, found {type(data).__name__}",
            "start the file with `name: <client>`",
        )
        raise ClientConfigError(_format(source, [problem]), (problem,))
    env_data, origins, problems = env_layer(
        client_config_environ() if environ is None else environ
    )
    merged = _deep_merge(data, env_data)
    config = None
    try:
        config = ClientConfig.model_validate(merged)
    except ValidationError as exc:
        problems += problems_from(exc, origins)
    if config is not None and expected_name and config.name != expected_name:
        problems.append(
            ConfigProblem(
                "name",
                f"says {config.name!r}; it must match its folder {expected_name!r}",
                f"change it to `name: {expected_name}`",
            )
        )
    if problems:
        raise ClientConfigError(_format(source, problems), tuple(problems))
    assert config is not None
    return config


def read_config_data(config_path: Path) -> Any:
    """The raw layer 2: config.yaml with ``llm_models.json`` merged in."""
    try:
        data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ClientConfigError(
            f"Invalid client config {config_path}: not valid YAML ({exc})",
            (ConfigProblem("(whole file)", "not valid YAML", str(exc)),),
        ) from exc
    models_path = config_path.with_name(LLM_MODELS_FILE)
    if isinstance(data, dict) and models_path.is_file():
        try:
            data["llm_models"] = json.loads(models_path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise ClientConfigError(
                f"Invalid client config {models_path}: not valid JSON ({exc})"
            ) from exc
    return data


@cache
def load_client_config(name: str, clients_dir: Path = CLIENTS_DIR) -> ClientConfig:
    """The validated config of client ``name``; its ``name`` must be the folder's."""
    location = pack_locations(clients_dir).get(name)
    path = location.config_path if location else clients_dir / name / CONFIG_FILE
    if not path.is_file():
        known = ", ".join(client_names(clients_dir)) or "none"
        raise ClientConfigError(f"No client config at {path} (known clients: {known})")
    config = build_client_config(
        read_config_data(path), source=str(path), expected_name=name
    )
    try:
        check_sdk_compat(config.sdk, pack=f"client {name!r}")
    except SdkIncompatible as exc:
        raise ClientConfigError(
            f"Invalid client config {path}: {exc}",
            (ConfigProblem("sdk", str(exc)),),
        ) from exc
    return config


def find_client_config(
    tenant_name: str, clients_dir: Path = CLIENTS_DIR
) -> ClientConfig:
    """The config of the client named, or aliased, ``tenant_name`` (any case).

    The client's own folder is tried first; other configs are read only when
    ``tenant_name`` is not a folder, to look for it among their aliases.
    """
    normalized = (tenant_name or "").strip().lower()
    if not normalized:
        raise ClientConfigError("No tenant name given")
    names = client_names(clients_dir)
    if normalized in names:
        return load_client_config(normalized, clients_dir)
    for name in names:
        config = load_client_config(name, clients_dir)
        if normalized in config.aliases:
            return config
    known = ", ".join(names) or "none"
    raise ClientConfigError(
        f"Unknown tenant {tenant_name!r}: no client folder or alias matches "
        f"(known clients: {known})"
    )
