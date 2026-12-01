"""
File-based skill loader for the Polaris agent.

Implements the pessini/Anthropic skills pattern: each skill lives in a folder
with a SKILL.md file. The catalog (name + one-line description) is built once
at startup; the full SKILL.md content is loaded on demand.

The loader is intentionally simple — no LLM calls, no embeddings, no vector
search. The agent decides which skill to load based on the catalog in its
system prompt; this loader just reads files.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SkillManifest:
    """Metadata extracted from a SKILL.md frontmatter block."""

    name: str
    description: str
    tags: tuple[str, ...]
    category: str  # e.g. "00-foundational", "01-hcp-account-analytics"
    path: Path

    @property
    def catalog_line(self) -> str:
        """Format for inclusion in the agent's system prompt catalog."""
        return f"- {self.name}: {self.description}"


# ---------------------------------------------------------------------------
# Frontmatter parsing
# ---------------------------------------------------------------------------

_FRONTMATTER_RE = re.compile(
    r"^---\s*\n(.*?)\n---\s*\n(.*)$",
    re.DOTALL,
)


def _parse_frontmatter(content: str) -> tuple[dict, str]:
    """Extract YAML frontmatter and return (metadata, body)."""
    match = _FRONTMATTER_RE.match(content)
    if not match:
        return {}, content

    raw_yaml, body = match.group(1), match.group(2)
    metadata: dict = {}

    current_list_key: Optional[str] = None
    for raw_line in raw_yaml.split("\n"):
        line = raw_line.rstrip()
        if not line:
            continue

        if line.startswith("  - ") and current_list_key:
            metadata[current_list_key].append(line[4:].strip())
            continue

        if ":" not in line:
            continue

        key, _, value = line.partition(":")
        key = key.strip()
        value = value.strip()

        if not value:
            metadata[key] = []
            current_list_key = key
            continue

        # Strip surrounding quotes
        if (value.startswith('"') and value.endswith('"')) or (
            value.startswith("'") and value.endswith("'")
        ):
            value = value[1:-1]

        metadata[key] = value
        current_list_key = None

    return metadata, body


# ---------------------------------------------------------------------------
# Skill discovery
# ---------------------------------------------------------------------------


class SkillLoader:
    """Discovers SKILL.md files and serves them on demand.

    `template_vars` are applied to every SKILL.md content returned by
    `load_skill` via plain string substitution: each `{key}` in the file is
    replaced with the corresponding value. This is what lets per-environment
    values (e.g. the gene tenant UUID, which differs between dev/QA/prod
    Postgres) be injected into example SQL queries the agent reads from
    skills — no LLM-side substitution.
    """

    def __init__(
        self,
        skills_dir: Path | str,
        template_vars: Optional[dict[str, str]] = None,
    ) -> None:
        self.skills_dir = Path(skills_dir)
        if not self.skills_dir.is_dir():
            raise FileNotFoundError(f"Skills directory not found: {self.skills_dir}")
        self.template_vars: dict[str, str] = dict(template_vars or {})
        self._manifests: dict[str, SkillManifest] = self._discover()
        logger.info(
            "Discovered %d skills under %s (template_vars=%s)",
            len(self._manifests),
            self.skills_dir,
            sorted(self.template_vars.keys()),
        )

    def _discover(self) -> dict[str, SkillManifest]:
        """Walk the skills directory and load every SKILL.md."""
        manifests: dict[str, SkillManifest] = {}
        for skill_md in self.skills_dir.glob("*/*/SKILL.md"):
            try:
                content = skill_md.read_text(encoding="utf-8")
            except OSError as exc:
                logger.warning("Could not read %s: %s", skill_md, exc)
                continue

            metadata, _ = _parse_frontmatter(content)
            name = metadata.get("name") or skill_md.parent.name
            description = metadata.get("description", "(no description)")
            tags = tuple(metadata.get("tags") or [])
            category = skill_md.parent.parent.name

            if name in manifests:
                logger.warning("Duplicate skill name '%s' — keeping first", name)
                continue

            manifests[name] = SkillManifest(
                name=name,
                description=description,
                tags=tags,
                category=category,
                path=skill_md,
            )
        return manifests

    # --- Public API used by tools and prompts ------------------------------

    def list_all(self) -> list[SkillManifest]:
        """Return all discovered skill manifests, sorted by category then name."""
        return sorted(self._manifests.values(), key=lambda m: (m.category, m.name))

    def get_manifest(self, name: str) -> Optional[SkillManifest]:
        return self._manifests.get(name)

    def load_skill(self, name: str) -> Optional[str]:
        """Return the full SKILL.md content, or None if the skill is unknown.

        Applies `self.template_vars` substitution so each `{key}` placeholder
        in the on-disk SKILL.md is replaced with the env-resolved value
        before the content reaches the agent.
        """
        manifest = self._manifests.get(name)
        if manifest is None:
            return None
        content = _read_cached(manifest.path)
        return self._apply_template_vars(content)

    def _apply_template_vars(self, content: str) -> str:
        """Substitute `{key}` placeholders with `template_vars` values."""
        if not self.template_vars:
            return content
        for key, value in self.template_vars.items():
            content = content.replace("{" + key + "}", value)
        return content

    def read_skill_file(self, skill_name: str, filename: str) -> Optional[str]:
        """
        Read a supporting file inside a skill's folder.

        Used for skills that ship reference data, examples, or templates
        beyond the SKILL.md itself. Path traversal is blocked.
        """
        manifest = self._manifests.get(skill_name)
        if manifest is None:
            return None

        skill_dir = manifest.path.parent.resolve()
        target = (skill_dir / filename).resolve()
        try:
            target.relative_to(skill_dir)
        except ValueError:
            logger.warning("Path traversal attempt blocked: %s", filename)
            return None

        if not target.is_file():
            return None
        try:
            return target.read_text(encoding="utf-8")
        except OSError:
            return None

    def catalog_markdown(self) -> str:
        """
        Return the CATALOG.md content if it exists, otherwise build
        from discovered manifests.
        """
        catalog_path = self.skills_dir / "CATALOG.md"
        if catalog_path.is_file():
            try:
                return catalog_path.read_text(encoding="utf-8")
            except OSError:
                pass

        # Fallback: build from manifests
        by_category: dict[str, list[SkillManifest]] = {}
        for manifest in self.list_all():
            by_category.setdefault(manifest.category, []).append(manifest)

        lines: list[str] = []
        for category, items in sorted(by_category.items()):
            label = (
                category.split("-", 1)[1].replace("-", " ").title()
                if "-" in category
                else category
            )
            lines.append(f"### {label}")
            for m in items:
                lines.append(m.catalog_line)
            lines.append("")
        return "\n".join(lines).strip()


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------


@lru_cache(maxsize=128)
def _read_cached(path: Path) -> str:
    """Cache SKILL.md reads by absolute path. Cache is process-lifetime."""
    return path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Tenant-scoped loader factory
# ---------------------------------------------------------------------------

_loaders: dict[str, SkillLoader] = {}


def get_loader(tenant_id: str) -> SkillLoader:
    """Lazy singleton per tenant — initialized on first use.

    Resolves the tenant's UUID from the Postgres `tenants` table on first
    construction and stores it in the loader's template_vars as
    `gene_tenant_uuid` (for the gene tenant) so SKILL.md placeholders pick
    up the correct env-specific value at load time.
    """
    if tenant_id not in _loaders:
        skills_dir = (
            Path(__file__).parent.parent / "tenant_configs" / tenant_id / "skills"
        )
        template_vars = _build_tenant_template_vars(tenant_id)
        _loaders[tenant_id] = SkillLoader(skills_dir, template_vars=template_vars)
    return _loaders[tenant_id]


def _build_tenant_template_vars(tenant_id: str) -> dict[str, str]:
    """Resolve per-tenant template vars used inside SKILL.md content.

    Currently only used to inject the gene tenant UUID, which differs
    between dev / QA / prod Postgres instances. Falls back to an empty
    dict — and logs loudly — if the tenant row isn't found, since the
    alternative (leaving placeholders unsubstituted) yields silently
    broken SQL examples downstream.
    """
    # Local import to avoid a hard import-time dependency on DB modules
    # for code paths that only need the file-based loader (e.g. tests).
    from libs.database.tenant_repository import get_tenant_id_by_name

    resolved = get_tenant_id_by_name(tenant_id)
    if resolved is None:
        logger.error(
            "SkillLoader could not resolve tenant_uuid for tenant_name=%r — "
            "SKILL.md placeholders will be left unsubstituted",
            tenant_id,
        )
        return {}
    return {"gene_tenant_uuid": str(resolved)}
