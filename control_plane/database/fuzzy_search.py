"""
Shared pg_trgm fuzzy-search helpers.

Extracted from a tenant HCP directory provider so every tenant query layer
shares one relevance-search implementation instead of each reinventing
substring LIKE. See ``libs/database/hcp_structured_repository.py``
for the proven similarity pattern these mirror.

The directory search matches on trigram similarity + case-insensitive substring,
ranked by relevance, replacing the old contiguous-substring LIKE. It relies on
the GIN trigram indexes from migration ``f1e2d3c4b5a6`` (schema-agnostic and
table-exists-guarded, so they cover both tenants' ``hcp``/``site`` tables).

``indexed_col`` is the trigram-indexed primary column (e.g. name); ``other_cols``
are additional columns matched by substring only (specialty, city, ...).

Perf note: the substring branch on the indexed column is accelerated by the GIN
index; the similarity floor mirrors the proven pattern in
``libs/database/hcp_structured_repository.py``. EXPLAIN-tuning (e.g. switching the
similarity branch to the index-accelerated ``%`` operator) is a follow-up.

Copied from ``libs/database/fuzzy_search.py``. Unchanged.
"""

from typing import Any, Dict, List

# Fuzzy search: minimum pg_trgm similarity for a row to qualify as a match.
# 0.3 mirrors pg_trgm's default similarity_threshold — trigram overlap this
# high tolerates typos and word reordering while keeping false positives low.
TRGM_SIMILARITY_THRESHOLD = 0.3


def fuzzy_params(search: str) -> Dict[str, Any]:
    """Bind params for :func:`fuzzy_where` / :func:`fuzzy_score`.

    Returns the ``q`` (normalized query), ``substr`` (``%q%``), ``prefix``
    (``q%``) and ``threshold`` binds. Note: LIKE wildcards in ``search`` are
    NOT escaped — this mirrors the shared trigram pattern where the search box
    is a relevance query, not a literal-substring filter.
    """
    q = search.strip().lower()
    return {
        "q": q,
        "substr": f"%{q}%",
        "prefix": f"{q}%",
        "threshold": TRGM_SIMILARITY_THRESHOLD,
    }


def fuzzy_where(indexed_col: str, other_cols: List[str]) -> str:
    """WHERE fragment: substring match on any searchable column OR a trigram
    similarity floor on the indexed column. Expects the :substr / :q / :threshold
    binds from :func:`fuzzy_params`."""
    parts = [f"lower({col}) LIKE :substr" for col in [indexed_col, *other_cols]]
    parts.append(f"similarity(lower({indexed_col}), :q) >= :threshold")
    return "(" + " OR ".join(parts) + ")"


def fuzzy_score(indexed_col: str, other_cols: List[str]) -> str:
    """SELECT fragment producing a 0-1 relevance score: prefix (1.0) beats exact
    substring (0.9) beats trigram similarity on the indexed column; a substring
    hit on any secondary column contributes 0.6. GREATEST takes the best."""
    terms = [
        f"CASE WHEN lower({indexed_col}) LIKE :prefix THEN 1.0 "
        f"WHEN lower({indexed_col}) LIKE :substr THEN 0.9 "
        f"ELSE similarity(lower({indexed_col}), :q) END"
    ]
    terms += [
        f"CASE WHEN lower(COALESCE({col}, '')) LIKE :substr THEN 0.6 ELSE 0.0 END"
        for col in other_cols
    ]
    return "GREATEST(" + ", ".join(terms) + ")" if len(terms) > 1 else terms[0]
