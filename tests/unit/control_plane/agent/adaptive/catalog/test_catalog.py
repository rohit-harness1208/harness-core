"""Catalog: categories from statistics, the SQL source (declared and inferred keys, redaction, permission
filter), the OpenMetadata mapping, and the layered search (permissions first, joins, history)."""

import asyncio
import math
import sqlite3
import zlib

import pytest
from sqlalchemy import create_engine

from control_plane.agent.adaptive.catalog import (
    CatalogSearch,
    Entity,
    Field,
    FieldStats,
    Relation,
    categorise,
    render,
)
from control_plane.agent.adaptive.catalog.sources.openmetadata import (
    OpenMetadataSource,
    entity_from,
)
from control_plane.agent.adaptive.catalog.sources.sql import SqlSource
from control_plane.agent.adaptive.learning.ports import Embedder
from control_plane.database.schema_reader import SqlSchemaReader


class HashEmbedder(Embedder):
    """Deterministic bag-of-words vectors (no network): shared words -> similar vectors."""

    model_id = "hash-test"
    DIM = 64

    async def embed(self, texts):
        out = []
        for t in texts:
            v = [0.0] * self.DIM
            for w in t.lower().replace("_", " ").split():
                v[zlib.crc32(w.encode()) % self.DIM] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


def run(coro):
    return asyncio.run(coro)


# ---- categories come from statistics --------------------------------------------------------
@pytest.mark.parametrize(
    "type_name,stats,expected",
    [
        ("TEXT", FieldStats(rows=100, distinct=100), "key"),
        ("TEXT", FieldStats(rows=100, distinct=4), "enum"),
        ("INTEGER", FieldStats(rows=100, distinct=3), "enum"),
        ("REAL", FieldStats(rows=100, distinct=80), "measure"),
        ("TEXT", FieldStats(rows=100, distinct=60), "text"),
        ("TIMESTAMP", FieldStats(rows=100, distinct=90), "date"),
        ("TEXT", FieldStats(), "text"),
    ],
)
def test_category_is_decided_by_type_and_statistics_only(type_name, stats, expected):
    assert categorise(type_name, stats) == expected


# ---- SQL source -----------------------------------------------------------------------------
@pytest.fixture()
def engine():
    eng = create_engine("sqlite://", creator=lambda: _db())
    return eng


_SHARED = None


def _db():
    global _SHARED
    if _SHARED is None:
        _SHARED = sqlite3.connect(":memory:", check_same_thread=False)
        c = _SHARED
        c.execute("CREATE TABLE hcp (hcp_id TEXT, name TEXT, tier TEXT, ssn TEXT)")
        c.execute("CREATE TABLE interaction (id TEXT, hcp_id TEXT, kind TEXT, at TEXT)")
        c.execute("CREATE TABLE orphan (hcp_id TEXT, n INTEGER)")
        c.executemany(
            "INSERT INTO hcp VALUES (?,?,?,?)",
            [(f"h{i}", f"Dr {i}", "ABC"[i % 3], f"{i:09d}") for i in range(60)],
        )
        c.executemany(
            "INSERT INTO interaction VALUES (?,?,?,?)",
            [
                (f"i{i}", f"h{i % 60}", ["call", "email"][i % 2], "2026-01-01")
                for i in range(200)
            ],
        )
        c.executemany(
            "INSERT INTO orphan VALUES (?,?)", [(f"zzz{i}", i) for i in range(30)]
        )
        c.commit()
    return _SHARED


def test_sql_source_reads_shape_and_categories(engine):
    ents = {
        e.name: e
        for e in run(SqlSource(SqlSchemaReader(engine), name="crm").entities())
    }
    assert set(ents) == {"hcp", "interaction", "orphan"}
    hcp = {f.name: f for f in ents["hcp"].fields}
    assert hcp["hcp_id"].category == "key"
    assert hcp["tier"].category == "enum" and set(hcp["tier"].values) == {"A", "B", "C"}
    assert ents["hcp"].id == "crm.hcp"


def test_undeclared_keys_are_inferred_by_inclusion_not_by_name(engine):
    ents = {
        e.name: e
        for e in run(SqlSource(SqlSchemaReader(engine), name="crm").entities())
    }
    inter = [(r.field, r.target, r.how) for r in ents["interaction"].relations]
    assert ("hcp_id", "hcp", "inferred") in inter
    # same column name, but its values are not in hcp.hcp_id: no relation
    assert ents["orphan"].relations == []


def test_redacted_columns_never_have_values_read(engine):
    ents = {
        e.name: e
        for e in run(SqlSource(SqlSchemaReader(engine), redact=["hcp.tier"]).entities())
    }
    tier = {f.name: f for f in ents["hcp"].fields}["tier"]
    assert tier.category == "enum" and not tier.values


def test_docs_fill_in_what_the_database_does_not_say(engine):
    docs = {"hcp": ("Doctors the rep covers.", {"tier": "call priority"})}
    hcp = {
        e.name: e for e in run(SqlSource(SqlSchemaReader(engine), docs=docs).entities())
    }["hcp"]
    assert hcp.description == "Doctors the rep covers."
    assert {f.name: f for f in hcp.fields}["tier"].meaning == "call priority"


def test_permission_filter_is_applied_by_the_source(engine):
    ents = run(SqlSource(SqlSchemaReader(engine)).entities(allowed={"hcp"}))
    assert [e.name for e in ents] == ["hcp"]


# ---- OpenMetadata mapping -------------------------------------------------------------------
OM_TABLE = {
    "name": "rx_monthly",
    "description": "Monthly prescriptions by HCP and product.",
    "tableType": "Regular",
    "columns": [
        {
            "name": "hcp_id",
            "dataType": "VARCHAR",
            "dataTypeDisplay": "varchar(20)",
            "description": "prescriber",
        },
        {"name": "month", "dataType": "DATE"},
        {"name": "trx", "dataType": "INT", "description": "total scripts"},
    ],
    "tableConstraints": [
        {"constraintType": "PRIMARY_KEY", "columns": ["hcp_id"]},
        {
            "constraintType": "FOREIGN_KEY",
            "columns": ["hcp_id"],
            "referredColumns": ["svc.db.public.hcp.hcp_id"],
        },
    ],
    "usageSummary": {"monthlyStats": {"count": 420}},
    "joins": {
        "columnJoins": [
            {
                "columnName": "product_id",
                "joinedWith": [
                    {
                        "fullyQualifiedName": "svc.db.public.product.product_id",
                        "joinCount": 9,
                    }
                ],
            }
        ]
    },
    "tags": [{"tagFQN": "Tier.Tier1"}],
    "domains": [{"name": "commercial"}],
}


def test_openmetadata_table_maps_to_an_entity():
    e = entity_from(OM_TABLE, "om")
    cats = {f.name: f.category for f in e.fields}
    assert cats == {"hcp_id": "key", "month": "date", "trx": "measure"}
    rels = {(r.field, r.target, r.how) for r in e.relations}
    assert ("hcp_id", "hcp", "declared") in rels and (
        "product_id",
        "product",
        "logs",
    ) in rels
    assert e.usage == 420 and set(e.tags) == {"Tier.Tier1", "commercial"}


def test_openmetadata_source_pages_and_filters():
    pages = [
        {"data": [OM_TABLE, {**OM_TABLE, "name": "secret"}], "paging": {"after": "p2"}},
        {"data": [{**OM_TABLE, "name": "other"}], "paging": {}},
    ]
    calls = []

    async def fetch(path, params):
        calls.append(dict(params))
        return pages[len(calls) - 1]

    ents = run(OpenMetadataSource(fetch).entities(allowed={"rx_monthly", "other"}))
    assert [e.name for e in ents] == ["rx_monthly", "other"]
    assert calls[1]["after"] == "p2" and "sampleData" not in calls[0]["fields"]


# ---- search ---------------------------------------------------------------------------------
def _ent(name, desc, cols=(), rels=(), usage=0.0):
    return Entity(
        "db",
        name,
        desc,
        [Field(c) for c in cols],
        [Relation(*r) for r in rels],
        usage=usage,
    )


def _corpus():
    es = [
        _ent("hcp", "doctors the rep covers", ["hcp_id", "name", "tier"]),
        _ent(
            "rx_monthly",
            "monthly prescriptions",
            ["hcp_id", "product_id", "trx"],
            [("hcp_id", "hcp"), ("product_id", "product")],
        ),
        _ent("product", "drug brands", ["product_id", "brand"]),
        _ent("task", "follow ups the rep owes", ["task_id", "due"]),
    ]
    es += [
        _ent(f"noise_{i}", f"warehouse log number {i}", ["a", "b"]) for i in range(200)
    ]
    return es


def test_search_finds_by_words_and_joins_in_the_bridge_tables():
    s = CatalogSearch(HashEmbedder())
    run(s.index(_corpus()))
    hits = run(s.search("which doctors wrote the most prescriptions", k=3))
    names = [h.entity.name for h in hits]
    assert "rx_monthly" in names[:3]
    assert "product" in names  # reached through rx_monthly's relation
    assert {h.via for h in hits if h.entity.name == "product"} == {"join"}


def test_permissions_are_applied_before_ranking():
    s = CatalogSearch(HashEmbedder())
    run(s.index(_corpus()))
    hits = run(s.search("prescriptions by doctor", k=5, allowed={"hcp", "task"}))
    assert {h.entity.name for h in hits} <= {"hcp", "task"}
    assert run(s.search("anything", allowed={"nonexistent"})) == []


def test_index_is_a_noop_until_a_card_changes():
    s = CatalogSearch(HashEmbedder())
    es = _corpus()
    assert run(s.index(es)) is True and run(s.index(es)) is False
    es[3] = _ent("task", "follow ups and callbacks the rep owes", ["task_id", "due"])
    assert run(s.index(es)) is True


def test_history_brings_back_what_answered_a_similar_question_before():
    s = CatalogSearch(HashEmbedder())
    run(s.index(_corpus()))
    q = "who owes me a callback this week"
    run(s.record_use(q, ["db.task"]))
    after = [h.entity.name for h in run(s.search(q, k=3, expand=False))]
    assert after[0] == "task"


def test_works_without_an_embedder_words_only():
    s = CatalogSearch(None)
    run(s.index(_corpus()))
    assert (
        run(s.search("prescriptions", k=2, expand=False))[0].entity.name == "rx_monthly"
    )


def test_render_is_compact_and_lists_joins():
    e = _corpus()[1]
    text_ = render(e)
    assert (
        text_.startswith("db.rx_monthly")
        and "joins: hcp_id -> hcp, product_id -> product" in text_
    )


def test_lexical_form_splits_identifiers_drops_function_words_and_folds_plurals():
    from control_plane.agent.adaptive.catalog import lexical_form

    assert (
        lexical_form("Which doctors wrote the rx_monthly scripts?")
        == "doctor wrote rx monthly script"
    )


# ---- OpenAPI source -------------------------------------------------------------------------
SPEC = {
    "paths": {
        "/orders": {
            "get": {
                "operationId": "listOrders",
                "summary": "List orders",
                "tags": ["sales"],
                "parameters": [
                    {
                        "name": "status",
                        "in": "query",
                        "schema": {"type": "string", "enum": ["open", "shipped"]},
                    },
                    {
                        "name": "since",
                        "in": "query",
                        "schema": {"type": "string", "format": "date"},
                    },
                ],
                "responses": {
                    "200": {
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "array",
                                    "items": {"$ref": "#/components/schemas/Order"},
                                }
                            }
                        }
                    }
                },
            },
            "post": {
                "operationId": "createOrder",
                "summary": "Place an order",
                "requestBody": {
                    "content": {
                        "application/json": {
                            "schema": {"$ref": "#/components/schemas/Order"}
                        }
                    }
                },
                "responses": {
                    "201": {
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/Order"}
                            }
                        }
                    }
                },
            },
        },
        "/customers/{id}": {
            "parameters": [{"name": "id", "in": "path", "schema": {"type": "integer"}}],
            "get": {
                "summary": "One customer",
                "responses": {
                    "200": {
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/Customer"}
                            }
                        }
                    }
                },
            },
        },
    },
    "components": {
        "schemas": {
            "Order": {
                "properties": {
                    "total": {"type": "number"},
                    "placed": {"type": "string", "format": "date-time"},
                }
            },
            "Customer": {"properties": {"name": {"type": "string"}}},
        }
    },
}


def test_openapi_operations_become_endpoint_entities():
    from control_plane.agent.adaptive.catalog.sources.openapi import OpenApiSource

    async def load():
        return SPEC

    ents = {e.name: e for e in run(OpenApiSource(load, name="shop").entities())}
    assert set(ents) == {"listOrders", "createOrder", "get_customers_id"}
    f = {x.name: x for x in ents["listOrders"].fields}
    assert f["status"].category == "enum" and f["status"].values == ("open", "shipped")
    assert f["since"].category == "date" and f["returns.total"].category == "measure"
    assert ents["listOrders"].kind == "endpoint" and ents["listOrders"].tags == (
        "sales",
    )
    # same resource: listing orders is related to creating them, not to customers
    assert [r.target for r in ents["listOrders"].relations] == ["createOrder"]
    assert ents["get_customers_id"].relations == []
    assert {x.name for x in ents["get_customers_id"].fields} == {"id", "returns.name"}
    assert [
        e.name for e in run(OpenApiSource(load).entities(allowed={"createOrder"}))
    ] == ["createOrder"]


def test_an_api_and_a_database_are_searched_together():
    from control_plane.agent.adaptive.catalog.sources.openapi import entities_from

    es = entities_from(SPEC, "shop") + _corpus()
    s = CatalogSearch(HashEmbedder())
    run(s.index(es))
    top = [
        h.entity.id
        for h in run(s.search("place an order for a customer", k=3, expand=False))
    ]
    assert "shop.createOrder" in top


def test_a_date_column_says_what_time_the_data_covers_judged_from_its_values():
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.execute(
        "CREATE TABLE rx (month TEXT, written TIMESTAMP, qty INTEGER, name TEXT, code TEXT)"
    )
    conn.executemany(
        "INSERT INTO rx VALUES (?,?,?,?,?)",
        [
            (f"2025-{m:02d}-01", f"2025-{m:02d}-15 10:30:00", m, f"Dr {m}", f"A{m}")
            for m in range(1, 13)
        ],
    )
    conn.commit()
    eng = create_engine("sqlite://", creator=lambda: conn)
    (entity,) = run(SqlSource(SqlSchemaReader(eng), name="x").entities())
    fields = {f.name: f for f in entity.fields}
    # a text column of ISO dates is a date column, whatever it is called
    assert fields["month"].category == "date"
    assert fields["month"].range == "2025-01-01 to 2025-12-01"
    assert fields["written"].range == "2025-01-15 10:30:00 to 2025-12-15 10:30:00"
    # numbers, names and codes are not dates
    for name in ("qty", "name", "code"):
        assert fields[name].category != "date" and fields[name].range == ""
    card = render(entity)
    assert "covers 2025-01-01 to 2025-12-01" in card


def test_a_redacted_date_column_shows_no_range():
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.execute("CREATE TABLE p (dob TEXT)")
    conn.executemany(
        "INSERT INTO p VALUES (?)", [(f"19{50 + i}-01-01",) for i in range(30)]
    )
    conn.commit()
    eng = create_engine("sqlite://", creator=lambda: conn)
    (entity,) = run(SqlSource(SqlSchemaReader(eng), redact=["p.dob"]).entities())
    (f,) = entity.fields
    assert f.range == "" and f.values == ()
