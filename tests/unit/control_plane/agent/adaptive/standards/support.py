"""Shared fixtures for the standards tests: a client catalog and surfaces."""

from __future__ import annotations

from control_plane.agent.adaptive.design import DesignSystem
from control_plane.agent.adaptive.domain.declarative import normalize

RAW_CATALOG = {
    "id": "acme-v1",
    "components": [
        {
            "name": "Card",
            "props": {"title": {"type": "string", "maxLength": 80}},
            "slots": ["children"],
        },
        {
            "name": "Stat",
            "props": {
                "label": {"type": "string", "required": True},
                "value": {"type": "number"},
                "tone": {"enum": ["neutral", "good", "bad"]},
                "positive": {"type": "boolean"},
            },
        },
        {
            "name": "Table",
            "props": {
                "rows": {"type": "array"},
                "meta": {"type": "object"},
                "extra": {"type": "any"},
                "count": {"type": "integer", "minimum": 0, "maximum": 99},
            },
        },
        {
            "name": "Button",
            "props": {"label": {"type": "string", "required": True}},
            "events": ["onPress"],
        },
        {
            "name": "Split",
            "slots": [{"name": "left", "max": 1}, {"name": "right", "max": 1}],
        },
    ],
}
META = {"design_system": {"tokens": {"text": "#111"}, "catalog": RAW_CATALOG}}
DESIGN = DesignSystem.from_metadata(META)
CATALOG = DESIGN.catalog

TREE = {
    "root": {
        "component": "Card",
        "props": {"title": "Orders"},
        "children": [
            {
                "id": "total",
                "component": "Stat",
                "props": {"label": "Total", "value": {"path": "/total"}},
            },
            {
                "id": "more",
                "component": "Button",
                "props": {"label": "More"},
                "actions": {
                    "onPress": {
                        "action": "more",
                        "context": {"region": {"path": "/region"}},
                    }
                },
            },
        ],
    },
    "data": {"total": 42, "region": "west"},
    "actions": {"more": {"kind": "message", "text": "Show {region} detail"}},
}


def surface(tree=None, **changes):
    out = normalize(tree or TREE, "acme-v1")
    out.update(changes)
    return out
