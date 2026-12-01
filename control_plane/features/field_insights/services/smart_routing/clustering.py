"""Server-side territory clustering — tenant-agnostic, pure functions.

When a territory has more located entities than the configured
``cluster_threshold``, the service collapses dense areas into
:class:`~smart_routing.models.ClusterPin` markers (the "server" side of
client-vs-server clustering; below the threshold the FE clusters individual
pins itself). Clustering is a simple, deterministic geographic grid bucket:
entities whose coordinates round to the same cell at ``precision`` decimal
places join a bucket, and any bucket with ``>= min_size`` members becomes one
cluster pin (with a NE/SW :class:`~smart_routing.models.Bounds`); sparser
buckets stay individual pins.

Deterministic by construction (stable bucket order, ``c1``/``c2``… ids) so the
same territory always produces the same clusters — important for the strict,
snapshot-tested contract.

Copied from ``smart_routing/services/clustering.py``. Unchanged.
The card models are field insights' copy (``domain/smart_routing.py``).
"""

from __future__ import annotations

from typing import Optional

from control_plane.features.field_insights.domain.smart_routing import (
    Bounds,
    ClusterPin,
    GeoPoint,
    Label,
    TerritoryEntity,
    make_pin_id,
)


def _make_cluster_pin(
    group: list[TerritoryEntity], index: int, area: Optional[str]
) -> ClusterPin:
    """Build a cluster marker for a bucket of co-located entities."""
    lats = [e.lat for e in group]
    lngs = [e.lng for e in group]
    center_lat = sum(lats) / len(lats)
    center_lng = sum(lngs) / len(lngs)
    return ClusterPin(
        pin_id=make_pin_id("cluster", f"c{index}"),
        latitude=center_lat,
        longitude=center_lng,
        count=len(group),
        label=Label(primary=str(len(group)), secondary=area),
        bounds=Bounds(
            ne=GeoPoint(latitude=max(lats), longitude=max(lngs)),
            sw=GeoPoint(latitude=min(lats), longitude=min(lngs)),
        ),
    )


def cluster_entities(
    entities: list[TerritoryEntity],
    *,
    precision: int,
    min_size: int,
) -> tuple[list[TerritoryEntity], list[ClusterPin], int]:
    """Bucket ``entities`` into a coordinate grid and split into individuals +
    clusters.

    Returns ``(individuals, cluster_pins, clustered_count)`` where
    ``individuals`` keep their own pins, ``cluster_pins`` stand in for the
    collapsed dense buckets, and ``clustered_count`` is how many entities were
    folded into clusters (``mapped = individuals + clustered_count``).
    """
    buckets: dict[tuple[float, float], list[TerritoryEntity]] = {}
    order: list[tuple[float, float]] = []
    for entity in entities:
        cell = (round(entity.lat, precision), round(entity.lng, precision))
        if cell not in buckets:
            buckets[cell] = []
            order.append(cell)
        buckets[cell].append(entity)

    individuals: list[TerritoryEntity] = []
    clusters: list[ClusterPin] = []
    clustered_count = 0
    cluster_index = 0
    for cell in order:
        group = buckets[cell]
        if len(group) >= min_size:
            cluster_index += 1
            # Borrow a member's secondary label (e.g. area name) when present.
            area = next((e.label.secondary for e in group if e.label.secondary), None)
            clusters.append(_make_cluster_pin(group, cluster_index, area))
            clustered_count += len(group)
        else:
            individuals.extend(group)
    return individuals, clusters, clustered_count
