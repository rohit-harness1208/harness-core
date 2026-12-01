"""Read-only stand-ins for tables another package owns.

Only a table's owner may import its model, so a repository that reads another
owner's table builds a ``table()`` stand-in with the model's column types
(values bind the same way) and wraps it in ``ModelLike``, which reads like the
model in copied query code: ``User.email_id`` is the column,
``.join(Tenant, ...)`` / ``.select_from(User)`` / ``.correlate(SessionModel)``
/ ``db.query(User)`` take it as the table, and ``SessionModel.alias()`` stands
in for ``aliased(SessionModel)``. Moved from the analytics feature's
``repositories/_tables.py`` (phase 7) when call logging needed it too.
"""

from __future__ import annotations


class ModelLike:
    def __init__(self, from_clause) -> None:
        self.__from = from_clause

    def __getattr__(self, name: str):
        try:
            return self.__from.c[name]
        except KeyError:
            raise AttributeError(name) from None

    def __clause_element__(self):
        return self.__from

    def alias(self) -> ModelLike:
        return ModelLike(self.__from.alias())
