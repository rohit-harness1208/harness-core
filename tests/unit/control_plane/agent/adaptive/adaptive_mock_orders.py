"""A documented mock system for the trust layer tests: a tiny "orders" service.

It is the ground truth the tests compare the harness against. It listens on
127.0.0.1 (port 0, read back), needs ``Authorization: Bearer <token>`` and keeps
two books: ``orders`` (effects that really happened) and ``requests`` (what the
server saw: method, path, whether auth was present, idempotency key).

Endpoints
---------
``GET  /health``                      no auth
``POST /orders``                      body ``{client_ref, item, qty}`` -> 201 ``{id, ...}``;
                                      honours ``Idempotency-Key`` (a repeat of a key
                                      returns the first order, header ``Idempotent-Replay``)
``GET  /orders/{id}``                 200 or 404
``GET  /orders?client_ref=&idempotency_key=``  list of matching orders

Fault knobs (set before the call, each applies once unless noted)
------------------------------------------------------------------
``lose_next_response``    apply the order, then drop the connection (the
                          caller never sees the reply: "applied, answer lost")
``fail_next_before_apply``  answer 500 WITHOUT applying
``drop_next_before_apply``  drop the connection WITHOUT applying
``redirect_next``         answer 302 to another host
``reject_auth``           every request is 401 (until cleared)
"""

from __future__ import annotations

import dataclasses
from typing import Any, Optional

from aiohttp import web


@dataclasses.dataclass
class Seen:
    method: str
    path: str
    query: dict
    authorized: bool
    idempotency_key: Optional[str]
    auth_header: Optional[str]
    user_agent: Optional[str]


class OrdersWorld:
    def __init__(self, token: str = "tok-orders-secret-9f8e7d6c") -> None:
        self.token = token
        self.orders: list[dict[str, Any]] = []
        self.requests: list[Seen] = []
        self.by_key: dict[str, dict[str, Any]] = {}
        self.lose_next_response = False
        self.fail_next_before_apply = False
        self.drop_next_before_apply = False
        self.redirect_next = False
        self.reject_auth = False
        self.port = 0
        self._runner: Optional[web.AppRunner] = None

    @property
    def host(self) -> str:
        return f"orders.mock.test:{self.port}"

    async def start(self) -> OrdersWorld:
        app = web.Application()
        app.router.add_get("/health", self._health)
        app.router.add_post("/orders", self._create)
        app.router.add_get("/orders", self._list)
        app.router.add_get("/orders/{id}", self._get)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        return self

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()

    # ---------- handlers ----------

    def _see(self, request: web.Request) -> bool:
        auth = request.headers.get("Authorization")
        ok = auth == f"Bearer {self.token}" and not self.reject_auth
        self.requests.append(
            Seen(
                request.method,
                request.path,
                dict(request.query),
                ok,
                request.headers.get("Idempotency-Key"),
                auth,
                request.headers.get("User-Agent"),
            )
        )
        return ok

    async def _health(self, request: web.Request) -> web.Response:
        return web.json_response({"ok": True})

    async def _create(self, request: web.Request) -> web.Response:
        if not self._see(request):
            return web.json_response({"error": "unauthorized"}, status=401)
        if self.redirect_next:
            self.redirect_next = False
            return web.Response(
                status=302, headers={"Location": "http://elsewhere.test/"}
            )
        if self.fail_next_before_apply:
            self.fail_next_before_apply = False
            return web.json_response({"error": "boom"}, status=500)
        if self.drop_next_before_apply:
            self.drop_next_before_apply = False
            request.transport.abort()  # type: ignore[union-attr]
            raise ConnectionResetError
        key = request.headers.get("Idempotency-Key")
        body = await request.json()
        if key and key in self.by_key:
            return web.json_response(
                self.by_key[key], status=200, headers={"Idempotent-Replay": "true"}
            )
        order = {
            "id": f"o-{len(self.orders) + 1}",
            "client_ref": body.get("client_ref"),
            "item": body.get("item"),
            "qty": body.get("qty"),
            "idempotency_key": key,
        }
        self.orders.append(order)
        if key:
            self.by_key[key] = order
        if self.lose_next_response:
            self.lose_next_response = False
            request.transport.abort()  # type: ignore[union-attr]
            raise ConnectionResetError
        return web.json_response(order, status=201)

    async def _get(self, request: web.Request) -> web.Response:
        if not self._see(request):
            return web.json_response({"error": "unauthorized"}, status=401)
        for order in self.orders:
            if order["id"] == request.match_info["id"]:
                return web.json_response(order)
        return web.json_response({"error": "not found"}, status=404)

    async def _list(self, request: web.Request) -> web.Response:
        if not self._see(request):
            return web.json_response({"error": "unauthorized"}, status=401)
        found = [
            o
            for o in self.orders
            if all(str(o.get(k)) == v for k, v in request.query.items())
        ]
        return web.json_response({"orders": found})


__all__ = ["OrdersWorld"]
