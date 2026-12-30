"""Check of the ``Host`` header, against DNS rebinding.

A web page can point its own domain name at 127.0.0.1. The browser then takes this API
for the site of the page, and lets the page read its answers. The page cannot choose the
``Host`` header: it keeps the name of its site, which gives it away.

This is not an access control: any client but a browser writes the ``Host`` it wants.
"""

import re
from collections.abc import Awaitable, Callable, Iterable

from fastapi import Request
from fastapi.responses import Response
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Receive, Scope, Send

from app.utils.error import AppError, HostNotAllowedError

LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "[::1]"})
# They hold nothing to protect, and a health check can call a container by its address.
OPEN_PATHS = frozenset({"/health", "/version"})
# A name, an IPv4 address or an IPv6 address in brackets, then maybe a port. Any other
# text has no name: "127.0.0.1:8000.example.com" must not be read as 127.0.0.1.
_HOST = re.compile(r"(\[[0-9a-f:.]+\]|[^\s:\[\]@/]+)(?::\d+)?", re.IGNORECASE)

RefuseRequest = Callable[[Request, AppError], Awaitable[Response]]


def _host_name(host: str) -> str | None:
    match = _HOST.fullmatch(host)
    return match[1].lower() if match else None


class HostCheckMiddleware:
    """Answer only the requests sent to a name of this machine, or to an allowed one."""

    def __init__(
        self, app: ASGIApp, *, allowed_hosts: Iterable[str], refuse: RefuseRequest
    ) -> None:
        self._app = app
        # Read like the header: a name copied from an error, with its port, works too.
        # An entry without a name is left out: None would allow any unreadable header.
        names = {name for host in allowed_hosts if (name := _host_name(host))}
        self._allowed = LOCAL_HOSTS | names
        self._refuse = refuse

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Pass the request on, or answer 403 before any route sees it."""
        if scope["type"] not in ("http", "websocket") or scope["path"] in OPEN_PATHS:
            await self._app(scope, receive, send)
            return

        host = Headers(scope=scope).get("host", "")
        if _host_name(host) in self._allowed:
            await self._app(scope, receive, send)
        elif scope["type"] == "websocket":
            # Closed before it is accepted: the server answers 403.
            await send({"type": "websocket.close", "code": 1008})
        else:
            error = HostNotAllowedError(details={"host": host[:255]})
            response = await self._refuse(Request(scope), error)
            await response(scope, receive, send)
