"""Decide when a request to the evaluated API must skip the system proxy."""

from ipaddress import ip_address
from urllib.request import proxy_bypass

import httpx


def _is_loopback(host: str) -> bool:
    try:
        return ip_address(host).is_loopback
    except ValueError:  # A name, not an address.
        return host == "localhost"


def direct_mounts(url: str) -> dict[str, None] | None:
    """The ``mounts`` of an httpx client that reaches ``url`` directly when it must.

    httpx reads the system proxy but not the exceptions of macOS. A loopback address
    is always direct: from the proxy, it would name the proxy's own machine.
    """
    host = httpx.URL(url).host
    return {url: None} if _is_loopback(host) or proxy_bypass(host) else None
