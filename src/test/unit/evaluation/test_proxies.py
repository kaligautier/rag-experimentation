"""Check which requests skip the system proxy, without reading its real settings."""

from importlib import import_module
from pathlib import Path

import pytest


@pytest.fixture
def proxies(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]))
    module = import_module("eval.proxies")
    monkeypatch.setattr(module, "proxy_bypass", lambda host: host == "excepted.test")
    return module


@pytest.mark.parametrize(
    "url",
    ["http://127.0.0.1:8001", "http://localhost:8001", "http://[::1]:8001"],
)
def should_reach_a_loopback_address_directly(proxies, url):
    assert proxies.direct_mounts(url) == {url: None}


def should_honour_the_exceptions_of_the_system_proxy(proxies):
    url = "https://excepted.test/api"
    assert proxies.direct_mounts(url) == {url: None}


def should_leave_the_system_proxy_to_any_other_host(proxies):
    assert proxies.direct_mounts("https://other.test/api") is None
