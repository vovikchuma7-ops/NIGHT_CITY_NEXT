from __future__ import annotations

import base64
from urllib.parse import quote

from jarvis.plugins.web_tools import _is_host_or_subdomain, _unwrap_bing_redirect


def test_official_host_filter_accepts_ollama_and_subdomains():
    assert _is_host_or_subdomain("https://ollama.com/docs", "ollama.com")
    assert _is_host_or_subdomain("https://docs.ollama.com/guide", "ollama.com")


def test_official_host_filter_rejects_lookalike_and_unrelated_hosts():
    assert not _is_host_or_subdomain("https://notollama.com/docs", "ollama.com")
    assert not _is_host_or_subdomain("https://ollama.com.example.org/docs", "ollama.com")
    assert not _is_host_or_subdomain("https://bing.com/search", "ollama.com")


def test_unwrap_bing_tracking_url_decodes_a1_base64_destination():
    target = "https://ollama.com/docs"
    token = base64.urlsafe_b64encode(target.encode("utf-8")).decode("ascii").rstrip("=")
    tracking = f"https://www.bing.com/ck/a?u={quote('a1' + token)}&ntb=1"
    assert _unwrap_bing_redirect(tracking) == target


def test_unwrap_bing_redirect_leaves_regular_urls_unchanged():
    target = "https://ollama.com/docs"
    assert _unwrap_bing_redirect(target) == target
