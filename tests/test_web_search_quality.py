from __future__ import annotations

import asyncio
import base64
from types import SimpleNamespace
from urllib.parse import quote

import httpx

from jarvis.plugins import web_tools
from jarvis.plugins.registry import PluginRegistry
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


def test_official_index_search_returns_matching_documentation(monkeypatch):
    def serve_index(request):
        assert str(request.url) == "https://docs.ollama.com/llms.txt"
        return httpx.Response(200, text=(
            "- [Quickstart](https://docs.ollama.com/quickstart.md)\n"
            "- [Introduction](https://docs.ollama.com/api/introduction.md)\n"
            "- [Unofficial API](https://docs.ollama.com.example.org/api/introduction.md)\n"
        ))

    client = httpx.AsyncClient(transport=httpx.MockTransport(serve_index))
    monkeypatch.setattr(web_tools.httpx, "AsyncClient", lambda **kwargs: client)

    assert asyncio.run(web_tools._ollama_docs_index("official Ollama API documentation", 3)) == [
        {"title": "Introduction", "url": "https://docs.ollama.com/api/introduction", "snippet": ""},
    ]


def test_ollama_docs_search_ignores_download_pages_and_uses_the_index(monkeypatch):
    async def search(provider, query, limit):
        assert query == "site:docs.ollama.com Ollama API documentation"
        return [{"title": "Download Ollama", "url": "https://ollama.com/download/windows"}]

    async def index(query, limit):
        return [{"title": "API Introduction", "url": "https://docs.ollama.com/api/introduction"}]

    registry = PluginRegistry(SimpleNamespace(plugins={"web_tools": SimpleNamespace(provider="brave")}))
    web_tools.register(registry)
    monkeypatch.setattr(web_tools, "_do_search", search)
    monkeypatch.setattr(web_tools, "_ollama_docs_index", index)

    result = asyncio.run(registry.get("web_search").invoke({"query": "site:ollama.com Ollama API documentation"}))

    assert "https://docs.ollama.com/api/introduction" in result
    assert "https://ollama.com/download/windows" not in result


def test_web_fetch_uses_httpx_supported_encodings(monkeypatch):
    client_factory = httpx.AsyncClient

    def serve_page(request):
        return httpx.Response(200, text="<main>Readable documentation</main>")

    def client_with_transport(**kwargs):
        assert "accept-encoding" not in httpx.Headers(kwargs["headers"])
        return client_factory(transport=httpx.MockTransport(serve_page), **kwargs)

    registry = PluginRegistry(SimpleNamespace(plugins={}))
    web_tools.register(registry)
    monkeypatch.setattr(web_tools.httpx, "AsyncClient", client_with_transport)

    result = asyncio.run(registry.get("web_fetch").invoke({"url": "https://docs.ollama.com/api/introduction"}))

    assert "HTTP_STATUS: 200" in result
    assert "EXTRACTED_TEXT_BEGIN\nReadable documentation\nEXTRACTED_TEXT_END" in result
