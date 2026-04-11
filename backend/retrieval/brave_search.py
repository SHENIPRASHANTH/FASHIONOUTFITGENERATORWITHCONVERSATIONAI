import os
from typing import Iterable
from urllib.parse import urlparse

import requests
from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv(usecwd=True))

BRAVE_SEARCH_URL = "https://api.search.brave.com/res/v1/web/search"
DEFAULT_COUNTRY = "IN"
DEFAULT_SEARCH_LANG = "en"
DEFAULT_COUNT = 10
DEFAULT_TIMEOUT_SECONDS = 12


class BraveSearchConfigError(RuntimeError):
    pass


class BraveSearchRequestError(RuntimeError):
    pass


def is_brave_search_configured():
    return bool(os.getenv("BRAVE_SEARCH_API_KEY"))


def get_brave_search_api_key():
    api_key = os.getenv("BRAVE_SEARCH_API_KEY")
    if not api_key:
        raise BraveSearchConfigError(
            "BRAVE_SEARCH_API_KEY is missing. Add it to backend/.env before using Brave Search."
        )
    return api_key


def _build_site_query(query: str, domains: Iterable[str] | None = None):
    cleaned_query = str(query or "").strip()
    if not domains:
        return cleaned_query

    normalized_domains = [domain.strip() for domain in domains if str(domain).strip()]
    if not normalized_domains:
        return cleaned_query

    domain_clause = " OR ".join(f"site:{domain}" for domain in normalized_domains)
    return f"{cleaned_query} ({domain_clause})".strip()


def _normalize_web_result(result):
    page_url = result.get("url", "")
    parsed_url = urlparse(page_url)
    thumbnail = None
    profile = result.get("profile") or {}
    if isinstance(profile, dict):
        thumbnail = profile.get("img")

    return {
        "title": result.get("title", ""),
        "url": page_url,
        "description": result.get("description", ""),
        "source_domain": parsed_url.netloc,
        "thumbnail": thumbnail,
        "language": result.get("language", ""),
        "age": result.get("age", ""),
        "page_age": result.get("page_age", ""),
    }


def search_brave_web(
    query,
    *,
    count=DEFAULT_COUNT,
    country=DEFAULT_COUNTRY,
    search_lang=DEFAULT_SEARCH_LANG,
    domains=None,
    timeout=DEFAULT_TIMEOUT_SECONDS,
    extra_params=None,
):
    final_query = _build_site_query(query, domains=domains)
    params = {
        "q": final_query,
        "count": count,
        "country": country,
        "search_lang": search_lang,
    }
    if extra_params:
        params.update(extra_params)

    response = requests.get(
        BRAVE_SEARCH_URL,
        headers={
            "Accept": "application/json",
            "Accept-Encoding": "gzip",
            "X-Subscription-Token": get_brave_search_api_key(),
        },
        params=params,
        timeout=timeout,
    )

    if response.status_code != 200:
        raise BraveSearchRequestError(
            f"Brave Search failed with status {response.status_code}: {response.text[:300]}"
        )

    payload = response.json()
    web_results = ((payload.get("web") or {}).get("results") or [])
    normalized_results = [_normalize_web_result(result) for result in web_results]

    return {
        "query": final_query,
        "results": normalized_results,
        "total_results": len(normalized_results),
        "configured": True,
    }
