"""Web fetch tools — Hacker News, AI news feeds, general page fetch."""

from __future__ import annotations

import asyncio
from typing import Any

import feedparser
import httpx
import structlog
from bs4 import BeautifulSoup

log = structlog.get_logger(__name__)

# RSS / Atom feeds relevant to AI professionals
_AI_NEWS_FEEDS = {
    "the_batch": "https://www.deeplearning.ai/the-batch/feed/",
    "ai_weekly": "https://aiweekly.co/issues.rss",
    "import_ai": "https://jack-clark.net/feed/",
    "huggingface_papers": "https://huggingface.co/papers.rss",
    "ml_news": "https://mlnews.dev/rss.xml",
}

_HN_ALGOLIA_URL = "https://hn.algolia.com/api/v1/search"


async def fetch_hackernews_top(
    query: str = "AI machine learning LLM",
    hours_back: int = 24,
    max_results: int = 15,
) -> list[dict[str, Any]]:
    """Fetch top Hacker News stories matching an AI/ML query from the last N hours."""
    params = {
        "query": query,
        "tags": "story",
        "numericFilters": f"created_at_i>{int(asyncio.get_event_loop().time()) - hours_back * 3600}",
        "hitsPerPage": max_results,
    }
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(_HN_ALGOLIA_URL, params=params)
        resp.raise_for_status()
        data = resp.json()

    stories = []
    for hit in data.get("hits", []):
        stories.append(
            {
                "title": hit.get("title", ""),
                "url": hit.get("url", f"https://news.ycombinator.com/item?id={hit.get('objectID')}"),
                "score": hit.get("points", 0),
                "comments": hit.get("num_comments", 0),
                "author": hit.get("author", ""),
                "created_at": hit.get("created_at", ""),
                "hn_url": f"https://news.ycombinator.com/item?id={hit.get('objectID')}",
            }
        )

    log.info("hn.fetched", query=query, found=len(stories))
    return sorted(stories, key=lambda s: s["score"], reverse=True)


def fetch_ai_news_feed(
    feed_name: str = "huggingface_papers",
    max_items: int = 10,
) -> list[dict[str, Any]]:
    """Fetch items from a named AI news RSS feed.

    feed_name options: the_batch, ai_weekly, import_ai, huggingface_papers, ml_news
    """
    url = _AI_NEWS_FEEDS.get(feed_name)
    if not url:
        available = list(_AI_NEWS_FEEDS.keys())
        raise ValueError(f"Unknown feed '{feed_name}'. Available: {available}")

    feed = feedparser.parse(url)
    items = []
    for entry in feed.entries[:max_items]:
        items.append(
            {
                "title": entry.get("title", ""),
                "url": entry.get("link", ""),
                "summary": entry.get("summary", "")[:500],
                "published": entry.get("published", ""),
                "author": entry.get("author", ""),
                "feed": feed_name,
            }
        )

    return items


def list_available_feeds() -> list[str]:
    """Return the list of available AI news feed names."""
    return list(_AI_NEWS_FEEDS.keys())


async def fetch_page_content(url: str, max_chars: int = 4000) -> dict[str, Any]:
    """Fetch and extract readable text from a web page URL.

    Strips navigation, scripts, and boilerplate. Returns the first
    max_chars characters of main content.
    """
    async with httpx.AsyncClient(
        timeout=20.0,
        follow_redirects=True,
        headers={"User-Agent": "APEX-Agent/0.1 (personal AI assistant)"},
    ) as client:
        resp = await client.get(url)
        resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")

    # Remove boilerplate
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

    text = soup.get_text(separator="\n", strip=True)
    lines = [l for l in text.splitlines() if len(l.strip()) > 40]
    content = "\n".join(lines)[:max_chars]

    return {
        "url": url,
        "title": soup.title.string if soup.title else "",
        "content": content,
        "char_count": len(content),
    }
