"""Unit tests for Phase 5 outside signals (feeds + keyword/concept extraction).

HTTP is mocked with ``httpx.MockTransport`` (no real network).  Covers:
- RSS 2.0 / Atom 1.0 / arXiv astro-ph / Quanta Magazine / Phys.org feed parsing.
- r/space and r/askscience parsing from both Atom ``.rss`` and ``.json`` feeds.
- Missing values stay ``None`` (never empty string or 0).
- Per-feed failure isolation: one failing feed does not drop the others.
- Specific-name extraction (planets, comets, missions, catalogs), curiosity
  concept phrases, and blocklist / generic-noise filtering.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import json
from typing import Any

import httpx

from youtube_radar.signals import (
    DEFAULT_FEEDS,
    OutsideSignalFetcher,
    SignalFetchError,
    SignalItem,
    extract_signal_keywords,
    parse_feed,
)

# --------------------------------------------------------------------------- #
# feed fixtures
# --------------------------------------------------------------------------- #

NASA_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>NASA News</title>
    <item>
      <title>NASA's Europa Clipper Confirms Water Vapor</title>
      <link>https://www.nasa.gov/news/europa-clipper-water</link>
      <pubDate>Fri, 26 Dec 2026 14:30:00 +0000</pubDate>
      <description><![CDATA[<p>Europa Clipper finds water vapor near Europa.</p>]]></description>
    </item>
    <item>
      <title>Webb Studies K2-18b</title>
      <pubDate>Thu, 25 Dec 2026 09:00:00 +0000</pubDate>
      <description><![CDATA[<p>JWST observes K2-18b.</p>]]></description>
    </item>
  </channel>
</rss>
"""

ESA_ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>ESA Space News</title>
  <entry>
    <title>Hera mission passes Mars</title>
    <link rel="alternate" href="https://www.esa.int/News/Hera_Mars"/>
    <id>tag:esa.int,2026:news-1</id>
    <updated>2026-12-24T12:00:00Z</updated>
    <published>2026-12-24T11:30:00Z</published>
    <summary>ESA's Hera spacecraft flew past Mars.</summary>
  </entry>
  <entry>
    <title>Gaia data release</title>
    <link rel="alternate" href="https://www.esa.int/News/Gaia_DR4"/>
    <updated>2026-12-23T08:00:00Z</updated>
  </entry>
</feed>
"""

ARXIV_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>arXiv astro-ph</title>
    <item>
      <title>Atmospheric retrieval of TOI-700 d</title>
      <link>https://arxiv.org/abs/2612.00001</link>
      <pubDate>Mon, 22 Dec 2026 00:00:00 -0500</pubDate>
      <description>arXiv:2612.00001v1 [astro-ph.EP]</description>
    </item>
  </channel>
</rss>
"""

REDDIT_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>r/space</title>
  <entry>
    <title>Comet C/2025 A1 is visible tonight</title>
    <link rel="alternate" href="https://www.reddit.com/r/space/comments/abc123/comet/"/>
    <id>t3_abc123</id>
    <updated>2026-12-26T18:00:00+00:00</updated>
    <content type="html">&lt;p&gt;Interstellar comet 3I/ATLAS too.&lt;/p&gt;</content>
  </entry>
  <entry>
    <title>Entry with no link or content</title>
  </entry>
</feed>
"""

REDDIT_JSON = {
    "data": {
        "children": [
            {
                "kind": "t3",
                "data": {
                    "title": "TRAPPIST-1e discussion",
                    "permalink": "/r/space/comments/xyz789/trappist/",
                    "created_utc": 1798308000.0,
                    "selftext": "Is TRAPPIST-1e habitable?",
                },
            },
            {
                "kind": "t3",
                "data": {
                    "title": "Minimal post",
                    "permalink": "/r/space/comments/min1/min/",
                },
            },
        ]
    }
}

QUANTA_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:content="http://purl.org/rss/1.0/modules/content/">
  <channel>
    <title>Quanta Magazine</title>
    <item>
      <title>How Time Crystals Challenge the Laws of Thermodynamics</title>
      <link>https://www.quantamagazine.org/time-crystals-20261226/</link>
      <pubDate>Sat, 26 Dec 2026 15:00:00 +0000</pubDate>
      <description><![CDATA[<p>Physicists probe new phases of time crystals and dark energy.</p>]]></description>
    </item>
    <item>
      <title>The 3-Body Problem Gets a Surprising Solution</title>
      <link>https://www.quantamagazine.org/three-body-20261225/</link>
      <pubDate>Fri, 25 Dec 2026 12:00:00 +0000</pubDate>
    </item>
  </channel>
</rss>
"""

PHYSORG_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Space News - Phys.org</title>
    <item>
      <title>New clues on the origin of water on Earth</title>
      <link>https://phys.org/news/2026-12-origin-water-earth.html</link>
      <pubDate>Sat, 26 Dec 2026 10:00:00 +0000</pubDate>
      <description>Samples shed light on the origin of water and the Hubble tension.</description>
    </item>
  </channel>
</rss>
"""

ASKSCIENCE_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>r/askscience</title>
  <entry>
    <title>Why does the Fermi paradox remain unsolved?</title>
    <link rel="alternate" href="https://www.reddit.com/r/askscience/comments/ask123/fermi/"/>
    <id>t3_ask123</id>
    <updated>2026-12-26T20:00:00+00:00</updated>
    <content type="html">&lt;p&gt;Curious about the physics of quantum entanglement too.&lt;/p&gt;</content>
  </entry>
</feed>
"""

ASKSCIENCE_JSON = {
    "data": {
        "children": [
            {
                "kind": "t3",
                "data": {
                    "title": "What is the Mpemba effect?",
                    "permalink": "/r/askscience/comments/ask456/mpemba/",
                    "created_utc": 1798315200.0,
                    "selftext": "Can hot water really freeze faster than cold water?",
                },
            }
        ]
    }
}


def _run(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


# --------------------------------------------------------------------------- #
# parsing tests
# --------------------------------------------------------------------------- #


def test_parse_nasa_rss_items_and_missing_values_are_none():
    items = parse_feed(NASA_RSS, source="nasa")
    assert len(items) == 2
    first, second = items
    assert isinstance(first, SignalItem)
    assert first.source == "nasa"
    assert first.title == "NASA's Europa Clipper Confirms Water Vapor"
    assert first.url == "https://www.nasa.gov/news/europa-clipper-water"
    assert first.published_at == _dt.datetime(
        2026, 12, 26, 14, 30, tzinfo=_dt.timezone.utc
    )
    assert first.summary == "Europa Clipper finds water vapor near Europa."

    # Missing <link> must be None, never "".
    assert second.url is None
    assert second.title == "Webb Studies K2-18b"
    assert second.summary == "JWST observes K2-18b."


def test_parse_esa_atom_prefers_alternate_link_and_published_date():
    items = parse_feed(ESA_ATOM, source="esa", content_type="application/atom+xml")
    assert len(items) == 2
    first = items[0]
    assert first.source == "esa"
    assert first.title == "Hera mission passes Mars"
    assert first.url == "https://www.esa.int/News/Hera_Mars"
    assert first.published_at == _dt.datetime(
        2026, 12, 24, 11, 30, tzinfo=_dt.timezone.utc
    )
    assert first.summary == "ESA's Hera spacecraft flew past Mars."

    # Entry with no <summary> keeps summary=None, falls back to <updated>.
    second = items[1]
    assert second.summary is None
    assert second.published_at == _dt.datetime(
        2026, 12, 23, 8, 0, tzinfo=_dt.timezone.utc
    )


def test_parse_arxiv_rss():
    items = parse_feed(ARXIV_RSS, source="arxiv")
    assert len(items) == 1
    item = items[0]
    assert item.source == "arxiv"
    assert item.title == "Atmospheric retrieval of TOI-700 d"
    assert item.url == "https://arxiv.org/abs/2612.00001"
    assert item.published_at == _dt.datetime(
        2026, 12, 22, 5, 0, tzinfo=_dt.timezone.utc
    )
    assert item.summary == "arXiv:2612.00001v1 [astro-ph.EP]"


def test_parse_reddit_rss_atom():
    items = parse_feed(REDDIT_RSS, source="reddit")
    assert len(items) == 2
    first = items[0]
    assert first.title == "Comet C/2025 A1 is visible tonight"
    assert first.url == "https://www.reddit.com/r/space/comments/abc123/comet/"
    assert first.published_at == _dt.datetime(
        2026, 12, 26, 18, 0, tzinfo=_dt.timezone.utc
    )
    assert first.summary == "Interstellar comet 3I/ATLAS too."

    second = items[1]
    assert second.url is None
    assert second.published_at is None
    assert second.summary is None


def test_parse_reddit_json():
    payload = json.dumps(REDDIT_JSON).encode()
    items = parse_feed(payload, source="reddit", content_type="application/json")
    assert len(items) == 2
    first = items[0]
    assert first.source == "reddit"
    assert first.title == "TRAPPIST-1e discussion"
    assert first.url == "https://www.reddit.com/r/space/comments/xyz789/trappist/"
    assert first.published_at == _dt.datetime.fromtimestamp(
        1798308000.0, tz=_dt.timezone.utc
    )
    assert first.summary == "Is TRAPPIST-1e habitable?"

    second = items[1]
    assert second.summary is None
    assert second.published_at is None


def test_parse_feed_malformed_xml_raises_signal_fetch_error():
    try:
        parse_feed("<rss><channel><item>", source="nasa")
    except SignalFetchError as exc:
        assert exc.source == "nasa"
    else:  # pragma: no cover - failure message
        raise AssertionError("expected SignalFetchError for malformed XML")


# --------------------------------------------------------------------------- #
# fetcher tests
# --------------------------------------------------------------------------- #


def _transport(responses: dict[str, Any]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url not in responses:
            return httpx.Response(404, text="not found")
        entry = responses[url]
        if isinstance(entry, Exception):
            raise entry
        if isinstance(entry, tuple):
            status, body, content_type = entry
            return httpx.Response(status, content=body, headers={"content-type": content_type})
        body = entry
        if isinstance(body, str):
            body = body.encode()
        content_type = "application/atom+xml" if b"<feed" in body else "application/rss+xml"
        return httpx.Response(200, content=body, headers={"content-type": content_type})

    return httpx.MockTransport(handler)


def test_fetcher_fetches_all_four_sources():
    feeds = {
        "nasa": "https://example.test/nasa.xml",
        "esa": "https://example.test/esa.xml",
        "arxiv": "https://example.test/arxiv.xml",
        "reddit": "https://example.test/reddit.json",
    }
    transport = _transport(
        {
            feeds["nasa"]: NASA_RSS,
            feeds["esa"]: ESA_ATOM,
            feeds["arxiv"]: ARXIV_RSS,
            feeds["reddit"]: json.dumps(REDDIT_JSON),
        }
    )
    fetcher = OutsideSignalFetcher(feeds=feeds, transport=transport)
    items = fetcher.fetch_all()
    assert fetcher.last_errors == {}
    by_source = {}
    for item in items:
        by_source.setdefault(item.source, []).append(item)
    assert len(by_source["nasa"]) == 2
    assert len(by_source["esa"]) == 2
    assert len(by_source["arxiv"]) == 1
    assert len(by_source["reddit"]) == 2
    # Star items carry their source key.
    assert by_source["arxiv"][0].title == "Atmospheric retrieval of TOI-700 d"


def test_fetcher_partial_failure_is_isolated():
    feeds = {
        "nasa": "https://example.test/nasa.xml",
        "esa": "https://example.test/esa.xml",
        "arxiv": "https://example.test/arxiv.xml",
        "reddit": "https://example.test/reddit.xml",
    }
    transport = _transport(
        {
            feeds["nasa"]: (500, b"server error", "text/plain"),
            feeds["esa"]: ESA_ATOM,
            feeds["arxiv"]: httpx.ConnectError("connection refused"),
            # reddit intentionally returns 404 via missing mapping
        }
    )
    fetcher = OutsideSignalFetcher(feeds=feeds, transport=transport)
    items = fetcher.fetch_all()

    # Only ESA succeeded; the other three failures are recorded per feed.
    assert [i.source for i in items] == ["esa", "esa"]
    assert set(fetcher.last_errors) == {"nasa", "arxiv", "reddit"}
    assert "500" in fetcher.last_errors["nasa"]
    assert "reddit" in fetcher.last_errors["reddit"]


def test_fetcher_single_feed_with_bad_xml_returns_empty_and_records_error():
    feeds = {"nasa": "https://example.test/broken.xml"}
    transport = _transport({feeds["nasa"]: ("<rss><channel><item>")})
    fetcher = OutsideSignalFetcher(feeds=feeds, transport=transport)
    items = fetcher.fetch_feed("nasa")
    assert items == []
    assert "nasa" in fetcher.last_errors


def test_fetcher_fetch_feed_raise_on_error():
    feeds = {"nasa": "https://example.test/missing.xml"}
    transport = _transport({})
    fetcher = OutsideSignalFetcher(feeds=feeds, transport=transport)
    try:
        fetcher.fetch_feed("nasa", raise_on_error=True)
    except SignalFetchError as exc:
        assert exc.source == "nasa"
        assert exc.status == 404
    else:  # pragma: no cover
        raise AssertionError("expected SignalFetchError")


def test_fetcher_supports_awaiting_fetch_all_and_async_client():
    feeds = {"nasa": "https://example.test/nasa.xml"}
    transport = _transport({feeds["nasa"]: NASA_RSS})
    fetcher = OutsideSignalFetcher(feeds=feeds, transport=transport)

    # Both `await fetcher.fetch_all()` and the dedicated async method work.
    awaited = _run(_await_result(fetcher.fetch_all()))
    assert [i.title for i in awaited] == [
        "NASA's Europa Clipper Confirms Water Vapor",
        "Webb Studies K2-18b",
    ]

    async def go():
        async with OutsideSignalFetcher(feeds=feeds, transport=transport) as f:
            return await f.fetch_all_async()

    async_items = _run(go())
    assert len(async_items) == 2


async def _await_result(awaitable):
    return await awaitable


# --------------------------------------------------------------------------- #
# keyword extraction tests
# --------------------------------------------------------------------------- #


def test_extract_specific_planet_comet_mission_names():
    items = [
        SignalItem(
            source="nasa",
            title="NASA's Europa Clipper studies K2-18b and TOI-700 d",
            summary="JWST also observed TRAPPIST-1e.",
        ),
        SignalItem(
            source="reddit",
            title="Interstellar comet 3I/ATLAS and Comet C/2025 A1",
            summary="C/2025 A1 brightens.",
        ),
        SignalItem(
            source="arxiv",
            title="New paper on 3I/ATLAS",
            summary="",
        ),
    ]
    keywords = extract_signal_keywords(items)
    for expected in (
        "Europa Clipper",
        "K2-18b",
        "TOI-700 d",
        "JWST",
        "TRAPPIST-1e",
        "3I/ATLAS",
        "C/2025 A1",
    ):
        assert expected in keywords, f"missing {expected!r} in {keywords!r}"

    # Deduped across items (3I/ATLAS appears twice).
    assert keywords.count("3I/ATLAS") == 1
    # Feed/organisation names and generic words are not keywords.
    for noise in ("NASA", "NASA's", "space", "planet", "study", "paper"):
        assert noise not in keywords


def test_extract_filters_generic_noise():
    items = [
        SignalItem(
            source="reddit",
            title="New study reveals giant planet in deep space",
            summary="Astronomers say the discovery is important for science.",
        ),
        SignalItem(
            source="esa",
            title="Solar System and Milky Way galaxy news",
            summary="Black hole research from the research team.",
        ),
    ]
    assert extract_signal_keywords(items) == []


def test_extract_blocklist_terms_are_removed_case_insensitively():
    items = [
        SignalItem(
            source="reddit",
            title="Flat Earth fans claim JWST found K2-18b portal",
            summary="Astrology and 3I/ATLAS mentioned.",
        )
    ]
    keywords = extract_signal_keywords(
        items, blocklist_terms=["flat earth", "ASTROLOGY", "JWST"]
    )
    assert "K2-18b" in keywords
    assert "3I/ATLAS" in keywords
    assert all("flat earth" not in k.lower() for k in keywords)
    assert all("astrology" not in k.lower() for k in keywords)
    assert "JWST" not in keywords


def test_extract_max_keywords_limit_and_empty_input():
    items = [
        SignalItem(
            source="nasa",
            title="JWST sees K2-18b while TOI-700 d and Europa Clipper watch",
        )
    ]
    assert len(extract_signal_keywords(items, max_keywords=2)) == 2
    assert extract_signal_keywords([], max_keywords=20) == []
    assert extract_signal_keywords(items, max_keywords=0) == []


# --------------------------------------------------------------------------- #
# broader curiosity/science feeds and concept extraction tests
# --------------------------------------------------------------------------- #


def test_default_feeds_include_curiosity_sources():
    assert DEFAULT_FEEDS["quanta"] == "https://www.quantamagazine.org/feed/"
    assert DEFAULT_FEEDS["physorg"] == "https://phys.org/rss-feed/space-news/"
    assert "reddit.com/r/askscience" in DEFAULT_FEEDS["askscience"]
    for existing in ("nasa", "esa", "arxiv", "reddit"):
        assert existing in DEFAULT_FEEDS


def test_parse_quanta_physorg_and_askscience_feeds():
    quanta_items = parse_feed(QUANTA_RSS, source="quanta")
    assert len(quanta_items) == 2
    assert quanta_items[0].source == "quanta"
    assert quanta_items[0].title == "How Time Crystals Challenge the Laws of Thermodynamics"
    assert quanta_items[0].url == "https://www.quantamagazine.org/time-crystals-20261226/"
    assert quanta_items[1].summary is None

    physorg_items = parse_feed(PHYSORG_RSS, source="physorg")
    assert len(physorg_items) == 1
    assert physorg_items[0].source == "physorg"
    assert physorg_items[0].url == "https://phys.org/news/2026-12-origin-water-earth.html"
    assert physorg_items[0].published_at == _dt.datetime(
        2026, 12, 26, 10, 0, tzinfo=_dt.timezone.utc
    )

    ask_rss_items = parse_feed(ASKSCIENCE_RSS, source="askscience")
    assert len(ask_rss_items) == 1
    assert ask_rss_items[0].source == "askscience"
    assert ask_rss_items[0].title == "Why does the Fermi paradox remain unsolved?"
    assert ask_rss_items[0].summary == "Curious about the physics of quantum entanglement too."

    ask_json_items = parse_feed(
        json.dumps(ASKSCIENCE_JSON).encode(),
        source="askscience",
        content_type="application/json",
    )
    assert len(ask_json_items) == 1
    assert ask_json_items[0].title == "What is the Mpemba effect?"
    assert ask_json_items[0].url == "https://www.reddit.com/r/askscience/comments/ask456/mpemba/"


def test_fetcher_fetches_all_default_feeds_with_partial_failure_isolation():
    transport = _transport(
        {
            DEFAULT_FEEDS["nasa"]: (503, b"unavailable", "text/plain"),
            DEFAULT_FEEDS["esa"]: ESA_ATOM,
            DEFAULT_FEEDS["arxiv"]: ARXIV_RSS,
            DEFAULT_FEEDS["reddit"]: REDDIT_RSS,
            DEFAULT_FEEDS["quanta"]: QUANTA_RSS,
            DEFAULT_FEEDS["physorg"]: httpx.ReadTimeout("timeout"),
            DEFAULT_FEEDS["askscience"]: ASKSCIENCE_RSS,
        }
    )
    fetcher = OutsideSignalFetcher(transport=transport)
    items = fetcher.fetch_all()

    sources = {item.source for item in items}
    assert sources == {"esa", "arxiv", "reddit", "quanta", "askscience"}
    assert set(fetcher.last_errors) == {"nasa", "physorg"}
    assert "503" in fetcher.last_errors["nasa"]
    assert "timeout" in fetcher.last_errors["physorg"]


def test_extract_curiosity_concept_phrases_and_respects_blocklist():
    items = [
        SignalItem(
            source="quanta",
            title="The 3-body problem and time crystals",
            summary="New clues on dark energy and the origin of water on Earth.",
        ),
        SignalItem(
            source="askscience",
            title="Why does the Fermi paradox matter?",
            summary="What about the Mpemba effect and the physics of quantum entanglement?",
        ),
        SignalItem(
            source="reddit",
            title="Mystery of flat earth and the astrology paradox",
            summary="Origin of the universe remains captivating.",
        ),
    ]
    keywords = extract_signal_keywords(
        items,
        blocklist_terms=["flat earth", "astrology"],
        max_keywords=20,
    )
    lowered = {k.casefold() for k in keywords}
    for expected in (
        "3-body problem",
        "time crystals",
        "dark energy",
        "origin of water",
        "fermi paradox",
        "mpemba effect",
        "physics of quantum entanglement",
        "origin of the universe",
    ):
        assert expected in lowered, f"missing {expected!r} in {keywords!r}"
    assert all("flat earth" not in k for k in lowered)
    assert all("astrology" not in k for k in lowered)


def test_extract_curiosity_filters_generic_meta_phrases():
    items = [
        SignalItem(
            source="physorg",
            title="The problem of science and the mystery of the new study",
            summary="A big problem for the research team, causing a weird effect.",
        )
    ]
    assert extract_signal_keywords(items) == []
