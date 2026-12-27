"""Extract specific names and curiosity concepts from outside signals.

Turns :class:`SignalItem` records (from NASA, ESA, arXiv astro-ph, r/space,
Quanta Magazine, Phys.org, r/askscience) into a small list of searchable
names such as ``K2-18b``, ``3I/ATLAS``, ``C/2025 A1``, ``Europa Clipper``,
``TOI-700 d``, ``JWST`` or ``TRAPPIST-1e`` alongside compelling curiosity and
concept phrases such as ``3-body problem``, ``origin of water``,
``time crystals`` or ``dark energy``, while discarding filler words and
blocklisted terms.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from youtube_radar.signals.feeds import SignalItem

# --------------------------------------------------------------------------- #
# generic-noise vocabulary
# --------------------------------------------------------------------------- #

#: Single words that are never specific names worth searching on YouTube.
_NOISE_WORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "also", "an",
        "and", "any", "are", "around", "as", "at", "back", "be", "because",
        "been", "before", "being", "below", "between", "big", "biggest", "black",
        "blackhole", "but", "by", "can", "could", "data", "day", "days", "deep",
        "did", "discover", "discovered", "discoveries", "discovering",
        "discovers", "discovery", "distant", "do", "does", "down", "during",
        "each", "early", "earth", "earth's", "eclipse", "energy", "even",
        "ever", "every", "exoplanet", "exoplanets", "far", "farthest",
        "feature", "few", "find", "finds", "first", "for", "found", "from",
        "full", "galaxies", "galaxy", "get", "giant", "global", "go", "good",
        "gravity", "great", "had", "has", "have", "he", "her", "here", "high",
        "his", "hole", "holes", "how", "however", "huge", "ice", "if", "image",
        "images", "in", "including", "inside", "international", "into", "is",
        "it", "its", "jupiter", "just", "known", "large", "largest", "last",
        "late", "latest", "launch", "launched", "launches", "life", "light",
        "like", "liquid", "little", "live", "long", "look", "made", "make",
        "many", "mars", "may", "may", "mercury", "might", "milky", "mission",
        "missions", "month", "moon", "moons", "more", "most", "much", "near",
        "nearby", "neptune", "new", "news", "next", "no", "not", "now", "of",
        "off", "old", "on", "one", "only", "or", "other", "our", "out", "over",
        "own", "paper", "papers", "part", "photo", "photos", "planet",
        "planetary", "planets", "pluto", "probe", "probes", "quantum", "radar",
        "reddit", "report", "reports", "research", "researchers", "reveal",
        "revealed", "reveals", "rock", "rocks", "rocky", "rover", "rovers",
        "r/space", "sample", "samples", "satellite", "satellites", "saturn",
        "scan", "science", "scientific", "scientist", "scientists", "search",
        "see", "several", "she", "show", "shows", "showed", "since", "small",
        "smallest", "so", "solar", "some", "space", "spacecraft", "star",
        "stars", "stellar", "still", "study", "sun", "sun's", "system",
        "systems", "team", "teams", "telescope", "telescopes", "than", "that",
        "the", "their", "them", "then", "there", "these", "they", "this",
        "those", "through", "time", "to", "today", "two", "under", "universe",
        "university", "up", "update", "updates", "uranus", "us", "use", "used",
        "using", "venus", "very", "via", "video", "videos", "was", "water", "we",
        "week", "well", "were", "what", "when", "where", "which", "while",
        "who", "why", "will", "with", "world", "worlds", "would", "year",
        "years", "you", "young", "your", "nasa", "esa", "jaxa", "isro", "cnsa",
        "spacex", "arxiv", "astrophysics", "astronomy", "astronomers",
        "astronomer", "physics", "chemistry", "biology", "climate", "weather",
        "asteroid", "asteroids", "comet", "comets", "meteor", "meteors",
        "supernova", "supernovae", "nebula", "nebulae", "aurora", "habitable",
        "alien", "aliens", "matter", "dark", "bang", "rogue", "webb", "hubble",
        "section", "phase", "figure", "table", "chapter", "step", "version",
    }
)

#: Multi-word phrases that are generic topics, not specific names.
_NOISE_PHRASES: frozenset[str] = frozenset(
    {
        "brown dwarf", "event horizon",
        "event horizon telescope", "big bang", "black hole", "black holes",
        "solar system", "milky way", "milky way galaxy", "north star",
        "red dwarf", "rogue planet", "rogue planets", "space telescope",
        "space station", "solar wind", "cosmic rays", "gamma ray",
        "gamma ray burst", "gravitational waves", "habitable zone",
        "artificial intelligence", "machine learning", "climate change",
        "new research", "new study", "breaking news", "press release",
        "united states", "european space agency", "national aeronautics",
        "university researchers", "international team", "research team",
        "webb telescope", "hubble telescope", "james webb",
    }
)

#: All-caps tokens that are generic organisations/labels rather than names.
_NOISE_ACRONYMS: frozenset[str] = frozenset(
    {
        "NASA", "ESA", "JAXA", "ISRO", "CNSA", "CSA", "UKSA", "DLR", "CNES",
        "RSS", "XML", "JSON", "URL", "URI", "HTML", "HTTP", "HTTPS", "PDF",
        "USA", "US", "UK", "EU", "UN", "AI", "ML", "TV", "API", "FAQ",
        "CEO", "CFO", "CTO", "UFO", "UAP", "PHOTO", "VIDEO", "NEWS", "LIVE",
        "THE", "AND", "FOR", "WITH", "FROM", "THIS", "THAT", "NEW", "SPACE",
        "STUDY", "UPDATE", "IMAGE", "IMAGES", "WATCH", "READ", "MORE",
        "MISSION", "EARTH", "MARS", "MOON", "SUN", "COMET", "PLANET",
        "EXOPLANET", "TELESCOPE", "SCIENCE", "ASTRONOMY", "UNIVERSE",
        "SPACEX", "ARXIV", "REDDIT", "AMS", "UTC", "GMT", "AM", "PM",
    }
)

_MONTH_WORDS = frozenset(
    {
        "january", "february", "march", "april", "may", "june", "july",
        "august", "september", "october", "november", "december",
        "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept",
        "oct", "nov", "dec", "monday", "tuesday", "wednesday", "thursday",
        "friday", "saturday", "sunday",
    }
)

#: Curated mission / telescope / spacecraft / observatory names.
_KNOWN_NAMES: tuple[str, ...] = (
    # Flagships and telescopes
    "James Webb Space Telescope",
    "James Webb",
    "Hubble Space Telescope",
    "Nancy Grace Roman Space Telescope",
    "Roman Space Telescope",
    "Parker Solar Probe",
    "Solar Orbiter",
    "Extremely Large Telescope",
    "Very Large Telescope",
    "Event Horizon Telescope",
    "Thirty Meter Telescope",
    "Giant Magellan Telescope",
    "Vera C. Rubin Observatory",
    "Vera Rubin Observatory",
    "Rubin Observatory",
    "Habitable Worlds Observatory",
    "Square Kilometre Array",
    "Dark Energy Survey",
    "Large Hadron Collider",
    # Missions and probes
    "Europa Clipper",
    "Europa Lander",
    "New Horizons",
    "BepiColombo",
    "OSIRIS-REx",
    "OSIRIS-APEX",
    "Mars Sample Return",
    "Mars Reconnaissance Orbiter",
    "Mars Express",
    "Mars Odyssey",
    "Mars 2020",
    "Trace Gas Orbiter",
    "International Space Station",
    "Space Launch System",
    "Deep Space Network",
    "Blue Ghost",
    "Blue Ghost Mission 1",
    "Polaris Dawn",
    "Axiom Mission",
    "Artemis I",
    "Artemis II",
    "Artemis III",
    "Artemis IV",
    "Artemis V",
    "Apollo 11",
    "Apollo 12",
    "Apollo 13",
    "Apollo 14",
    "Apollo 15",
    "Apollo 16",
    "Apollo 17",
    "Voyager 1",
    "Voyager 2",
    "Chang'e 4",
    "Chang'e 5",
    "Chang'e 6",
    "Tianwen-1",
    "Chandrayaan-2",
    "Chandrayaan-3",
    "Aditya-L1",
    "Hayabusa2",
    "XMM-Newton",
    "LISA Pathfinder",
    "Falcon Heavy",
    "Falcon 9",
    "Ariane 6",
    "Ariane 5",
    "New Glenn",
    "Vulcan Centaur",
    "Crew Dragon",
    "Crew-9",
    "Crew-10",
    "Crew-11",
    # Single-word missions / telescopes (matched case-insensitively but with
    # word boundaries, so they do not fire inside ordinary words).
    "Perseverance",
    "Curiosity",
    "Ingenuity",
    "Dragonfly",
    "BepiColombo",
    "Cassini",
    "Huygens",
    "Galileo",
    "Juno",
    "Rosetta",
    "Philae",
    "MESSENGER",
    "MAVEN",
    "InSight",
    "Zhurong",
    "Mangalyaan",
    "Akatsuki",
    "Kaguya",
    "SLIM",
    "Lucy",
    "Psyche",
    "DART",
    "Hera",
    "Euclid",
    "Gaia",
    "Planck",
    "Herschel",
    "Spitzer",
    "Chandra",
    "Fermi",
    "Swift",
    "NuSTAR",
    "NICER",
    "INTEGRAL",
    "SOHO",
    "STEREO",
    "WISE",
    "NEOWISE",
    "TESS",
    "Kepler",
    "CHEOPS",
    "ARIEL",
    "PLATO",
    "DESI",
    "LIGO",
    "Virgo",
    "KAGRA",
    "IceCube",
    "Starship",
    "Starliner",
    "Tiangong",
    "JWST",
    "HST",
    "JUICE",
    "ALMA",
    "VLT",
    "ELT",
    "SKA",
    "EHT",
    "SLS",
    "LISA",
    "ISS",
    "Dragon",
    "Hubble",
    "Webb",
)

# --------------------------------------------------------------------------- #
# regexes
# --------------------------------------------------------------------------- #

# Catalog identifiers: K2-18b, TOI-700 d, TRAPPIST-1e, HD 209458 b,
# Kepler-186f, WASP-12b, GJ 1214 b, M87*, NGC 1300, GW230529, ...
_CATALOG_RE = re.compile(
    r"""(?<![A-Za-z0-9])
    (?:
        (?:K2|TOI|TIC|KOI|TRAPPIST|Kepler|HD|HIP|GJ|Gliese|WASP|HAT-P|HATS|XO|
           CoRoT|OGLE|MOA|KELT|LHS|LP|Ross|Wolf|Barnard|Teegarden|Proxima|
           Luyten|YZ|SPECULOOS|2MASS|SDSS|PSR|Sgr|NGC|IC|Messier|Abell|
           Caldwell|GW|GRB|FRB|SN|AT|ASASSN|ZTF|M)
        [\s\-]?\d[\w.\-+*]*
        (?:\s+[b-h])?
    )
    (?![A-Za-z0-9])
    """,
    re.VERBOSE,
)

# Named star + lowercase planet letter: Proxima Centauri b, Tau Ceti e, ...
_NAMED_PLANET_RE = re.compile(
    r"""\b(?:
        Proxima\s+Centauri|
        Barnard(?:'s|’s)?\s+Star|
        Tau\s+Ceti|
        Epsilon\s+Eridani|
        Alpha\s+Centauri|
        Fomalhaut|
        Beta\s+Pictoris|
        51\s+Pegasi|
        55\s+Cancri|
        Upsilon\s+Andromedae|
        Luyten(?:'s|’s)?\s+Star|
        Teegarden(?:'s|’s)?\s+Star|
        Gliese\s+\d+
    )\s+[b-h](?![A-Za-z0-9])""",
    re.VERBOSE,
)

# Sgr A* / Sagittarius A* / M87*
_BLACK_HOLE_RE = re.compile(
    r"""\b(?:
        Sgr\s+A\*? |
        Sagittarius\s+A\*? |
        M\s*\d+\* |
        PSR\s+[BJ]\d{4}(?:[+\-]\d{2,4})?
    )(?![A-Za-z0-9])""",
    re.VERBOSE,
)

# Comets and interstellar objects: 3I/ATLAS, 1I/'Oumuamua, C/2025 A1,
# 12P/Pons-Brooks, ...
_COMET_RE = re.compile(
    r"""(?<![A-Za-z0-9])(?:
        [1-9]\d?I\s*/\s*['’]?[A-Za-z][A-Za-z0-9'’\-]* |
        (?:C|P|D)\s*/\s*\d{4}\s+[A-Z]{1,2}\d+(?:-[A-Za-z0-9]+)?
            (?:\s*\([^)]*\))? |
        \d+P\s*/\s*[A-Za-z][A-Za-z0-9'’\-]*
    )(?![A-Za-z0-9])""",
    re.VERBOSE,
)

# Generic Xxx Yyy where the trailing word marks a mission-like object:
# "Europa Clipper", "Lunar Trailblazer", "Some Orbiter", ...
_MISSION_PHRASE_RE = re.compile(
    r"""\b(
        [A-Z][A-Za-z'’\-]+
        (?:\s+[A-Z][A-Za-z'’\-]+){0,2}
    )\s+
    (Clipper|Orbiter|Lander|Rover|Probe|Telescope|Observatory|Spacecraft|
     Satellite|Explorer|Surveyor|Ranger|Cruiser|Flyby|Mission|Trailblazer)
    \b""",
    re.VERBOSE,
)

# Mission + roman numeral or short number: Artemis II, Apollo 11, Chang'e 6.
_MISSION_NUMBER_RE = re.compile(
    r"""\b([A-Z][A-Za-z'’]+)\s+(I{1,3}|IV|V|VI{0,3}|IX|X|\d{1,2})
        (?![A-Za-z0-9])""",
    re.VERBOSE,
)

# Acronyms like JWST, TESS, ALMA, LIGO, DART (mixed-case ones are curated).
_ACRONYM_RE = re.compile(
    r"(?<![\w\-])[A-Z][A-Z0-9]{1,7}(?:-[A-Z0-9]{1,8})*(?![\w\-])"
)

#: Curated curiosity/concept phrases that drive serendipitous discovery.
_KNOWN_CONCEPTS: tuple[str, ...] = (
    "black hole information paradox",
    "bose-einstein condensate",
    "room-temperature superconductor",
    "pair-instability supernova",
    "fine-structure constant",
    "double-slit experiment",
    "simulation hypothesis",
    "holographic principle",
    "gravitational lensing",
    "antimatter asymmetry",
    "quantum entanglement",
    "wave-particle duality",
    "rare earth hypothesis",
    "cosmological constant",
    "false vacuum decay",
    "three-body problem",
    "quark-gluon plasma",
    "grandfather paradox",
    "banach-tarski paradox",
    "quantum tunneling",
    "hawking radiation",
    "bootstrap paradox",
    "kardashev scale",
    "baryon asymmetry",
    "schrödinger's cat",
    "schrodinger's cat",
    "zero-point energy",
    "supermassive black hole",
    "primordial black hole",
    "rogue black hole",
    "cosmic inflation",
    "information paradox",
    "quantum gravity",
    "quantum computer",
    "quantum computers",
    "quantum mechanics",
    "boltzmann brains",
    "alcubierre drive",
    "maxwell's demon",
    "laplace's demon",
    "olbers' paradox",
    "olbers paradox",
    "boltzmann brain",
    "frame dragging",
    "hubble tension",
    "3-body problem",
    "n-body problem",
    "drake equation",
    "great attractor",
    "string theory",
    "arrow of time",
    "tidal locking",
    "quantum eraser",
    "casimir effect",
    "fermi paradox",
    "time crystals",
    "time dilation",
    "cmb cold spot",
    "strange matter",
    "vacuum decay",
    "false vacuum",
    "dyson sphere",
    "great filter",
    "twin paradox",
    "neutron star",
    "quantum foam",
    "time crystal",
    "time travel",
    "dark energy",
    "dark matter",
    "higgs boson",
    "boötes void",
    "bootes void",
    "dark forest",
    "unruh effect",
    "big crunch",
    "big bounce",
    "white hole",
    "cosmic web",
    "heat death",
    "zeno effect",
    "big rip",
    "magnetar",
    "kugelblitz",
    "panspermia",
    "abiogenesis",
)

#: Stop words that terminate a ``<trigger> of <object>`` curiosity phrase.
_PHRASE_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a", "an", "about", "according", "actually", "affects", "after", "all",
        "allows", "also", "and", "any", "appear", "appears", "are", "around",
        "as", "at", "be", "because", "become", "becomes", "been", "before",
        "begins", "being", "between", "breaks", "but", "by", "can", "causes",
        "challenge", "challenges", "changes", "comes", "confuses", "contains",
        "continue", "continues", "could", "creates", "defies", "defy",
        "depends", "did", "differs", "do", "does", "drives", "during", "ends",
        "even", "ever", "every", "exist", "exists", "explain", "explained",
        "explains", "fascinates", "follows", "for", "forms", "found", "from",
        "gets", "goes", "grows", "had", "happen", "happens", "has", "have",
        "helps", "hides", "holds", "how", "if", "impacts", "in", "includes",
        "influences", "inside", "into", "involves", "is", "it", "its", "just",
        "keeps", "leads", "lies", "like", "looks", "makes", "matter",
        "matters", "may", "means", "might", "more", "most", "moves", "near",
        "needs", "new", "not", "now", "occur", "occurs", "of", "on", "only",
        "or", "other", "our", "out", "over", "prove", "proves", "puzzles",
        "really", "remain", "remains", "requires", "revealed", "reveals",
        "says", "seem", "seems", "shapes", "show", "showed", "shows", "since",
        "sits", "so", "solved", "some", "stands", "starts", "stays", "still",
        "suggest", "suggests", "than", "that", "the", "their", "them", "then",
        "there", "these", "they", "this", "those", "through", "to", "today",
        "turns", "under", "unsolved", "up", "via", "violate", "violates",
        "was", "were", "what", "when", "where", "which", "while", "who", "why",
        "will", "with", "without", "work", "works", "would", "yet",
    }
)

#: Generic meta words that are not interesting objects of ``<trigger> of ...``.
_META_NOISE_WORDS: frozenset[str] = frozenset(
    {
        "study", "studies", "paper", "papers", "team", "teams", "news",
        "research", "researchers", "scientist", "scientists", "report",
        "reports", "data", "video", "videos", "image", "images", "photo",
        "photos", "mission", "missions", "update", "updates", "week", "month",
        "year", "years", "day", "days", "thing", "things", "way", "ways",
        "science", "everything", "nothing", "something", "anything", "it",
        "us", "you", "me",
    }
)

#: Leading modifier words rejected in generic ``<modifier> <trigger>`` phrases.
_MODIFIER_STOP_WORDS: frozenset[str] = _PHRASE_STOP_WORDS | _META_NOISE_WORDS | frozenset(
    {
        "actual", "adverse", "almost", "already", "amazing", "ancient",
        "another", "artificial", "bad", "basic", "best", "better", "big",
        "biggest", "biological", "both", "bright", "broad", "chemical",
        "classic", "clear", "clinical", "cold", "common", "complex", "cool",
        "crazy", "current", "deep", "different", "direct", "double", "early",
        "easy", "economic", "either", "emerging", "entire", "exact",
        "existing", "famous", "fast", "few", "first", "full", "fundamental",
        "future", "general", "giant", "global", "good", "great", "growing",
        "hard", "health", "high", "hot", "huge", "human", "incredible",
        "indirect", "interesting", "key", "known", "large", "largest", "last",
        "late", "latest", "least", "less", "likely", "little", "local", "long",
        "low", "main", "major", "many", "massive", "mild", "minor", "modern",
        "much", "mysterious", "narrow", "natural", "nearly", "negative",
        "neither", "net", "newest", "next", "no", "none", "normal", "old",
        "oldest", "ongoing", "open", "own", "past", "persistent", "physical",
        "political", "positive", "possible", "potential", "practical",
        "previous", "primary", "quite", "rather", "real", "recent",
        "remaining", "remarkable", "right", "same", "secondary", "serious",
        "several", "severe", "short", "side", "similar", "simple", "single",
        "slow", "small", "smallest", "social", "solving", "special",
        "specific", "strange", "strong", "such", "surprising", "technical",
        "tiny", "total", "true", "false", "typical", "underlying",
        "unexpected", "unknown", "usual", "very", "visual", "weak", "weird",
        "whole", "wide", "worse", "worst", "wrong", "young",
    }
)

_KNOWN_CONCEPT_RE = re.compile(
    r"(?<!\w)(?:"
    + "|".join(re.escape(name) for name in sorted(_KNOWN_CONCEPTS, key=len, reverse=True))
    + r")(?!\w)",
    re.IGNORECASE,
)

# Curiosity phrases such as "origin of water", "mystery of dark energy",
# "physics of black holes", "fate of the universe".
_CURIOSITY_OF_RE = re.compile(
    r"""(?<![A-Za-z0-9])
    (?:origin|origins|mystery|mysteries|paradox|nature|fate|birth|death|
       physics|problem|secret|secrets|puzzle|enigma|science)
    \s+of\s+
    (?:the\s+)?
    [A-Za-z0-9][A-Za-z0-9'’\-]*(?:\s+[A-Za-z0-9][A-Za-z0-9'’\-]*){0,3}
    (?![A-Za-z0-9])""",
    re.VERBOSE | re.IGNORECASE,
)

# Named concept suffixes such as "3-body problem", "Fermi paradox",
# "Mpemba effect", "Riemann hypothesis", "Hubble tension".
_CONCEPT_SUFFIX_RE = re.compile(
    r"""(?<![A-Za-z0-9\-])
    (?:[A-Za-z0-9][A-Za-z0-9'’\-]*\s+){1,2}
    (?:paradox|problem|hypothesis|conjecture|theorem|anomaly|
       effect|principle|duality|equation|syndrome|tension|catastrophe)
    (?![A-Za-z0-9])""",
    re.VERBOSE | re.IGNORECASE,
)

_WORD_SPAN_RE = re.compile(r"\S+")


def _trim_curiosity_of_match(match: re.Match[str]) -> tuple[int, int, str] | None:
    """Trim trailing stop words from a ``<trigger> of <object>`` match."""
    raw = match.group(0)
    spans = [(m.start(), m.end(), m.group(0)) for m in _WORD_SPAN_RE.finditer(raw)]
    if len(spans) < 3:
        return None
    # spans[0] is the trigger, spans[1] is "of".
    idx = 2
    if idx < len(spans) and _bare_token(spans[idx][2]) == "the":
        idx += 1
    content_start = idx
    content_end = content_start
    while content_end < len(spans):
        tok = _bare_token(spans[content_end][2])
        if tok in _PHRASE_STOP_WORDS:
            break
        content_end += 1
    content_tokens = [_bare_token(w) for _, _, w in spans[content_start:content_end]]
    if not content_tokens:
        return None
    if all(tok in _META_NOISE_WORDS or tok in _NOISE_WORDS and tok in _META_NOISE_WORDS for tok in content_tokens):
        return None
    if len(content_tokens) == 1 and content_tokens[0] in _META_NOISE_WORDS:
        return None
    end_rel = spans[content_end - 1][1]
    start_abs = match.start() + spans[0][0]
    end_abs = match.start() + end_rel
    return start_abs, end_abs, raw[spans[0][0]:end_rel]


def _trim_concept_suffix_match(match: re.Match[str]) -> tuple[int, int, str] | None:
    """Trim leading stop/noise modifiers from a ``<modifier> <trigger>`` match."""
    raw = match.group(0)
    spans = [(m.start(), m.end(), m.group(0)) for m in _WORD_SPAN_RE.finditer(raw)]
    if len(spans) < 2:
        return None
    # Last span is the trigger word (paradox, problem, effect, ...).
    keep_start = len(spans) - 1
    while keep_start > 0:
        tok_raw = spans[keep_start - 1][2]
        tok = _bare_token(tok_raw)
        has_special = any(ch.isdigit() or ch == "-" for ch in tok_raw)
        if not has_special and (tok in _MODIFIER_STOP_WORDS or tok in _MONTH_WORDS):
            break
        keep_start -= 1
    if keep_start >= len(spans) - 1:
        return None
    # Reject if the outermost modifier word itself is generic noise.
    first_raw = spans[keep_start][2]
    first_tok = _bare_token(first_raw)
    if not any(ch.isdigit() or ch == "-" for ch in first_raw):
        if first_tok in _NOISE_WORDS or first_tok in _MONTH_WORDS:
            return None
    start_rel = spans[keep_start][0]
    end_rel = spans[-1][1]
    start_abs = match.start() + start_rel
    end_abs = match.start() + end_rel
    return start_abs, end_abs, raw[start_rel:end_rel]


_KNOWN_NAME_RE = re.compile(
    r"(?<!\w)(?:"
    + "|".join(re.escape(name) for name in sorted(_KNOWN_NAMES, key=len, reverse=True))
    + r")(?!\w)",
    re.IGNORECASE,
)


# --------------------------------------------------------------------------- #
# filtering helpers
# --------------------------------------------------------------------------- #


def _normalize_term(term: str) -> str:
    return " ".join(str(term).split()).strip().lower()


def _compile_blocklist(blocklist_terms: Sequence[str] | Iterable[str] | None) -> list[re.Pattern[str]]:
    patterns: list[re.Pattern[str]] = []
    if not blocklist_terms:
        return patterns
    for raw in blocklist_terms:
        term = _normalize_term(raw)
        if not term:
            continue
        patterns.append(
            re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)
        )
    return patterns


def _is_blocked(candidate: str, blocklist: Sequence[re.Pattern[str]]) -> bool:
    return any(p.search(candidate) for p in blocklist)


def _bare_token(word: str) -> str:
    """Lowercase a word and drop a trailing possessive ('s / ’s)."""
    cleaned = word.lower().strip()
    for suffix in ("'s", "’s"):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)]
    return cleaned


def _is_noise(candidate: str) -> bool:
    cleaned = _normalize_term(candidate)
    if not cleaned:
        return True
    if cleaned in _NOISE_PHRASES:
        return True
    words = cleaned.split()
    if all(_bare_token(w) in _NOISE_WORDS for w in words):
        return True
    if len(words) == 1:
        word = _bare_token(words[0])
        if word in _NOISE_WORDS:
            return True
        if word in _MONTH_WORDS:
            return True
    return False


def _item_text(item: Any) -> str:
    if isinstance(item, Mapping):
        title = item.get("title") or ""
        summary = item.get("summary") or ""
    else:
        title = getattr(item, "title", None) or ""
        summary = getattr(item, "summary", None) or ""
    return f"{title} {summary}".strip()


def _collect_matches(text: str) -> list[tuple[int, int, str, int]]:
    """Return ``(start, end, candidate, priority)`` spans found in ``text``."""
    matches: list[tuple[int, int, str, int]] = []

    # priority 0 = most specific/curated, 1 = regex patterns
    for m in _KNOWN_NAME_RE.finditer(text):
        matches.append((m.start(), m.end(), m.group(0), 0))
    for regex in (_NAMED_PLANET_RE, _COMET_RE, _BLACK_HOLE_RE, _CATALOG_RE):
        for m in regex.finditer(text):
            matches.append((m.start(), m.end(), m.group(0), 1))
    for m in _MISSION_PHRASE_RE.finditer(text):
        phrase = m.group(0)
        matches.append((m.start(), m.end(), phrase, 2))
    for m in _MISSION_NUMBER_RE.finditer(text):
        first = m.group(1)
        if _bare_token(first) in _NOISE_WORDS or first.lower() in _MONTH_WORDS:
            continue
        matches.append((m.start(), m.end(), m.group(0), 2))
    for m in _ACRONYM_RE.finditer(text):
        token = m.group(0)
        matches.append((m.start(), m.end(), token, 3))
    for m in _KNOWN_CONCEPT_RE.finditer(text):
        matches.append((m.start(), m.end(), m.group(0), 4))
    for m in _CURIOSITY_OF_RE.finditer(text):
        trimmed = _trim_curiosity_of_match(m)
        if trimmed is not None:
            s, e, phrase = trimmed
            matches.append((s, e, phrase, 5))
    for m in _CONCEPT_SUFFIX_RE.finditer(text):
        trimmed = _trim_concept_suffix_match(m)
        if trimmed is not None:
            s, e, phrase = trimmed
            matches.append((s, e, phrase, 5))
    return matches


def _accept_candidate(candidate: str, priority: int) -> bool:
    cleaned = " ".join(candidate.split()).strip()
    if not cleaned:
        return False
    if priority in (4, 5):
        return _normalize_term(cleaned) not in _NOISE_PHRASES
    if _is_noise(cleaned):
        return False
    if priority == 2 and " " in cleaned:
        # Generic mission phrase: reject if the leading name is noise or if
        # every non-suffix word is noise (e.g. "Solar Orbiter" is curated).
        words = cleaned.split()
        suffix = words[-1].lower()
        core = words[:-1]
        if not core:
            return False
        if _bare_token(core[0]) in _NOISE_WORDS or core[0].lower() in _MONTH_WORDS:
            return False
        if all(_bare_token(w) in _NOISE_WORDS for w in core):
            return False
        if _normalize_term(cleaned) in _NOISE_PHRASES:
            return False
        del suffix
    if priority == 3:
        token = cleaned
        upper = token.upper()
        if upper in _NOISE_ACRONYMS:
            return False
        letters = sum(1 for ch in token if ch.isalpha())
        if letters < 2:
            return False
        # Roman numerals alone are noise.
        if re.fullmatch(r"[IVXLCDM]+", upper) and len(upper) <= 4:
            return False
        if re.fullmatch(r"[A-Z]\d+", upper):
            return False
    return True


def extract_signal_keywords(
    items: Iterable[Any],
    *,
    blocklist_terms: Sequence[str] | Iterable[str] | None = None,
    max_keywords: int | None = 20,
) -> list[str]:
    """Extract specific names and curiosity concepts from outside signals.

    Parameters
    ----------
    items:
        :class:`SignalItem` instances (or mappings with ``title``/``summary``).
    blocklist_terms:
        Terms to suppress (case-insensitive word/phrase match), e.g.
        ``["flat earth", "astrology"]``.
    max_keywords:
        Maximum number of keywords returned (``None`` for unlimited).

    Returns
    -------
    list[str]
        Deduplicated specific names (planets, comets, missions, catalogs) and
        compelling curiosity/concept phrases (e.g. ``"3-body problem"``,
        ``"origin of water"``, ``"time crystals"``, ``"dark energy"``) in
        first-seen order.  Generic noise such as ``"space"``, ``"NASA"``,
        ``"new planet"`` or ``"study"`` is dropped, as are blocklisted terms.
    """
    blocklist = _compile_blocklist(blocklist_terms)
    results: list[str] = []
    seen: set[str] = set()
    limit = None if max_keywords is None else max(0, int(max_keywords))
    if limit == 0:
        return []

    for item in items or []:
        text = _item_text(item)
        if not text:
            continue
        matches = _collect_matches(text)
        # Resolve overlaps: earlier start first, then longer/more specific.
        matches.sort(key=lambda m: (m[0], -(m[1] - m[0]), m[3]))
        occupied: list[tuple[int, int]] = []
        for start, end, raw, priority in matches:
            if any(not (end <= s or start >= e) for s, e in occupied):
                continue
            candidate = " ".join(raw.split()).strip().strip(".,;:()[]")
            if not candidate or not _accept_candidate(candidate, priority):
                continue
            if _is_blocked(candidate, blocklist):
                occupied.append((start, end))
                continue
            occupied.append((start, end))
            key = candidate.casefold()
            if key in seen:
                continue
            seen.add(key)
            results.append(candidate)
            if limit is not None and len(results) >= limit:
                return results
    return results


__all__ = ["extract_signal_keywords"]
