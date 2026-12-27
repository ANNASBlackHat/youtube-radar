"""Phase 4 optional AI layer (Gemini) with strict validation and fallbacks.

Gemini is optional: every task returns a deterministic non-AI result when
the AI is disabled, no API key is configured, or any request/JSON/schema
failure occurs.  The AI only proposes; :class:`AIProposalValidator` applies.
"""

from youtube_radar.ai.client import (
    AINotConfiguredError,
    AIResponseError,
    AIConfig,
    DEFAULT_BATCH_SIZE,
    DEFAULT_GEMINI_BASE_URL,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_TIMEOUT_SECONDS,
    GeminiClient,
    GeminiError,
    parse_json_text,
)
from youtube_radar.ai.tasks import (
    IdeaCard,
    RelevanceResult,
    TopicGroup,
    check_relevance,
    generate_idea_card,
    group_topics,
    propose_and_register_explore_keywords,
    propose_keywords,
)
from youtube_radar.ai.validator import (
    AIProposalValidator,
    DEFAULT_MAX_HOPS,
    DEFAULT_MAX_WEEKLY_THRESHOLD_CHANGE_FRACTION,
    DEFAULT_MIN_RATINGS_FOR_AUTO_APPLY,
    KeywordProposal,
    KeywordValidationResult,
    PROTECTED_FIELDS,
    RejectedProposal,
    ThresholdDecision,
    ThresholdProposal,
    ThresholdRollback,
    contains_blocked_term,
    is_protected_field,
    normalise_text,
)

__all__ = [
    "AINotConfiguredError",
    "AIProposalValidator",
    "AIResponseError",
    "AIConfig",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_GEMINI_BASE_URL",
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_MAX_HOPS",
    "DEFAULT_MAX_OUTPUT_TOKENS",
    "DEFAULT_MAX_WEEKLY_THRESHOLD_CHANGE_FRACTION",
    "DEFAULT_MIN_RATINGS_FOR_AUTO_APPLY",
    "DEFAULT_TIMEOUT_SECONDS",
    "GeminiClient",
    "GeminiError",
    "IdeaCard",
    "KeywordProposal",
    "KeywordValidationResult",
    "PROTECTED_FIELDS",
    "RejectedProposal",
    "RelevanceResult",
    "ThresholdDecision",
    "ThresholdProposal",
    "ThresholdRollback",
    "TopicGroup",
    "check_relevance",
    "contains_blocked_term",
    "generate_idea_card",
    "group_topics",
    "is_protected_field",
    "normalise_text",
    "parse_json_text",
    "propose_and_register_explore_keywords",
    "propose_keywords",
]
