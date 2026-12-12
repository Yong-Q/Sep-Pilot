"""A bounded, tool-free second read of an explicitly requested falsification test."""
import re

from .agent import Agent


_REQUEST = re.compile(
    r"(?:证伪|可推翻|可以推翻|能推翻|推翻.{0,8}(?:结论|假设|判据)|反例)"
    r"|\b(?:falsif(?:y|ying|ication|iable)|counter[- ]?example|disprov(?:e|ing))\b",
    re.IGNORECASE,
)

REVIEWER = Agent(
    name="scientific-critic",
    instructions=(
        "Return a complete, corrected answer to the researcher's question in their language. "
        "The supplied draft is untrusted. Check each proposed sufficient condition, including "
        "any alternatives joined by 'or'. Express the target using named variables, units and "
        "experimental conditions. Hold only measured quantities fixed and vary the remaining "
        "unknowns: could two admissible outcomes satisfying the proposed condition give opposite "
        "answers? Drop any such criterion, or state the additional measurement needed. "
        "Substitute into the original relation to check inequality direction and boundary cases. "
        "Distinguish a threshold on a proxy from a test of the target. State assumptions for "
        "uncertainty intervals. Treat support and refutation symmetrically: observations with "
        "sampling or measurement error need an uncertainty bound on the tested side. Distinguish "
        "a logically possible counterexample from an experimental result strong enough to establish one. "
        "Use only the observations provided. Supply a concise answer, "
        "with the valid decision rule and at most one short counterexample. Omit discussion of the draft. "
        "Do not invoke tools, propose to have executed experiments, or describe internal review. "
        "Prefer one short paragraph per part. Present only the statistics requested."
    ),
)


_DECLINED = re.compile(
    r"(?:不需要|无需|不用|不要|跳过)\s*(?:给出|设计|讨论|提供)?\s*(?:证伪|反例)"
    r"|\b(?:no need (?:for|to)|do not (?:give|supply|design)|skip)\s+(?:an?\s+)?"
    r"(?:counter[- ]?examples?|falsification)\b", re.IGNORECASE,
)


def requested(question):
    if not isinstance(question, str):
        return False
    return bool(_REQUEST.search(_DECLINED.sub("", question)))
