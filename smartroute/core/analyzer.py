"""Deterministic request analysis without a model call or external tokenizer."""

import math
import re
from typing import Literal

from smartroute.core.complexity import complexity_tier, score_complexity
from smartroute.core.schemas import ChatMessage, ComplexityConfig, RequestAnalysis

_TOKEN_PARTS = re.compile(r"\w+|[^\w\s]", re.UNICODE)
# Line-start patterns use [ \t]* rather than \s* so newline runs stay linear.
_CONTEXT_KEYWORD = re.compile(
    r"\b(?:following|article|document|text|code|passage|content|data|"
    r"transcript|context)\b",
    re.IGNORECASE,
)
_CODE = re.compile(
    r"```|^[ \t]*(?:def |class |import |from \S+ import |SELECT .+ FROM )"
    r"|\b\w+\([^()\n]*\)|^[ \t]*\w+[ \t]*=[ \t]*[^=\n]+",
    re.IGNORECASE | re.MULTILINE,
)
_CODING = re.compile(
    r"\b(?:code|coding|programming|function|algorithm|software|debug|refactor|"
    r"unit tests?|regex|regular expression|sql|python|javascript|typescript|"
    r"golang|bash|dockerfile|kubernetes|docker|react|compiler|deadlocks?|"
    r"mutex|race condition|data structure|queue|stack trace|linked list|"
    r"caching layer|rate limiter|microservices?|protocol)\b"
    # Case-sensitive: "rust on a car" and "java beans" are not code.
    r"|(?-i:\b(?:Rust|Java|Go (?:service|program|code|function)))\b|\bc\+\+",
    re.IGNORECASE,
)
_CODING_ACTION = re.compile(
    r"\b(?:debug|refactor|implement)\b"
    r"|\b(?:write|create|generate|build|fix|modify|test)\b[^.!?\n]{0,80}"
    r"\b(?:code|program|function|algorithm|script|software|tests?|"
    r"sql|python|javascript|typescript|golang|bash|dockerfile|regex)\b",
    re.IGNORECASE,
)
_MATH = re.compile(
    r"\b(?:math(?:ematics|ematical)?|calculate|compute|equation|theorem|"
    r"proof|prove|algebra|probability|integral|derivative|gradient|"
    r"matrix|polynomial|primes?|arithmetic mean|"
    r"(?:solve|system|value) (?:for|of) [a-z]\b)\b"
    r"|\d\s*[+*/^]\s*\d|\d\s+[−-]\s+\d|\b\d*[a-z] ?[+*/^−-] ?\d*[a-z]? ?=",
    re.IGNORECASE,
)
# A question about a quantity is a word problem only when the prompt has numbers.
_QUANTITY = re.compile(
    r"\b(?:how (?:many|much|long|far|fast)|what (?:is|are|was) "
    r"(?:the|its|their) (?:area|volume|average|mean|total|speed|"
    r"price|sale price|smallest|largest|ratio|probability))\b",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"\b\d+(?:\.\d+)?")
# Reasoning cues are graded by how many distinct cues a request contains.
_REASONING = re.compile(
    r"\b(?:reason(?:ing)?|why|how does|solve|calculate|compute|compare|"
    r"evaluate|analy[sz]e|pros and cons|recommend|"
    r"what follows|conclude|root cause|numerical stability|explain how)\b",
    re.IGNORECASE,
)
_DEEP_REASONING = re.compile(
    r"\b(?:multi[ -]?step|step[ -]by[ -]step|chain of reasoning|"
    r"multiple steps|derive|deduce|prove|proof|induction|theorem|axiom|"
    r"optimi[sz]e|trade[ -]?offs?|architecture|time complexity|"
    r"(?:re)?design (?:a|an|the|it)|plan a|phased plan|justif(?:y|ication)|"
    r"critically)\b",
    re.IGNORECASE,
)
_PROOF = re.compile(
    r"\b(?:prove|proof|derive|theorem|axiom|show that (?:every|all|any|no))\b",
    re.IGNORECASE,
)
_SYSTEMS = re.compile(
    r"\b(?:distributed|concurren(?:t|tly|cy)|consistency|deadlocks?|"
    r"race condition|lock[ -]free|lineari[sz]ab(?:le|ility)|idempotent|"
    r"fault[ -]toleran(?:t|ce)|network partitions?|shard(?:ed|ing)|"
    r"zero[ -]downtime|consensus|leader election|multi[ -]tenant|"
    r"compiler|thread[ -]safe)\b",
    re.IGNORECASE,
)
_TOOL = re.compile(
    r"\b(?:search|browse|look up)\s+(?:the\s+)?(?:web|internet|online)\b"
    r"|\b(?:use|call|invoke)\s+(?:a |the )?"
    r"(?:tools?|api|browser|calculator|terminal|shell)\b"
    r"|\b(?:run|execute)\s+(?:the |a |this )?(?:command|script|code)\b"
    r"|\b(?:query|search)\s+(?:the |a )?database\b"
    r"|\b(?:fetch|visit|open)\s+(?:the |a )?(?:url|website|webpage)\b",
    re.IGNORECASE,
)
_STRUCTURED = re.compile(
    r"\b(?:return|respond|output|provide|produce|format|formatted|generate)"
    r"\b[^.!?\n]{0,80}\b(?:json|yaml|xml|schema|csv)\b"
    r"|\b(?:json|yaml|xml|csv)\s+(?:format|output|schema)\b"
    r"|\b(?:strict|valid)\s+(?:json|yaml|xml|csv)\b",
    re.IGNORECASE,
)
_MULTIMODAL = re.compile(
    r"\b(?:inspect|analy[sz]e|describe|identify|read|view|look at|"
    r"transcribe|listen to|interpret)\b[^.!?\n]{0,60}"
    r"\b(?:image|picture|photo|photograph|screenshot|audio|video|recording)\b",
    re.IGNORECASE,
)
_CONSTRAINT = re.compile(
    r"\b(?:must|must not|do not|never|ensure|only|at least|at most|"
    r"no more than|exactly|without|requires?|constraints?|dependencies|"
    r"dependent on)\b|^[ \t]*(?:\d+[.)]|[-*])[ \t]+",
    re.IGNORECASE | re.MULTILINE,
)
_STRUCTURED_FORMATS: dict[str, Literal["json", "yaml", "xml", "csv"]] = {
    "json": "json",
    "yaml": "yaml",
    "xml": "xml",
    "csv": "csv",
}


def _distinct(pattern: re.Pattern[str], text: str) -> int:
    return len({match.group().lower() for match in pattern.finditer(text)})


def _reasoning_signal(
    request: str, *, math_task: bool, coding_task: bool
) -> tuple[float, bool]:
    """Grade reasoning demand; return the signal and whether it is multi-step.

    One light cue ("why", "compare") is worth 0.4 and one deep cue ("prove",
    "trade-offs") 0.6, or 0.7 when it asks for a proof. Each further
    distinct cue adds 0.1, up to 1.
    """
    light = _distinct(_REASONING, request)
    deep = _distinct(_DEEP_REASONING, request)
    systems = _distinct(_SYSTEMS, request)
    hard_code = coding_task and bool(
        re.search(r"\b(?:debug|algorithm)\b", request, re.IGNORECASE)
    )
    if deep or systems:
        base = 0.7 if _PROOF.search(request) else 0.6
        extra = light + deep + systems - 1
    elif light or math_task or hard_code:
        base, extra = 0.4, max(light - 1, 0)
    else:
        return 0.0, False
    return min(base + 0.1 * extra, 1.0), bool(deep)


def estimate_tokens(text: str) -> int:
    """Estimate tokens without a model tokenizer; actual usage may be higher."""
    return max(
        math.ceil(len(text.encode("utf-8")) / 3), len(_TOKEN_PARTS.findall(text))
    )


def analyze(
    messages: list[ChatMessage],
    config: ComplexityConfig,
    *,
    context_window: int = 8192,
    requires_tool_use: bool = False,
    requires_structured_output: bool = False,
    requires_multimodal: bool = False,
) -> RequestAnalysis:
    """Analyze the latest user request and its conversation context.

    Input tokens cover all messages; context tokens are the portion outside
    the latest user message. Context pressure uses the entire input.
    """
    if context_window <= 0:
        raise ValueError("context_window must be positive")

    token_counts = [estimate_tokens(message.content) for message in messages]
    input_tokens = sum(token_counts)
    last_user = next(
        (i for i in range(len(messages) - 1, -1, -1) if messages[i].role == "user"),
        None,
    )
    context_tokens = input_tokens - (
        token_counts[last_user] if last_user is not None else 0
    )
    full_request = messages[last_user].content if last_user is not None else ""
    request = full_request
    first_line = full_request.split("\n", 1)[0]
    keyword = _CONTEXT_KEYWORD.search(first_line)
    colon = first_line.find(":", keyword.end()) if keyword else -1
    if colon >= 0:
        # "Summarize the following text: <payload>" analyzes only the instruction.
        request = first_line[: colon + 1]
    instructions = "\n".join(
        [message.content for message in messages if message.role == "system"]
        + [full_request]
    )
    all_text = "\n".join(message.content for message in messages)
    contains_code = bool(_CODE.search(all_text))
    summary = bool(re.search(r"\bsummari[sz]e\b|\bsummary\b", request, re.IGNORECASE))
    extraction = bool(re.search(r"\bextract(?:ion)?\b", request, re.IGNORECASE))
    classification = bool(
        re.search(r"\bclassif(?:y|ication)\b", request, re.IGNORECASE)
    )
    coding_task = bool(_CODING.search(request)) and (
        not (summary or extraction or classification)
        or bool(_CODING_ACTION.search(request))
    )
    math_task = not coding_task and (
        bool(_MATH.search(request))
        or (bool(_QUANTITY.search(request)) and len(_NUMBER.findall(full_request)) >= 2)
    )
    reasoning, multistep = _reasoning_signal(
        request, math_task=math_task, coding_task=coding_task
    )
    tool_use = requires_tool_use or bool(_TOOL.search(instructions))
    structured_match = _STRUCTURED.search(instructions)
    structured = requires_structured_output or bool(structured_match)
    format_match = (
        re.search(r"\b(json|yaml|xml|csv)\b", structured_match.group(), re.IGNORECASE)
        if structured_match
        else None
    )
    structured_format = (
        _STRUCTURED_FORMATS[format_match.group().lower()] if format_match else None
    )
    multimodal = requires_multimodal or bool(_MULTIMODAL.search(instructions))

    if coding_task:
        task_type = "coding"
        task_score = 0.7 if re.search(r"\bdebug\b", request, re.IGNORECASE) else 0.6
    elif math_task:
        task_type, task_score = "math", 0.65
    elif summary:
        task_type, task_score = "summarization", 0.15
    elif extraction:
        task_type, task_score = "extraction", 0.15
    elif classification:
        task_type, task_score = "classification", 0.1
    else:
        task_type, task_score = "general", 0.15
    if multistep:
        task_score = max(task_score, 0.7)

    signals = {
        "reasoning": reasoning,
        "coding": 0.8 if coding_task else 0.2 if contains_code else 0.0,
        "task": task_score,
        "context": min(input_tokens / context_window, 1.0),
        "dependency": min(len(_CONSTRAINT.findall(request)) / 5, 1.0),
        "structural": 0.7 if structured else 0.0,
    }
    score = score_complexity(signals, config)
    return RequestAnalysis(
        task_type=task_type,
        input_tokens=input_tokens,
        context_tokens=context_tokens,
        contains_code=contains_code,
        requires_reasoning=reasoning > 0,
        requires_tool_use=tool_use,
        requires_structured_output=structured,
        structured_format=structured_format,
        requires_multimodal=multimodal,
        complexity_score=score,
        complexity_tier=complexity_tier(score, config),
        signals=signals,
    )
