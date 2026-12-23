"""Deterministic request analysis without a model call or external tokenizer."""

import math
import re
from dataclasses import dataclass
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


# In a conversation, a short message inherits the difficulty of the request before
# it unless it clearly stands alone. Missing a follow-up sends hard work to a weak
# model, while a false one only costs more, so the default favors inheriting.
_MAX_FOLLOW_UP_CHARS = 200
_OPENER = re.compile(
    r"\W*(?:(?:also|now|next|so|but|and|then|ok|okay|great|thanks|cool|please|hey|hi|"
    r"(?:can|could|would|will) you)\b\W*)*",
    re.IGNORECASE,
)
_NEW_TOPIC = re.compile(
    r"^\W*(?:unrelated|off[ -]topic|(?:switching|changing) (?:topics?|subjects?)|"
    r"(?:new|next|another|different|quick) "
    r"(?:question|topic))\b",
    re.IGNORECASE,
)
_STANDALONE = re.compile(
    r"(?:(?:what|who|whose|when|where|which|how|why|is|are|was|were|do|does|did|"
    r"should|can|tell|give|write|explain|describe|create|recommend|i need|i want)\b"
    r"(?:\W+\w+){2}|(?:what's|who's|define|convert|name|list|suggest|translate|"
    r"calculate|draft|compose|plan)\b\W+\w+)",
    re.IGNORECASE,
)
# "it" and "that" often refer to nothing: "What time is it?", "Is it safe to ...?"
_EMPTY_IT = re.compile(
    r"\btime is it\b|\b(?:is|was) it (?:\w+day|safe|going to|possible|true|normal|"
    r"legal|ok|okay|an?|rain\w*|cold|hot)\b|\bit takes?\b|\bwhen was it\b",
    re.IGNORECASE,
)
_REFERENCE = re.compile(
    r"\b(?:it|these|those|them|above|again|instead|(?:what|how) about|what if|"
    r"you sure|better|else|more|other|another|different|same|further|alternatives?|"
    r"this(?! (?:week|weekend|month|year|morning|evening|afternoon))|"
    r"(?:which|the|other) ones?|"
    r"the (?:\w+ )?(?:step|case|argument|claim|assumption|result|output|error)|"
    r"your (?:\w+ )?(?:mind|answer|proof|code|solution|function|plan|"
    r"design|work|version)|"
    r"(?:first|second|third|last|previous) (?:part|step|point|option|case|half|"
    r"section|example|proof|approach|one)|"
    r"(?:of|do|does|did|is|was|would|will|can|could|should|for|"
    r"to|with|on|why|about|like|fix|use|in|and) that)\b"
    r"|^\W*that\b|\bthat\W*$",
    re.IGNORECASE,
)
# "What is the complexity?" leaves its subject to the conversation.
_BARE_SUBJECT = re.compile(r"^(?:\w+\W+){1,4}the \w+\W*$", re.IGNORECASE)
_STILL_FAILING = re.compile(
    r"^\W*(?:it|that|this|now)\b[^\n]*\b(?:fail\w*|errors?|broken|crash\w*|wrong)\b"
    r"|\bstill\b|\b(?:same|new|another|different) (?:error|problem|issue)\b",
    re.IGNORECASE,
)
# Rewording the previous answer is easy however hard that answer was to write.
_REWORDING = re.compile(
    r"(?:translate|rephrase|reword|shorten|proofread|reformat|summari[sz]e|condense|"
    r"tl;?dr|make (?:it|that|this) (?:shorter|longer|simpler|(?:more|less) "
    r"(?:concise|formal|casual|polite|friendly))|"
    r"(?:put|turn) (?:it|that|this) in(?:to)? (?:a )?(?:bullet|table|list)|"
    r"fix (?:the|any) (?:typos?|grammar|spelling))\b",
    re.IGNORECASE,
)
_PROGRAMMING = re.compile(
    r"\b(?:python|javascript|typescript|rust|go|golang|java|kotlin|swift|ruby|"
    r"sql|bash|code|function)\b|\bc(?:\+\+|#)",
    re.IGNORECASE,
)
_WORD = re.compile(r"[a-z]+(?:['’][a-z]+)?", re.IGNORECASE)
_QUESTION = re.compile(
    r"(?:what|who|whose|when|where|which|how|why|is|are|can|was|were|do|does|did|"
    r"should|what's|who's)\b",
    re.IGNORECASE,
)
_CLOSING = re.compile(
    r"\b(?:thanks|thank you|thx|ty|cheers|appreciated?|makes sense|exactly what i|"
    r"good (?:night|bye)|goodbye|talk later|brilliant|fixed it|that worked)\b",
    re.IGNORECASE,
)
_WANTS_MORE = re.compile(
    r"\?|\b(?:now|but|also|next|then|still|not|can|could|would|please|add|make|fix|"
    r"change|do|try|show|write|explain|why|how|what|wrong|error|fail\w*)\b",
    re.IGNORECASE,
)
_COMMON_WORDS = frozenset(
    "about after again answer because before being between could different doing "
    "every example explain first going great other people please question really "
    "right should something still their there these thing things think those using "
    "wants where which while would write years".split()
)
_THANKS = frozenset(
    "thanks thank thx cheers great perfect cool nice awesome excellent good ok okay "
    "got sense helps helped works worked understood hi hello hey bye goodbye "
    "all".split()
)
_THANKS_FILLER = frozenset(
    "you so much very a lot really it it's that that's this is was now no i see for "
    "the makes have well and to me".split()
)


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


@dataclass(frozen=True)
class _Demand:
    """What one user message asks for, independent of the conversation size."""

    task_type: str
    reasoning: float
    coding: float
    task: float
    dependency: float

    def combined(self, earlier: "_Demand") -> "_Demand":
        return _Demand(
            task_type=(
                earlier.task_type if self.task_type == "general" else self.task_type
            ),
            reasoning=max(self.reasoning, earlier.reasoning),
            coding=max(self.coding, earlier.coding),
            task=max(self.task, earlier.task),
            dependency=max(self.dependency, earlier.dependency),
        )


def _demand(full_request: str) -> _Demand:
    request = full_request
    first_line = full_request.split("\n", 1)[0]
    keyword = _CONTEXT_KEYWORD.search(first_line)
    colon = first_line.find(":", keyword.end()) if keyword else -1
    if colon >= 0:
        # "Summarize the following text: <payload>" analyzes only the instruction.
        request = first_line[: colon + 1]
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
    return _Demand(
        task_type=task_type,
        reasoning=reasoning,
        coding=0.8 if coding_task else 0.0,
        task=task_score,
        dependency=min(len(_CONSTRAINT.findall(request)) / 5, 1.0),
    )


def _message_role(text: str) -> Literal["request", "follow_up", "aside"]:
    """Classify a user message by how it depends on the conversation.

    A request stands alone, a follow-up continues earlier work, and an aside
    (thanks, or rewording an answer) does neither.
    """
    if len(text) > _MAX_FOLLOW_UP_CHARS:
        # Usually a new request, unless it reports a failure and pastes the output.
        opening = text.lstrip()[:_MAX_FOLLOW_UP_CHARS].split("\n", 1)[0]
        return "follow_up" if _STILL_FAILING.search(opening) else "request"
    words = [word.lower().replace("’", "'") for word in _WORD.findall(text)]
    known = _THANKS | _THANKS_FILLER
    if any(word in _THANKS for word in words) and all(word in known for word in words):
        return "aside"
    if len(words) <= 8 and _CLOSING.search(text) and not _WANTS_MORE.search(text):
        return "aside"
    if _NEW_TOPIC.search(text):
        return "request"
    opener = _OPENER.match(text)
    core = text[opener.end() :] if opener else text
    if _REWORDING.match(core):
        # Translating code to another language is real work, not rewording.
        return "follow_up" if _PROGRAMMING.search(core) else "aside"
    if _REFERENCE.search(_EMPTY_IT.sub(" ", core)) or _BARE_SUBJECT.search(core):
        return "follow_up"
    return "request" if _STANDALONE.match(core) else "follow_up"


def _topic_words(text: str) -> set[str]:
    """Distinctive words, with a plural "s" removed so that forms match."""
    words = {word.lower().rstrip("s") for word in _WORD.findall(text)}
    return {word for word in words if len(word) >= 5} - _COMMON_WORDS


def _continues(messages: list[ChatMessage], last_user: int) -> bool:
    """Whether the user message at ``last_user`` builds on earlier messages."""
    text = messages[last_user].content
    role = _message_role(text)
    if role != "request" or len(text) > _MAX_FOLLOW_UP_CHARS:
        return role == "follow_up"
    opener = _OPENER.match(text)
    if _NEW_TOPIC.search(text) or not _QUESTION.match(
        text, opener.end() if opener else 0
    ):
        return False
    # A complete question about words from the last exchange is still about it.
    recent = "\n".join(
        message.content
        for message in messages[max(0, last_user - 2) : last_user]
        if message.role != "system"
    )
    return not _topic_words(text).isdisjoint(_topic_words(recent))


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
    the latest user message. Context pressure uses the entire input. A short
    follow-up such as "continue" keeps the difficulty of the request it refers to.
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
    demand = _demand(full_request)
    follow_up = False
    if last_user is not None and _continues(messages, last_user):
        for message in reversed(messages[:last_user]):
            if message.role != "user":
                continue
            role = _message_role(message.content)
            if role == "aside":
                continue
            demand = demand.combined(_demand(message.content))
            follow_up = True
            if role == "request":
                break
    instructions = "\n".join(
        [message.content for message in messages if message.role == "system"]
        + [full_request]
    )
    all_text = "\n".join(message.content for message in messages)
    contains_code = bool(_CODE.search(all_text))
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

    signals = {
        "reasoning": demand.reasoning,
        "coding": max(demand.coding, 0.2 if contains_code else 0.0),
        "task": demand.task,
        "context": min(input_tokens / context_window, 1.0),
        "dependency": demand.dependency,
        "structural": 0.7 if structured else 0.0,
    }
    score = score_complexity(signals, config)
    return RequestAnalysis(
        task_type=demand.task_type,
        input_tokens=input_tokens,
        context_tokens=context_tokens,
        contains_code=contains_code,
        requires_reasoning=demand.reasoning > 0,
        requires_tool_use=tool_use,
        requires_structured_output=structured,
        structured_format=structured_format,
        requires_multimodal=multimodal,
        complexity_score=score,
        complexity_tier=complexity_tier(score, config),
        signals=signals,
        follow_up=follow_up,
    )
