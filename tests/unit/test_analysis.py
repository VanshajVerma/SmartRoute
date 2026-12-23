"""Tests for request features and deterministic complexity scoring."""

import math
import time

import pytest

from smartroute.core.analyzer import analyze, estimate_tokens
from smartroute.core.complexity import complexity_tier, score_complexity
from smartroute.core.schemas import ChatMessage, ComplexityConfig


def request(text: str, **kwargs: object):
    return analyze(
        [ChatMessage(role="user", content=text)],
        ComplexityConfig(),
        **kwargs,
    )


@pytest.mark.parametrize(
    ("text", "task_type"),
    [
        ("Classify this feedback as positive or negative.", "classification"),
        ("Summarize this article.", "summarization"),
        ("Extract the names and dates.", "extraction"),
        ("What is 2 + 2?", "math"),
        ("Write a Python function to sort a list.", "coding"),
        ("Debug this code: `print(value)`", "coding"),
    ],
)
def test_common_task_types(text: str, task_type: str) -> None:
    result = request(text)
    assert result.task_type == task_type
    assert 0 <= result.complexity_score <= 1
    assert all(0 <= value <= 1 for value in result.signals.values())


def test_reasoning_is_detected_even_in_a_short_request() -> None:
    result = request("Prove that the square root of 2 is irrational.")
    assert result.requires_reasoning
    assert result.signals["reasoning"] == 0.7
    assert result.complexity_tier == "complex"


def test_multistep_reasoning_exceeds_simple_classification() -> None:
    simple = request("Classify this feedback as positive or negative.")
    reasoning = request("Compare the trade-offs step by step and explain why.")
    assert simple.complexity_tier == "simple"
    assert reasoning.requires_reasoning
    assert reasoning.complexity_score > simple.complexity_score


def test_code_presence_alone_does_not_make_a_summary_complex() -> None:
    result = request("Summarize this code:\n```python\ndef f(x):\n    return x\n```")
    assert result.contains_code
    assert result.task_type == "summarization"
    assert result.signals["coding"] < 0.5
    assert result.complexity_tier == "simple"


def test_debugging_and_algorithm_design_signal_reasoning() -> None:
    debugging = request("Debug this code: `print(value)`")
    algorithm = request("Implement an efficient sorting algorithm.")
    assert debugging.requires_reasoning and algorithm.requires_reasoning
    assert debugging.complexity_tier == "medium"
    assert algorithm.complexity_tier == "medium"


def test_long_context_is_measured_separately_from_reasoning() -> None:
    short = request("Summarize this article: evidence.")
    long = request(
        "Summarize this article: " + "The reason why we analyze evidence. " * 2000
    )
    assert not long.requires_reasoning
    assert long.signals["reasoning"] == short.signals["reasoning"] == 0
    assert long.signals["context"] == 1
    assert long.complexity_tier == "simple"
    assert long.input_tokens > short.input_tokens


def test_context_tokens_are_subset_of_all_input_tokens() -> None:
    messages = [
        ChatMessage(role="system", content="Be brief."),
        ChatMessage(role="user", content="A previous question"),
        ChatMessage(role="assistant", content="An earlier answer"),
        ChatMessage(role="user", content="Summarize this."),
    ]
    result = analyze(messages, ComplexityConfig())
    assert result.input_tokens == sum(estimate_tokens(m.content) for m in messages)
    assert result.context_tokens == result.input_tokens - estimate_tokens(
        messages[-1].content
    )
    assert result.signals["context"] == result.input_tokens / 8192


def test_non_ascii_and_punctuation_contribute_to_token_estimate() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("你好世界") >= 4
    assert estimate_tokens("(){},") >= 5


def test_capabilities_inferred_or_explicitly_required() -> None:
    inferred = request("Search the web and return the results as JSON.")
    assert inferred.requires_tool_use
    assert inferred.requires_structured_output
    assert inferred.signals["structural"] > 0
    explicit = request(
        "Hello.",
        requires_tool_use=True,
        requires_structured_output=True,
        requires_multimodal=True,
    )
    assert explicit.requires_tool_use
    assert explicit.requires_structured_output
    assert explicit.requires_multimodal
    assert request("Describe this image.").requires_multimodal
    assert request("Use tools to answer.").requires_tool_use


def test_previous_assistant_instructions_do_not_set_current_capabilities() -> None:
    result = analyze(
        [
            ChatMessage(role="assistant", content="Search the web and return JSON."),
            ChatMessage(role="user", content="Hello."),
        ],
        ComplexityConfig(),
    )
    assert not result.requires_tool_use
    assert not result.requires_structured_output


def test_system_output_requirement_is_respected() -> None:
    result = analyze(
        [
            ChatMessage(role="system", content="Always respond in JSON format."),
            ChatMessage(role="user", content="Hello."),
        ],
        ComplexityConfig(),
    )
    assert result.requires_structured_output
    assert request(
        "Summarize this article: Hello. Return output as JSON."
    ).requires_structured_output


def test_stability_and_configurable_weights() -> None:
    messages = [ChatMessage(role="user", content="Prove this equation step by step.")]
    defaults = ComplexityConfig()
    assert analyze(messages, defaults) == analyze(messages, defaults)
    reasoning_only = ComplexityConfig(
        weights={
            "reasoning": 1.0,
            "coding": 0.0,
            "task": 0.0,
            "context": 0.0,
            "dependency": 0.0,
            "structural": 0.0,
        }
    )
    result = analyze(messages, reasoning_only)
    assert result.complexity_score == result.signals["reasoning"]
    assert result.complexity_tier == "complex"


def test_threshold_boundaries_are_inclusive_and_configurable() -> None:
    config = ComplexityConfig(simple_threshold=0.2, medium_threshold=0.6)
    assert complexity_tier(0.2, config) == "simple"
    assert complexity_tier(math.nextafter(0.2, 1), config) == "medium"
    assert complexity_tier(0.6, config) == "medium"
    assert complexity_tier(math.nextafter(0.6, 1), config) == "complex"


def test_missing_or_invalid_scoring_signals_fail() -> None:
    config = ComplexityConfig()
    signals = {
        "reasoning": 0.2,
        "coding": 0.2,
        "task": 0.2,
        "context": 0.2,
        "dependency": 0.2,
        "structural": 0.2,
    }
    scaled = [0.2 * weight / 0.40 for weight in config.weights.values()]
    expected = 1 - math.prod(1 - value for value in scaled)
    assert score_complexity(signals, config) == pytest.approx(expected)
    del signals["reasoning"]
    with pytest.raises(ValueError, match="missing signals"):
        score_complexity(signals, config)
    signals["reasoning"] = float("nan")
    with pytest.raises(ValueError, match="signals"):
        score_complexity(signals, config)


def test_empty_input_and_invalid_context_window() -> None:
    result = analyze([], ComplexityConfig())
    assert result.input_tokens == result.context_tokens == 0
    assert result.complexity_tier == "simple"
    with pytest.raises(ValueError, match="context_window"):
        analyze([], ComplexityConfig(), context_window=0)


@pytest.mark.parametrize(
    "unit", ["\n", " \n", "-\n", "text ", "a=", "a", "a + 1 ", "how "]
)
def test_analysis_is_linear_on_adversarial_text(unit: str) -> None:
    # Shaped like the largest API request: 16 messages of 16 KiB each.
    content = unit * (16_384 // len(unit))
    messages = [ChatMessage(role="user", content=content) for _ in range(16)]
    start = time.perf_counter()
    analyze(messages, ComplexityConfig(), context_window=1_000_000)
    assert time.perf_counter() - start < 2


def test_equation_pattern_is_linear_on_trailing_whitespace() -> None:
    messages = [ChatMessage(role="user", content="a+" + " " * 200_000)]
    start = time.perf_counter()
    analyze(messages, ComplexityConfig(), context_window=1_000_000)
    assert time.perf_counter() - start < 2


def test_irrelevant_signals_do_not_dilute_the_score() -> None:
    signals = dict.fromkeys(ComplexityConfig().weights, 0.0)
    alone = score_complexity({**signals, "reasoning": 0.9}, ComplexityConfig())
    assert alone == pytest.approx(0.9)
    more = score_complexity(
        {**signals, "reasoning": 0.9, "coding": 0.5}, ComplexityConfig()
    )
    assert alone < more <= 1


@pytest.mark.parametrize(
    "text",
    [
        "Write a haiku about rust on an old car.",
        "Call Dana at 555-0142.",
        "Suggest a stretching program for beginners.",
    ],
)
def test_everyday_wording_is_not_mistaken_for_code_or_math(text: str) -> None:
    result = request(text)
    assert result.task_type == "general"
    assert result.complexity_tier == "simple"


def test_context_header_limits_analysis_to_the_instruction() -> None:
    payload = "Note: summarize the following text: prove this theorem step by step"
    result = analyze([ChatMessage(role="user", content=payload)], ComplexityConfig())
    assert result.task_type == "summarization"
    assert result.signals["reasoning"] == 0


PROOF = "Prove that there are infinitely many primes congruent to 3 modulo 4."


def conversation(*user_messages: str):
    messages = []
    for text in user_messages:
        messages.append(ChatMessage(role="user", content=text))
        messages.append(ChatMessage(role="assistant", content="An answer."))
    return analyze(messages[:-1], ComplexityConfig())


@pytest.mark.parametrize(
    "text",
    [
        "continue",
        "Now fix the second part.",
        "Why does that hold?",
        "Are you sure? Check it again.",
        "What about the case n = 2?",
        "That is wrong, redo the last step.",
        "yes please",
        "add error handling",
        "Why are there infinitely many of the primes?",
        "Perfect, now add a stronger bound",
        "it's still failing",
        "10k requests per second",
        "is there a better way?",
        "translate it into Go",
    ],
)
def test_follow_ups_keep_the_difficulty_of_the_request(text: str) -> None:
    result = conversation(PROOF, text)
    assert result.follow_up
    assert result.complexity_tier == "complex"


def test_long_failure_reports_are_follow_ups() -> None:
    trace = '  File "worker.py", line 10, in run\n' * 10
    assert conversation(PROOF, "Still failing:\n" + trace).follow_up
    article = "Here is an article about gardens. " * 20
    assert not conversation(PROOF, article).follow_up


@pytest.mark.parametrize("aside", ["thanks!", "ok", "make it shorter", "yes"])
def test_follow_ups_look_past_asides(aside: str) -> None:
    result = conversation(PROOF, aside, "now fix the second part")
    assert result.complexity_tier == "complex"


def test_follow_ups_look_past_other_follow_ups() -> None:
    assert conversation(PROOF, "continue", "go on").complexity_tier == "complex"
    # The nearest full request counts, not the hardest one so far.
    result = conversation(PROOF, "Name three fruits.", "continue")
    assert result.complexity_tier == "simple"


@pytest.mark.parametrize(
    "text",
    [
        "What is the capital of France?",
        "Thanks, that helps!",
        "Thank you so much",
        "Great, that makes sense.",
        "it works now, thanks",
        "What time is it in Tokyo?",
        "Also, what's the capital of Spain?",
        "Cheers mate!",
        "ok that fixed it, thank you!",
        "Can dogs eat blueberries?",
        "Translate it into Spanish.",
        "Summarize that in one sentence.",
    ],
)
def test_new_or_light_requests_do_not_inherit_difficulty(text: str) -> None:
    result = conversation(PROOF, text)
    assert not result.follow_up
    assert result.complexity_tier == "simple"


def test_single_messages_are_never_follow_ups() -> None:
    assert not request("Now fix the second part.").follow_up
