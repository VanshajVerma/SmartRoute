# Routing strategies

SmartRoute first excludes models that are disabled, violate provider or cost
restrictions, lack required capabilities, exceed the estimated context limit,
or cannot satisfy a configured latency limit. Unknown latency does not satisfy
a hard latency limit. Token counts and resulting costs are estimates, not
guarantees of provider acceptance or spending.

## Complexity scoring

The analyzer matches patterns in the latest user message and gives six signals a
value from 0 to 1: reasoning, coding, task, context, dependency (constraints), and
structural (output format). Each value is scaled by its weight divided by the largest
weight, and the scaled values are combined as:

```text
score = 1 - (1 - s1) * (1 - s2) * ... * (1 - s6)
```

Another signal can only raise the score, and a signal that doesn't apply has no
effect: a math proof is not marked down for containing no code. With the default
weights, reasoning can reach 1 alone, while coding alone reaches at most 0.45 and
context alone at most 0.2.

A score up to 0.35 is `simple`, up to 0.70 is `medium`, and above that `complex`. Set
`router.complexity.weights` and `router.complexity.thresholds` to change this.
`smartroute bench tiers` compares the result with a dataset's difficulty labels.

In a conversation, the latest user message is scored. A short message (up to 200
characters) also keeps the difficulty of the request before it, unless it clearly stands
alone ("What is the capital of France?"), is thanks, or only rewords the last answer. A
question that shares distinctive words with the last exchange counts as a follow-up. A
longer message counts as a follow-up only when it opens by reporting a failure. In doubt,
the rule inherits: that may cost more, but it won't send hard work to a weak model. The decision's `follow_up` metadata shows when this happened.

Known limits: follow-up detection is a heuristic and is sometimes wrong. Patterns are
English keywords, so a hard question in plain words can
score too low. Set
`model_override`, or use the `quality` objective, when you know better.

## Capabilities and selection

Capabilities come from two sources. Flags you pass (`requires_tool_use`,
`requires_structured_output`, `requires_multimodal`) are hard requirements.
Keyword hints the analyzer infers from the prompt (for example "return JSON" or
"describe this image") are preferences: they filter models normally, but if no
model satisfies them SmartRoute retries without them and says so in the
decision reason. Execution refuses only explicit tool, multimodal, or non-JSON
structured-output requirements; a prompt that merely mentions an API, an image,
or XML is answered as text.

The balanced objective first picks the nearest eligible complexity tier at
or above the analyzed tier, or the highest eligible lower tier when none is
available. Within that tier, it balances known quality, estimated cost and
known latency. If a metric is missing for any ranked model, that metric is
omitted from the comparison rather than invented. Cost, quality and latency
objectives rank across eligible tiers. Selection has deterministic tie-breaking
and includes an explanation and candidate metadata.

Historical quality observations are supplied explicitly; SmartRoute does not
infer them from model tiers. They are associated with a task type, provider,
and provider model ID, and retain the evaluator method and sample count.
Human, rubric, automated, and LLM-judge scores may not be comparable; a mean
across methods is an assumption, not ground truth. Configure history usage
only when the scores and evaluation procedures are suitable for the policy.

For example, to record a reviewed observation:

```python
from smartroute.tracking.history import QualityObservation, SQLiteQualityHistory

history = SQLiteQualityHistory(".smartroute/quality.db")
history.record(
    QualityObservation(
        provider="mock",
        model_id="mock-balanced",
        task_type="coding",
        quality=0.8,  # Example input, not a measured model score.
        method="human",
    )
)
print(history.lookup("coding"))
```

Quality observations do not include prompts or model responses. Retention for
this store is explicit via `history.prune_before(aware_datetime)` and does not
run automatically during a dry run. Set `router.quality_history.enabled` to
use observations when routing, and set `router.quality_history.database_path`
to the same database used to record them. History use is disabled by default.

Validation-based escalation is also disabled by default. When enabled with
`router.validation.enabled`, a completion requires a trusted
`validator(content) -> score` callback returning a finite score from 0 to 1.
Only a score below `router.validation.threshold` triggers escalation, and only
to a stronger eligible tier. Validation is application-specific; a score does
not establish objective model quality. Attempts, estimates, and known usage
are recorded separately. A failure to meet the threshold is reported rather
than returned as a successful response.

SmartBench also offers always-cheap, always-strong, seeded random, complexity,
and quality-aware comparisons. Its replay-only oracle is an offline reference,
not a deployable strategy. See [benchmarking methodology](benchmarking.md).
