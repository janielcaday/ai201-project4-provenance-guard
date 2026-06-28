# Provenance Guard

A Flask backend that analyzes text submissions, scores how likely they are to be AI-generated using two independent signals, surfaces a plain-language transparency label, logs every decision to an audit trail, and lets creators appeal a verdict.

---

## Architecture Overview — input to transparency label

A submission travels through a fixed pipeline. The input is raw text plus a `creator_id`; the output is a verdict, a confidence score, and a human-readable label.

```mermaid
flowchart TD
    A["POST /submit\n{ text, creator_id }"] --> B[Signal 1\nStylometric Heuristics\npure Python]
    A --> C[Signal 2\nLLM Classification\nGroq · llama-3.3-70b-versatile]

    B --> B1[Type-Token Ratio]
    B --> B2[Sentence-length variance]
    B --> B3[Punctuation density]
    B1 & B2 & B3 --> B4[stylometric_score 0–1]

    C --> C1[llm_score 0–1]

    B4 & C1 --> D["compute_confidence()\n0.70 · llm_score + 0.30 · stylometric_score"]
    D --> E["_get_attribution(score)\n≥ 0.80 → likely_ai\n0.35–0.79 → uncertain\n< 0.35 → likely_human"]
    E --> F["generate_label(verdict)\ntitle + note text"]
    F --> G[append record to audit_log.jsonl]
    G --> H[JSON response\ncontent_id · attribution · label\nscores · confidence · status]

    style A fill:#4f46e5,color:#fff,stroke:#3730a3
    style B fill:#0369a1,color:#fff,stroke:#075985
    style B1 fill:#bae6fd,color:#0c4a6e,stroke:#7dd3fc
    style B2 fill:#bae6fd,color:#0c4a6e,stroke:#7dd3fc
    style B3 fill:#bae6fd,color:#0c4a6e,stroke:#7dd3fc
    style B4 fill:#0284c7,color:#fff,stroke:#0369a1
    style C fill:#7c3aed,color:#fff,stroke:#6d28d9
    style C1 fill:#7c3aed,color:#fff,stroke:#6d28d9
    style D fill:#0f766e,color:#fff,stroke:#0d9488
    style E fill:#b45309,color:#fff,stroke:#92400e
    style F fill:#15803d,color:#fff,stroke:#166534
    style G fill:#475569,color:#fff,stroke:#334155
    style H fill:#1e293b,color:#fff,stroke:#0f172a
```

Concrete path through the code (`app.py`):

1. `/submit` validates that both `text` and `creator_id` are present (400 if not).
2. A `content_id` UUID is minted.
3. `compute_stylometric_score(text)` returns the combined stylometric score plus
   its three sub-scores.
4. `compute_llm_score(text)` calls Groq and parses a single 0–1 float.
5. `compute_confidence(llm_score, stylometric_score)` produces the weighted score.
6. `_get_attribution(score)` maps the score to one of three buckets.
7. `generate_label(verdict)` looks up the exact title/note text.
8. The full record is appended to `audit_log.jsonl`; the response is returned.

Appeals follow a second, shorter path (`/appeal`): validate ownership, copy the original scores into a new `under_review` record, and append it to the same log.

---

## Detection Signals

Two signals, deliberately chosen to be **independent** — one structural, one semantic — so the combination carries more information than either alone.

### Signal 1 — Stylometric Heuristics (pure Python)

Statistical properties of the text, no model call. Three sub-heuristics, each 0–1, combined as `0.20·TTR + 0.40·variance + 0.40·punctuation`.

| Sub-heuristic | What it measures | Why it was chosen | What it misses |
|---|---|---|---|
| **Type-Token Ratio** | Vocabulary diversity (unique words / total words) | Cheap proxy for lexical richness | On short passages almost everything sits at TTR 0.85–0.90, so it barely separates human from AI — hence its low 0.20 weight |
| **Sentence-length variance** | How uneven sentence lengths are | AI text tends to be metronomic; human writing bursts and trails | A human writing in a tight, uniform style (technical docs) looks AI; very short inputs (<3 sentences) fall back to 0.5 |
| **Punctuation density** | Ratio of "complex" marks (`— ; :`) to "casual" marks (`! ? ( )`) | Em-dashes and semicolons are a strong AI tell in practice | Trivially gamed — strip the em-dashes and the signal collapses; text with no punctuation falls back to 0.5 |

**Why these:** they are fast, fully transparent (every number is inspectable in the audit log), and require no external dependency, which makes them a useful sanity check on the LLM rather than a second black box.

**Two design corrections I made during the build** (both visible in
`signals.py` comments):

- **TTR was originally an inverted-U** peaking at 0.6. Real short passages all sit at 0.85–0.90, which that curve crushed to ~0 and turned the signal into pure noise. I remapped it to a **monotonic** curve (higher diversity → more AI-leaning).
- **Sentence-length variance originally divided by 20**, which compressed every real input into the 0.65–0.76 band and killed its discriminating power. The divisor is now 12, matching where real human/AI short-text standard deviations actually cluster (4–12 words).

### Signal 2 — LLM Classification (Groq, `llama-3.3-70b-versatile`)

The model is prompted to return a single 0–1 decimal: 0 = clearly human, 1 = clearly AI. The system prompt pushes it to **use the full range** and reserve the 0.3–0.6 band for genuinely mixed cases.

**Why this:** it captures holistic, semantic cues the heuristics can't — tonal consistency, filler transitions ("it is important to note", "furthermore"), generic hedging, lack of personal stake. `temperature=0.0` for determinism; on any API error or unparseable reply it falls back to `0.5` (maximum uncertainty) rather than guessing a verdict.

**What it misses:** it inherits the model's biases. Formal human writing reads as AI to it (the model was trained on exactly that register), and it can be fooled by AI text lightly edited to add idiosyncrasy. It is also the only network dependency and the slowest step.

---

## Confidence Scoring

### How the signals combine

```
confidence = 0.70 · llm_score + 0.30 · stylometric_score
```

The LLM gets the majority vote because it is the stronger, holistic signal. The stylometric heuristics are **noisy on short passages**, so an even 50/50 split let that noise repeatedly cap an otherwise-confident AI verdict below the 0.80 threshold. Demoting them to a 0.30 supporting weight makes them a tie-breaker, not an equal voter.

The combined score maps to three buckets:

| Score range | Verdict |
|---|---|
| ≥ 0.80 | `likely_ai` |
| 0.35 – 0.79 | `uncertain` |
| < 0.35 | `likely_human` |

The `uncertain` band is **intentionally wide**. The system only stamps the high-confidence AI label when the evidence is hard to deny; everything borderline stays attributed to the author. This biases the system toward false *negatives* (missing some AI) over false *positives* (wrongly flagging a human), which is the correct trade-off when the cost of a wrong AI flag is a creator's reputation.

### How I validated it produces meaningful variation

Across the Milestone 4 test batch the confidence scores spread across the full range rather than clustering near 0.5 — confirming the signals actually move the score. Real values pulled from `audit_log.jsonl`:

| Stylometric | LLM | **Confidence** | Verdict |
|---|---|---|---|
| 0.9843 | 0.9 | **0.9253** | likely_ai |
| 0.6123 | 0.9 | **0.8137** | likely_ai |
| 0.7134 | 0.8 | **0.7740** | uncertain |
| 0.8344 | 0.2 | **0.3903** | uncertain |
| 0.3659 | 0.1 | **0.1798** | likely_human |

Note row 4: the heuristics screamed AI (0.8344) but the LLM disagreed strongly (0.2), and the weighted score correctly landed in `uncertain` rather than committing. That's the disagreement-handling working as designed.

### Two example submissions with different confidence

**High-confidence case — `0.9253`, `likely_ai`**
> "It is important to note that leveraging synergies across stakeholders is crucial. Furthermore, organizations must prioritize scalable solutions; moreover, data-driven strategies enhance outcomes. In conclusion, a holistic approach ensures sustainable growth across all key verticals."
- `stylometric_score = 0.9843`, `llm_score = 0.9`
- Both signals strongly agree it's AI. Generic, evenly-hedged prose with heavy complex punctuation and metronomic sentence lengths.

**Lower-confidence case — `0.3903`, `uncertain`**
> "I've been thinking a lot about remote work lately. There are genuine tradeoffs — flexibility and no commute on one side, isolation and blurred work-life boundaries on the other. Studies show productivity varies widely by individual and role type."
- `stylometric_score = 0.8344`, `llm_score = 0.2`
- The signals **disagree**: the structural heuristics flagged uniformity, but the LLM read it as human. The system declines to pick a side and labels it uncertain — exactly the borderline behavior the scoring is meant to produce.

### What I'd change for a real deployment

The 0.70/0.30 weights and the 0.80/0.35 thresholds are hand-tuned on a tiny batch. For production I'd build a labeled validation set, fit the threshold to a target false-positive rate, and **calibrate** the LLM's raw output (it tends to pile up at 0.1 / 0.5 / 0.9 rather than spreading smoothly). I'd also stop treating the API-error fallback of `0.5` as identical to a genuine "mixed" verdict — they should be distinguishable in the log.

---

## Transparency Label — three variants

Each verdict returns a `title` and a plain-language `note`. Exact text as it
displays (from `app.py`):

### High-confidence AI — `likely_ai`

> **Highly Likely AI-Generated**
>
> Our system has detected strong structural and stylistic patterns that match text generated by large language models. To ensure platform transparency, this work has been flagged as AI-generated. Think this is a mistake? We know automated systems aren't perfect. If you are the original creator and wrote this yourself, please click [Appeal Verdict] to have a human teammate review your work.

### High-confidence Human — `likely_human`

> **Verified Human Original**
>
> This content shows a high degree of stylistic variance, vocabulary diversity, and structural patterns characteristic of human writing. This piece is fully attributed to the creator.

### Uncertain — `uncertain`

> **Mixed Styles Detected**
>
> Our system analyzed this text and found a blend of formatting or stylistic traits that make it difficult to definitively determine its origin. Because we prioritize supporting original creators and avoiding false flags, this content remains fully attributed to the author. No action is required, but authors are always welcome to provide a brief description of their creative process if they wish to add context for their readers.

Only the AI variant exposes an appeal path; the other two require no action, keeping the burden off creators the system already trusts.

---

## Rate Limiting

The `/submit` endpoint is rate limited with
[Flask-Limiter](https://flask-limiter.readthedocs.io/).

| Endpoint  | Limit         | Keyed by  |
|-----------|---------------|-----------|
| `/submit` | 10 per minute | client IP |

Tracked per client IP (`get_remote_address`) using in-memory storage
(`storage_uri="memory://"`). A request over the limit returns HTTP
`429 Too Many Requests`.

### Reasoning

- **Why limit `/submit`:** it's the only write- and compute-heavy endpoint. Each call runs stylometric scoring, a Groq API call, and an audit-log append. Unbounded requests mean wasted compute, audit-log flooding, and a path to run up the API bill.
- **Why 10/minute specifically:** a genuine creator submits a handful of pieces at a sitting, never ten per minute sustained. The limit leaves comfortable headroom for real use while stopping scripted bulk submissions cold. It's low enough to matter and high enough that no honest user will hit it - **Why in-memory storage:** zero external dependency for local dev. In production with multiple workers the counter must be shared, so I'd swap `storage_uri` to Redis so the limit is consistent across processes.
- **Why only `/submit`:** `/log` is a cheap read and `/appeal` is naturally gated by ownership checks and far lower volume, so neither carries the same abuse surface.

### Rate-limit test (observed)

```
% for i in $(seq 1 12); do
  curl -s -o /dev/null -w "%{http_code}\n" -X POST http://localhost:5000/submit \
    -H "Content-Type: application/json" \
    -d '{"text": "This is a test submission for rate limit testing purposes only.", "creator_id": "ratelimit-test"}'
done
200
200
200
200
200
200
200
200
200
200
429
429
```

The 11th request in the window returns `429`, confirming the limit fires.

---

## Known Limitations

**The system will reliably misclassify non-native-English (ESL) human writing as
AI.** This is not a "needs more data" problem — it's baked into the signals:

- The stylometric side rewards *uniformity-looks-human* only when sentence lengths vary. ESL writers often lean on grammatically safe, repetitive Subject-Verb-Object structures with a narrower vocabulary, which the sentence-length-variance heuristic reads as the metronomic regularity of synthetic text — pushing `stylometric_score` up.
- The LLM signal was trained on a corpus where "fluent but formulaic" correlates with generated text, so it independently leans the same way.

Because both signals fail in the *same direction* on this input, the 0.70/0.30 weighting doesn't rescue it — there's no disagreement for the scoring to exploit. The result is a false AI flag on genuine human work, and the audit log already contains exactly this case (a creator appealed with "I am a non-native English speaker and my writing style may appear more formal than typical").

A closely related failure is **highly technical or academic prose**, which is uniform and standardized by convention; the same uniformity-equals-AI assumption misfires.

The mitigation in place is the wide `uncertain` band plus the appeal path, but that puts the correction burden on the wronged creator rather than preventing the error.

---

## Spec Reflection

**One way the spec helped:** writing `planning.md` *before* code — the detection signals, the exact label strings, and the data-flow diagrams — meant the build was mostly transcription, not invention. The three label variants in particular were finalized in the spec, so `app.py`'s `LABELS` dict is a direct copy and I never had to design UX text while mid-implementation. The milestone-by-milestone AI plan in the spec also kept each Groq/heuristic piece independently testable.

**One way the implementation diverged:** the spec specified a **55% LLM / 45% stylometric** weighting (and an `uncertain` band reaching up to 0.75–0.80). In testing I found the stylometric heuristics were too noisy on short passages — at 45% weight their noise kept dragging clearly-AI text below the 0.80 threshold. I re-weighted to **70/30** and set the thresholds at 0.80 / 0.35. The spec's intuition (LLM is the stronger signal) was right; the specific numbers needed empirical tuning the planning phase couldn't supply. The internal stylometric sub-weights also changed (TTR demoted to 0.20, variance and punctuation raised to 0.40 each) for the same reason.

---

## AI Usage

**Instance 1 — Stylometric scoring functions.** I directed the AI to implement `compute_stylometric_score` with TTR, sentence-length variance, and punctuation density as sub-scores. It produced a working first version, but with an **inverted-U TTR curve peaking at 0.6** and a **variance divisor of 20**. When I tested on real short passages, every input collapsed into a narrow band — TTR scored everything ~0 and variance scored everything 0.65–0.76, so neither signal discriminated. I **overrode both**: remapped TTR to a monotonic curve (diversity → AI-leaning) and dropped the variance divisor to 12 to match where real short-text standard deviations actually fall. (Both overrides are documented in the `signals.py` comments.)

**Instance 2 — Flask scaffold and confidence combination.** I directed the AI to scaffold the `/submit` and `/appeal` routes and the `compute_confidence` weighted sum, handing it the spec's 55/45 weights and the bucket thresholds. It produced correct, working endpoints. After Milestone 4 testing I **revised the weights to 70/30 and retuned the thresholds** because the spec's split let stylometric noise suppress confident AI verdicts. I also **kept and hardened** the AI's suggestion to fall back to `0.5` on a Groq API failure, rather than letting an exception crash the request — though I flagged in the scoring section that this conflates "API failed" with "genuinely uncertain," which a production version should separate.
