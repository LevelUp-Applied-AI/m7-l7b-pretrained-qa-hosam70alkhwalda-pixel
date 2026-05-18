# QA Evaluation Report — Module 7 Week B

## Dataset Description

The evaluation set contains 1,000 extractive QA examples drawn from the CNN
tech and entertainment news slice of the `glnmario/news-qa-summarization`
dataset. Every gold answer is a literal substring of its associated context
paragraph, making this a purely extractive span-selection task with no
unanswerable questions.

---

## Model

**Name:** `distilbert-base-cased-distilled-squad`  
**Hub URL:** <https://huggingface.co/distilbert-base-cased-distilled-squad>

DistilBERT fine-tuned on SQuAD v1.1 via knowledge distillation from
`bert-large-uncased-whole-word-masking-finetuned-squad`. It is a 6-layer,
66 M-parameter extractive QA model that predicts a contiguous answer span
within the supplied context.

---

## Aggregate Metrics

| Metric           | Score    |
|------------------|----------|
| Exact Match (EM) | **0.34** |
| Token-F1         | **0.46** |

*(n = 1,000)*

The 12-point gap between EM (0.34) and token-F1 (0.46) is the signature of
a model that locates the correct answer region but consistently mis-places
its exact boundaries. EM awards zero credit for any deviation — even a
single extra preposition or a missing trailing period — while token-F1 gives
partial credit for the overlapping tokens. A gap of this magnitude confirms
that the dominant failure mode is boundary error, not wholesale retrieval
of a wrong passage region.

---

## Failure-Mode Taxonomy

Identified by sorting `qa_predictions.csv` by `f1` ascending and inspecting
the lowest-scoring examples. Three structurally distinct categories emerged.

---

### 1. Span-Boundary Overshoot or Undershoot

**Description:** The model identifies the correct answer phrase but its
predicted span either extends into surrounding words (overshoot) or drops a
lead preposition or verb (undershoot). Token overlap is high — F1 typically
0.75–0.90 — but EM is 0 because even one extra or missing token breaks the
exact match. This is the highest-frequency failure mode and the primary
driver of the EM/F1 gap.

**Illustrative example:**

| Field              | Value |
|--------------------|-------|
| `qid`              | `NEWS_0649_Q4` |
| `question`         | *When is the Supreme Court expected to rule?* |
| `gold_answer`      | `in a couple of months.` |
| `predicted_answer` | `a couple of months` |
| `f1`               | 0.86 |

The model drops the lead preposition "in" and the trailing period. Both
strings describe the same information, but the span boundary is off by one
token on each side, so EM scores 0. The same pattern recurs in
`NEWS_0372_Q3` (*make repairs.* vs. *to make repairs*, F1 = 0.80) and
`NEWS_0803_Q4` (*"to regain control of"* vs. *to regain control of his
life*, F1 = 0.80).

---

### 2. Numeric Quantity Without Qualifying Unit

**Description:** When the answer is a number, the model frequently
mismatches the unit or compound modifier. For bare-numeral gold answers the
model extends the span to capture the unit word from the context (e.g., adds
"percent"); for compound-noun gold answers such as "34-year-old" or
"two-level" it strips the qualifier and returns only "34" or "two". F1 is
0.50–0.67 when a unit token survives in the overlap, and collapses to 0.0
when the predicted token set is fully disjoint from the gold set. This is
structurally different from Mode 1: the error is not a boundary shift on a
phrase but a unit-word inclusion decision on a numeric span.

**Illustrative example:**

| Field              | Value |
|--------------------|-------|
| `qid`              | `NEWS_0774_Q3` |
| `question`         | *What percent of mobile games are Tetris?* |
| `gold_answer`      | `10` |
| `predicted_answer` | `10 percent` |
| `f1`               | 0.67 |

The gold annotation stores only the bare numeral. The model, conditioned on
the word "percent" in the question, extends the span to include the unit word
from the context, yielding a one-token overshoot. The same pattern appears
in `NEWS_0481_Q3` (*34-year-old* vs. *34*, F1 = 0.0) and `NEWS_0693_Q1`
(*20-year-old* vs. *20*, F1 = 0.0), where the model strips compound
modifiers from age expressions.

---

### 3. Distractor Entity Selection

**Description:** The context contains multiple named entities of the same
semantic type (person names, organisations, descriptive labels). The model
selects a distractor entity — one that shares lexical features with the
question but is factually incorrect — rather than the gold answer. F1 is 0.0
because predicted and gold token sets are fully disjoint. This mode is
categorically different from Modes 1 and 2: the model is not misaligning a
correct span; it is extracting a span from the wrong location in the passage
entirely.

**Illustrative example:**

| Field              | Value |
|--------------------|-------|
| `qid`              | `NEWS_0916_Q3` |
| `question`         | *What did the Los Angeles Times music critic call Dudamel?* |
| `gold_answer`      | `a phenomenon` |
| `predicted_answer` | `Mark Swed` |
| `f1`               | 0.00 |

The context names the critic (Mark Swed) immediately before his quoted
description. The model selects the person-name entity because "Los Angeles
Times music critic" in the question is an attributive phrase that directly
precedes that name in the context. The gold answer is the critic's
opinion-word, which appears further along in the same sentence. The same
pattern appears in `NEWS_0221_Q5` (*Jade Goody* vs. *Tweed*, F1 = 0.0),
where the model returns the groom's name rather than the celebrity subject
named in the question.

---

## Domain Judgment

**Selected domain:** Legal contract review (clause extraction for enterprise
contract-management software).

I would **not** ship this model for that domain. The primary concern is
**faithfulness at the boundary level**: legal meaning is highly sensitive to
exact wording, so the span-boundary overshoot and undershoot errors
documented above would routinely produce subtly wrong clause extractions —
for example, returning "a couple of months" instead of "in a couple of
months" changes the temporal framing of an obligation. The distractor-entity
failure mode would worsen substantially in contracts, where multiple party
names, dollar figures, and dates co-occur within a single clause and the
model would need to disambiguate them purely from the question wording.
Finally, `distilbert-base-cased-distilled-squad` has no **no-answer
abstention** support: it always returns a span, even when the relevant
information is not present in the supplied window, which is an unacceptable
behaviour in a legal setting where a silent wrong answer is more harmful than
an explicit "not found" response.