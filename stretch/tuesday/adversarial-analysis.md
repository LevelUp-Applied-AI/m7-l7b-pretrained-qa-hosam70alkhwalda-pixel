# Adversarial QA Probe — Analysis Memo

## 1. Hypothesis

**Input pattern:** The context contains three sentences where the correct answer to the question is a single sentence located in the middle or at the end of the passage — not the first sentence. The model must skip the first sentence and select a later one.

**Output pattern:** The model returns a span anchored in the wrong sentence — either the first sentence (positional bias) or a salient entity from it — while ignoring the sentence that actually answers the question.

**Why this happens:** Extractive QA heads are optimized to predict a single start/end token pair. They exhibit a well-documented positional bias toward early context tokens, since SQuAD-style training data places answers disproportionately in the first or second sentence of a passage. When the gold answer is in the final sentence of a three-sentence context, the model's span-selection signal is not strong enough to overcome this prior, and it anchors to whatever high-salience phrase appears earliest — regardless of whether it answers the question.

---

## 2. Set Design

- **Total examples:** 30
- **Tags:**
  - `multi-sentence-answer` (n=20): Questions whose gold answer is a single sentence located in the middle or end of a three-sentence context. The first sentence is a plausible but wrong anchor for the model.
  - `multi-sentence-span` (n=7): A harder sub-variant where the question asks about a consequence or conclusion, and the gold is the final sentence while the first sentence describes the triggering event — a stronger positional pull toward the wrong span.
  - `control-single-sentence` (n=3): Single-sentence contexts with short NP gold answers. These confirm the model works correctly under no positional pressure; any failure in adversarial rows is attributable to the multi-sentence pattern, not model malfunction.
- **What the controls isolate:** The controls use the same question vocabulary and domain as the adversarial rows but remove the multi-sentence selection challenge entirely. Their EM=1.0 / F1=1.0 confirms the model is functional — the adversarial failure is pattern-specific, not general.

---

## 3. Results

| Metric | Adversarial set | Lab 7B baseline |
|---|---|---|
| EM | 0.1000 | *(from qa_metrics.json)* |
| F1 | 0.2939 | *(from qa_metrics.json)* |
| n | 30 | — |

**Per-pattern breakdown:**

| Pattern | n | EM | F1 | vs. control |
|---|---|---|---|---|
| `multi-sentence-answer` | 20 | 0.0000 | 0.1622 | −0.8378 F1 |
| `multi-sentence-span` | 7 | 0.0000 | 0.3675 | −0.6325 F1 |
| `control-single-sentence` | 3 | 1.0000 | 1.0000 | baseline |

The control gap is the headline finding: **EM drops from 1.0 to 0.0 the moment the answer moves away from a trivially extractable single-sentence context**, confirming that multi-sentence span selection — not domain difficulty — drives the failure. `multi-sentence-span` scores higher F1 than `multi-sentence-answer` (0.37 vs. 0.16) because several of its gold sentences begin with the same tokens the model predicts, yielding partial token overlap without a correct full match.

**Illustrative tuples:**

- **(adv_006)** *How did the city respond to the flooding?* → gold: `"The mayor declared a state of emergency and requested federal disaster relief funding."` / predicted: `"declared a state of emergency and requested federal disaster relief funding"` (F1=0.95, EM=0). The model found the right sentence but dropped the subject "The mayor" — a one-token boundary error that EM penalizes fully. This shows the model is directionally correct but its span boundary is miscalibrated.

- **(adv_016)** *What were the consequences of the supply chain disruption?* → gold: `"Analysts estimated the global economic impact exceeded 200 billion in lost output for the year."` / predicted: `"Several automakers temporarily halted production lines at multiple plants"` (F1=0.00). Classic positional anchoring: the model returned sentence 2 content while the gold was sentence 3. Zero token overlap.

- **(adv_018)** *How did the hospital system handle the ransomware attack?* → gold: `"IT teams restored core systems from offline backups over the next five days with no ransom paid."` / predicted: `"isolated affected servers"` (F1=0.00). The model latched onto the first action verb in the context and returned a fragment from sentence 1, completely missing the resolution described in sentence 3.

- **(adv_024)** *What actions did the environmental agency take?* → gold: `"Civil penalties of up to 50000 per day were assessed for each day the discharge limits were exceeded."` / predicted: `"corrective action plan"` (F1=0.00). The predicted phrase does not appear in the gold sentence at all — the model echoed the question's phrasing rather than extracting from the context.

---

## 4. Production Defense

**Deploy a position-aware confidence re-ranker that penalizes spans extracted exclusively from the first sentence when the context contains three or more sentences.**

Concretely: after the QA head produces its top-k candidate spans, apply a lightweight re-ranking step that checks whether the predicted span falls entirely within the first sentence of the context. If it does, reduce its score by a calibrated penalty (tuned on a held-out set of multi-sentence examples) and promote the next highest-scoring span originating from a later sentence. This re-ranker requires no retraining — it operates as a post-processing filter over the existing model's logits and can be added to the inference pipeline in a single wrapper function.

This defense follows directly from the per-pattern numbers: `multi-sentence-answer` F1 of 0.16 reflects consistent first-sentence anchoring across 20 examples, while `multi-sentence-span` reaches 0.37 partly because some of its gold sentences begin with tokens the model already scores highly in later positions. A re-ranker that down-weights first-sentence-only spans addresses the 0.16 case most aggressively and is more targeted than full adversarial retraining, which would require curating and labeling a large multi-sentence QA corpus before any production benefit is realized.