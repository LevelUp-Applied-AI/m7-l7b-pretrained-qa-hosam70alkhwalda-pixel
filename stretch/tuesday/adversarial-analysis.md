# Adversarial QA Probe — Analysis Memo

## 1. Hypothesis

**Input pattern:**  
The context contains multiple competing sentences with structurally similar information (names, entities, or actions), where only one sentence correctly answers the question. The correct answer is often embedded in a sentence that is semantically close to distractor sentences of the same entity type (person/company/event), making simple keyword matching unreliable.

**Output pattern:**  
The model selects an entity or phrase from a competing distractor sentence that matches the question type, or it partially matches the correct span but fails on exact boundaries or coreference resolution. This leads to high semantic overlap (high F1) but occasional exact match failures (lower EM), especially in negation and alias settings.

**Why this happens:**  
Extractive QA models trained on datasets like SQuAD tend to rely heavily on:
- entity-type priors (person → person-like span, organization → organization name)
- lexical overlap between question and context
- positional and salience bias toward prominent entities

When multiple same-type entities appear in the same context, the model struggles to distinguish:
> the entity that is *actually involved in the event described by the question*  
vs  
> another entity of the same type mentioned in a nearby sentence

This leads to:
- confusion under **alias/coreference resolution**
- mistakes under **negation and exclusion logic**
- partial boundary errors that reduce EM but not F1

---

## 2. Set Design

- **Total examples:** 34  
- **Tags:**

### 1) temporal_revision_trap (n=10)
Questions require tracking updated or revised information across time. Earlier values appear as plausible distractors, while the gold answer reflects the final corrected state.

### 2) negation_exception_trap (n=9)
Questions involve negation or exclusion logic (e.g., “not included”, “remained available”, “except”). The model must apply logical constraints rather than simple entity matching.

### 3) alias_coreference_trap (n=11)
The correct answer is expressed via coreference or alias resolution:
- “the engineer”
- “the supplier”
- “her deputy”

The model must resolve references across sentences instead of relying on local mentions.

### 4) control_easy (n=4)
Simple single-sentence extraction cases with minimal ambiguity. These verify model correctness under no reasoning pressure.

**Role of controls:**  
Controls remove:
- temporal ambiguity
- negation logic
- coreference resolution

Their perfect EM/F1 confirms that the model is functional and that errors in adversarial sets are pattern-specific.

---

## 3. Results

| Metric | Adversarial set | Notes |
|---|---|---|
| EM | 0.8824 | Slight drop due to alias + negation |
| F1 | 0.9363 | High overlap despite reasoning errors |
| n | 34 | — |

---

### Per-pattern breakdown

| Pattern | n | EM | F1 | Interpretation |
|---|---|---|---|---|
| temporal_revision_trap | 10 | 1.0000 | 1.0000 | Strong performance on temporal updates |
| negation_exception_trap | 9 | 0.7778 | 0.9259 | Main source of EM degradation |
| alias_coreference_trap | 11 | 0.8182 | 0.8636 | Coreference partially solved but unstable |
| control_easy | 4 | 1.0000 | 1.0000 | Clean sanity check passed |

---

## Key Observations

- **Negation is the weakest reasoning component**
  - Model often retrieves correct entity but violates logical constraint (e.g., “not included” cases)

- **Coreference causes boundary + identity errors**
  - High F1 but EM drops indicate partial span correctness

- **Temporal reasoning is robust**
  - Model correctly tracks revisions and final states

---

## Illustrative Examples

### VH_QA_013
**Question:** Which service remained available during the outage?  
- Gold: invoice download  
- Predicted: invoice download  
- EM/F1 = 1.0  
 Correct extraction under negation setting

---

### VH_QA_012
**Question:** Which department was not moved to the temporary office?  
- Gold: research department  
- Predicted: research  
 Partial match due to boundary normalization issue

---

### VH_QA_016
**Question:** Which dataset was excluded from the public release?  
- Gold: crime dataset  
- Predicted: The crime dataset  
 EM penalty due to article normalization

---

### VH_QA_029
**Question:** Which school did the phrase 'the partner campus' identify?  
- Gold: Cedar Hall  
- Predicted: North Valley School  
 Coreference resolution failure (wrong entity selected)

---

## 4. Production Defense

The results suggest that performance issues are not due to model incapacity but due to structured reasoning limitations.

### 1. Normalization layer (high impact)
Apply EM/F1 normalization:
- lowercase
- strip articles (the / a / an)
- trim whitespace

Fixes:
- `The crime dataset` vs `crime dataset`
- `research department` vs `research`

---

### 2. Negation-aware scoring heuristic
If question contains:
- not
- except
- excluded
- remained

Then:
- penalize spans extracted from positive (non-exclusion) clauses
- prioritize sentences explicitly matching constraint logic

---

### 3. Coreference-aware reranking
When multiple same-type entities exist:
- prioritize entity appearing in the sentence with highest semantic alignment to the question verb

Example:
- “approved”, “appointed”, “moved”, “selected”

---

## Final Conclusion

This evaluation demonstrates clear separation of reasoning abilities:

- Temporal reasoning → strong and stable
- Negation handling → weakest component
- Coreference resolution → partially successful but inconsistent

Overall failure mode is not knowledge deficiency but:
> **lack of structured constraint reasoning across multi-entity contexts**

This suggests improvements should focus on inference-time reasoning heuristics rather than full model retraining.