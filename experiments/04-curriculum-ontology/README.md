# 04 · curriculum-ontology

> Phase: 8 · Status: done · Date: 2026-12-29

## Objective
Can a small ontology of this lab's own curriculum answer a fixed list of questions, written **before**
modelling? Measure: questions answered correctly with SPARQL, and errors planted in the data that SHACL
detects.

## Prerequisites
- [RDF 1.1 Primer](https://www.w3.org/TR/rdf11-primer/): triples, IRIs, Turtle.
- [SPARQL 1.1 Query Language](https://www.w3.org/TR/sparql11-query/): sections 1 to 5, and property paths (9).
- [SHACL](https://www.w3.org/TR/shacl/): sections 1 and 2.
- [Ontology Development 101](https://protege.stanford.edu/publications/ontology_development/ontology101.pdf):
  the method followed here, questions first.
- Hardware: CPU only.
- Data: this repo (`docs/roadmap.md`, `papers/queue.md`, experiment READMEs).

## Competency questions
Agreed on 2026-12-29, before any modelling. The ontology contains what these need, and nothing else.

| # | Question | Data | Checked with |
|---|---|---|---|
| Q1 | Which core experiments are pending, in the recommended order? | roadmap | SPARQL |
| Q2 | Which concepts do I need before "GraphRAG vs plain RAG" that no finished experiment covers? | by hand | SPARQL, property path |
| Q3 | Which experiments can I start today, with every prerequisite done? | roadmap, by hand | SPARQL |
| Q4 | Which queued papers support an experiment, and which support none? | queue, by hand | SPARQL |
| Q5 | Which concept unlocks the most pending experiments? | by hand | SPARQL, aggregate |
| Q6 | Which findings correct an earlier finding? | READMEs, by hand | SPARQL |
| Q7 | Is any experiment marked as done without a result? | READMEs | SHACL |
| Q8 | Does any chain of prerequisites form a loop? | by hand | SHACL |
| Q9 | Does the recommended path put an experiment before something it needs? | roadmap, by hand | SPARQL |

Q9 was added after the first version, when an extra query found two such cases.

## Model

```mermaid
graph LR
  Experiment -->|inPhase| Phase
  Experiment -->|"requires (only this experiment)"| Concept
  Experiment -->|covers| Concept
  Concept -->|buildsOn| Concept
  Paper -->|supports| Experiment
  Experiment -->|produced| Finding
  Finding -->|corrects| Finding
  Finding -->|explainedBy| Finding
```

Decisions:
- **A concept is covered when a finished experiment covers it.** Understanding is not declared by hand.
- **Prerequisites belong to concepts** (`buildsOn`). An experiment needs whatever its concepts build on;
  `requires` is only for extra needs, such as perplexity to measure quantization.
- **`explains` was dropped** from the first sketch: no question needs it. It came back on 2026-12-30 as
  `explainedBy`, between findings, when the findings page needed it: experiment 09 found the cause of a
  finding of 08. Unlike `corrects`, the explained finding still holds as it was measured.
- **Nothing is written twice.** `build.py` extracts status, phase, order, results and papers from the repo.
  `curated.ttl` has only what the repo does not say, and the build fails if the two stop matching.

| File | Content |
|---|---|
| `ontology.ttl` | Classes and properties |
| `curated.ttl` | Concepts, prerequisites, findings and links, by hand |
| `shapes.ttl` | SHACL rules (Q7, Q8 and data types) |
| `queries/` | One SPARQL query per question (Q1 to Q6, Q9) |
| `build.py` | Extracts, joins, validates and answers |

## Setup
```bash
uv run --no-sync python experiments/04-curriculum-ontology/build.py                 # everything
uv run --no-sync python experiments/04-curriculum-ontology/build.py --question q2   # one question
```

## Result
Run on 2026-12-29. **Yes: a small ontology answers the nine questions**, seven with SPARQL and two with SHACL.

- The real data passes SHACL.
- The 7 SPARQL questions give the answers written by hand for a small test graph (7 of 7). On the real data, whether the
  answers are right depends on the prerequisites in `curated.ttl`.
- SHACL detects the 9 errors planted in the tests, each for the intended reason.

The six most doubtful prerequisites were reviewed on 2026-12-29. Two stayed as they were (KV cache builds on
attention, text embeddings build on tokenization) and four changed:

| Before | After | Why |
|---|---|---|
| Retrieval builds on text embeddings | Only the RAG experiment requires them | BM25 retrieves without embeddings |
| Serving cost builds on quantization | Only the serving cost experiment requires it | The experiment compares it; the concept does not need it |
| Transformer did not build on text embeddings | It does | They are its first layer |
| Calibration and drift builds on conformal prediction | It does not | Related, but calibration stands on its own |

The first two are the same mistake: a need of one experiment written as a need of the concept.

Effect of the review on the answers: Q2 no longer lists text embeddings and tokenization, Q3 adds "Drift and calibration",
and in Q5 self-attention and tokenization tie at 7 experiments, with text embeddings up from 2 to 6. Q2 lists
concepts only: the RAG experiment, which covers retrieval, still requires text embeddings.

The other prerequisites were not reviewed one by one, so the answers are only as good as that data.

Two inconsistencies in the roadmap came out of the data. Both were fixed on 2026-12-29, and a test now
fails if Q9 finds another one:
1. **RAG needs text embeddings, but the only experiment that covers them was optional.** It is now core.
2. **Quantization came before LLM evaluation, but it needs perplexity**, which is covered there. Now
   they are swapped.

## What surprised me
**The data exposed two faults in the roadmap.** The ontology was built to answer questions about the plan, and it
ended up correcting the plan. Each line of the roadmap looked reasonable on its own; the faults only showed when
the order and the prerequisites were in the same graph. SHACL did not report them, because the data was valid: it
took a query (now Q9).

## Proposed exercise
1. **Which experiments, not concepts, come before GraphRAG?** Q2 leaves out text embeddings, although the RAG
   experiment requires them. Write a query that follows both `requires` and the experiments that cover each
   concept, and compare the two lists.
2. **Do text embeddings need tokenization?** word2vec works with whole words. Predict which answers change if that
   `buildsOn` is removed, then remove it and check.
