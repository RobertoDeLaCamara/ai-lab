# 05 · ontology-reasoning

> Phase: 8 · Status: done · Date: 2026-12-29

## Objective
Which new answers does inference give over the data of experiment 04, at what cost, and which of them could
plain SPARQL already give? Measure: the answers to the same queries, and the number of triples, under three
regimes.

| Regime | What it adds |
|---|---|
| None | The graph as `build.py` of experiment 04 makes it |
| RDFS | Types from `rdfs:domain` and `rdfs:range`, and class and property hierarchies |
| OWL RL | The part of OWL 2 that rules can compute: transitive and inverse properties, disjoint classes |

## Prerequisites
- [04 · curriculum-ontology](../04-curriculum-ontology/README.md): the data, the queries and the SHACL shapes.
- [RDF 1.1 Semantics](https://www.w3.org/TR/rdf11-mt/): section 9, the RDFS entailment patterns.
- [OWL 2 Profiles](https://www.w3.org/TR/owl2-profiles/): section 4, OWL 2 RL.
- Open-world assumption: what is not written is unknown, not false.
- Hardware: CPU only.
- Data: the graph of experiment 04, read from there and not copied, plus synthetic graphs for R7.

## Questions
Agreed on 2026-12-29, before writing any code.

| # | Question | Measured with |
|---|---|---|
| R1 | Does any answer to Q1 to Q6 or Q9 change with inference? | Same queries, three regimes |
| R2 | How many new triples appear, and how many are useful rather than trivial? | Count by kind |
| R3 | If `buildsOn` is declared transitive, can the queries drop `*` and `+`? | Same answers with simpler queries |
| R4 | If the hand-written types are deleted, does inference recover them? | Recovered, missing and wrong types |
| R5 | Given a wrong fact, does inference detect it or accept it? | The 9 planted errors of 04: SHACL vs OWL RL |
| R6 | Can OWL alone derive "what can I start today" (Q3)? | Try it and explain the outcome |
| R7 | What does inference cost as the data grows? | Time and triples on synthetic graphs |

A quick probe came before the questions, so these results were already known:
- R1: Q2 and the first three rows of Q5 did not change. The other answers were not compared.
- R2: 565 triples became 1164 with RDFS and 1263 with OWL RL.
- R5: with a paper that `supports` a concept, RDFS infers that the concept is also an experiment. OWL RL reports
  it only if the two classes are declared disjoint.
- R5: the valid data stopped passing SHACL after RDFS inference. Cause unknown then; see *A defect in owlrl*.

## Predictions
Written on 2026-12-29, before running R1 and R5:
- **R1:** no answer changes, with RDFS or with OWL RL.
- **R5:** OWL RL detects 2 of the 9 planted errors.

## Setup
```bash
uv run --no-sync python -W ignore experiments/05-ontology-reasoning/reason.py             # everything, about 25 s
uv run --no-sync python -W ignore experiments/05-ontology-reasoning/reason.py --only r5   # one question
```

| File | Content |
|---|---|
| `axioms.ttl` | What the "OWL RL + axioms" regime adds to the schema of experiment 04 |
| `reason.py` | Inference and the seven questions |

"OWL RL" uses the schema as it was. "OWL RL + axioms" also declares `buildsOn` transitive and irreflexive, the
classes disjoint, and the rest of `axioms.ttl`.

## Result
Run on 2026-12-29 with owlrl 7.6.2 and rdflib 7.6.0, before this experiment was marked as done. The counts in
R2 and R4 depend on the data of experiment 04 and change as the curriculum grows.

**With the schema as it was, inference added nothing useful. It paid off only after adding axioms, and what it
gave then (`needs`, covered concepts) SPARQL already computed with property paths.**

| # | Result |
|---|---|
| R1 | **No answer changes** in any regime, once a defect of the library is corrected (below) |
| R2 | RDFS adds 419 triples and OWL RL 698: none says anything new about the curriculum. With axioms, 102 of 941 do |
| R3 | **Yes:** Q2, Q3, Q5 and Q9 give the same answers with `:needs` instead of a path with `*` and `+` |
| R4 | **All 98 types recovered**, none missing or wrong, from `domain` and `range` alone |
| R5 | SHACL detects 9 of 9. OWL RL detects 0 with the schema as it was and **3 with axioms** (5 in theory) |
| R6 | **Not alone.** OWL derives what is needed and what is covered; "nothing is missing" needs `NOT EXISTS` |
| R7 | With axioms, 0.5 s for 30 concepts and 5.6 s for 480 (one run each). Q3 does not get faster |

### R5: the planted errors, one by one

| Error | SHACL | OWL RL + axioms |
|---|---|---|
| Loop of three prerequisites | detected | detected |
| Concept that needs itself | detected | detected |
| Paper that supports a concept | detected | detected, by the disjoint classes |
| Done, but the result is empty | detected | only in theory: owlrl skips the rule |
| `done` is the text "no" | detected | only in theory: owlrl skips the rule |
| Done, and nothing says whether there is a result | detected | **accepted: it infers that there is a result** |
| Requires a concept that does not exist | detected | **accepted: it infers that the typo is a concept** |
| Concept that no experiment covers | detected | accepted |
| Finding that no experiment produced | detected | accepted |

The last four are missing data. For OWL, what is not written is unknown, so nothing is wrong. SHACL asks whether
the data is complete; OWL asks what follows from it.

### R5: SHACL before and after inference
Errors detected by SHACL, out of 9, when it runs on the graph after each kind of inference:

| Data | No inference | After RDFS | After OWL RL | After OWL RL + axioms |
|---|---|---|---|---|
| With its types | 9 | 9 | 9 | **8** |
| Types deleted | **0** | 9 | 9 | 8 |

- The error lost with the axioms is the missing result: OWL has filled it in, so there is no gap to report.
- Without types SHACL checks nothing, because its shapes look for typed nodes. RDFS recovers them and hides no error.

### R6: why Q3 is out of reach
Adding one fact ("Tokenizer requires attention") *removes* Tokenizer from the answer. Inference only ever adds
facts, so no set of axioms can behave like that. The mixed version works: OWL derives `needs` and
`CoveredConcept`, a query with `NOT EXISTS` does the rest, and the answer is the same as Q3.

### A defect in owlrl
As shipped, its RDFS inference repeated rows in Q1, Q3, Q4 and Q5, and made the valid data fail SHACL (180
violations). It compares literals as Python values, so `true` equals `1` and `"KV cache"` equals `"KV cache"@en`,
which RDF says are different. `reason.py` corrects the comparison; the results above use the corrected version.

### Limits
- One small ontology, and one library. A complete OWL reasoner (HermiT, Pellet) was not tried.
- "In theory" comes from reading the OWL RL rules and checking the inferred graph by hand-written code, not from
  another reasoner.

### Predictions
- **R1, no change:** right, with the defect corrected.
- **R5, 2 of 9:** close; it was 3.

## What surprised me
**OWL inferred a result that did not exist.** One planted error is a finished experiment that does not say whether
it has a result. SHACL reports it. OWL RL has the same rule as an axiom, "a finished experiment has a result", and
reads it the other way round: the experiment is finished, so it has a result, and it adds that fact to the graph.
The same sentence is a check for one and a source of new facts for the other.

## Proposed exercise
1. **Which axioms earn their place?** Remove the axioms of `axioms.ttl` one by one. Predict which answer or
   detection each one supports, then check.
2. **Does a complete reasoner detect the two skipped errors?** Run HermiT or Pellet on those two graphs. Remove
   the irreflexive axiom first: OWL 2 DL does not allow it on a transitive property.
