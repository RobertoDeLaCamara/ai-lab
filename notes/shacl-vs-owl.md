# When to use SHACL and when to use OWL

> From experiments [04](../experiments/04-curriculum-ontology/README.md) and
> [05](../experiments/05-ontology-reasoning/README.md) · 2026-12-29

**SHACL checks whether the data is complete and correct. OWL infers new facts from it.**

## When a value is missing
One planted error was a finished experiment that did not say whether it had a result. SHACL reported it. OWL,
given the rule "a finished experiment has a result", made the result up. Without that rule it said nothing.

## Which one to use
- **SHACL** to validate data.
- **OWL** to infer types and relations.

## Using both
Validate twice: before inference to find gaps, and after it to check types.

Order matters. On the nine planted errors, SHACL found all nine before inference and eight after OWL inference
with the extra axioms: the missing result had been filled in.

## Applied to a real project
For a knowledge graph of my home lab, with machines, services and dependencies:
- I would validate with SHACL that every service has a machine.
- I would not infer anything: queries are enough.
