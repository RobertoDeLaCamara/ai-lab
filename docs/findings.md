# Findings

What the lab has found so far: one line per finding, grouped by phase, with a link to the lesson
that explains it. A finding that was corrected by a later run is shown under the correction, and
one whose cause a later experiment found says which.

_Generated from the curriculum ontology
([`curated.ttl`](../experiments/04-curriculum-ontology/curated.ttl)) by `scripts/findings_page.py`.
Do not edit by hand: change `curated.ttl` and run the script._

## Phase 0 · Set up the lab

| Experiment | Finding |
|---|---|
| [01-reproducibility](../experiments/01-reproducibility/README.md) | Input normalization explains 0.93 pp; most of the rest is the choice of seed<br>_Corrects: Input normalization may explain the 2.2 pp gap with hello-lab_ |
|  | On the CPU, the number of threads changes the result |
|  | Repeated, cuDNN non-determinism moves accuracy by 0.100 pp on average<br>_Corrects: cuDNN non-determinism moves accuracy by 0.044 pp on average_ |
|  | cudnn.benchmark costs about 4.6 s, practically all in the first epoch |
| [02-mixed-precision](../experiments/02-mixed-precision/README.md) | Autocast does not speed up the small CNN |
|  | bf16 trains ResNet-18 1.8 times faster with 37 % less memory |

## Phase 1 · LLMs from the inside

| Experiment | Finding |
|---|---|
| [06-tokenizer](../experiments/06-tokenizer/README.md) | Without splitting into words, BPE memorizes whole phrases of its training text |
| [08-embeddings](../experiments/08-embeddings/README.md) | A small language model reaches a good loss while its embeddings stay close to their random start<br>_Explained by: With embeddings shared with the output, initializing them with standard deviation 1 instead of 0.02 costs 0.7 of loss and leaves the embeddings without meaning ([09-nanogpt-scaling](../experiments/09-nanogpt-scaling/README.md))_ |
| [07-attention-from-scratch](../experiments/07-attention-from-scratch/README.md) | Without the causal mask, the model learns to copy the next token |
| [09-nanogpt-scaling](../experiments/09-nanogpt-scaling/README.md) | With embeddings shared with the output, initializing them with standard deviation 1 instead of 0.02 costs 0.7 of loss and leaves the embeddings without meaning |

## Phase 8 · Ontologies and knowledge graphs

| Experiment | Finding |
|---|---|
| [04-curriculum-ontology](../experiments/04-curriculum-ontology/README.md) | The curriculum data showed two ordering faults in the roadmap |
| [05-ontology-reasoning](../experiments/05-ontology-reasoning/README.md) | OWL infers missing data instead of reporting it |
