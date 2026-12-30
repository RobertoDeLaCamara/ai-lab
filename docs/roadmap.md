# Roadmap

Each phase is a set of experiments in `experiments/NN-name/`, created with `scripts/new-experiment`.
Tick a box when the experiment README has a filled-in *Result*, *What surprised me* and, from experiment 10 on,
*Build on it*.

**Scope rule for every phase:** general AI/ML only (no cybersecurity, no network traffic).
Use only public datasets. Prefer public datasets with a clear licence (Hugging Face, torchvision, UCI, OpenML).

Hardware used for the results: one RTX 5060 Ti 16 GB. Most early phases also run on CPU or a free
Colab/Kaggle GPU, only slower.

## Recommended path
Phase numbers are labels, not the order. Work through the core in this order:
1. **Phase 1**, and in parallel the first two experiments of **phase 8** (no GPU and no LLM background needed).
2. **Phase 4:** RAG and agents.
3. **Phase 8**, the rest: ontologies with LLMs, GraphRAG.
4. **Phase 6:** models with honest uncertainty.
5. **Phase 2:** fine-tuning, once there is a way to measure whether it helps.

Experiments marked _(optional)_, and all of phases 3, 5 and 7, are for curiosity: skip them freely.

Close each phase with a review in `notes/phase-N-review.md`, in three parts:
1. **Decision:** one decision applied to a real project.
2. **Questions:** what to ask a team or vendor that proposes this technology.
3. **What to build:** with what the phase taught, is there software worth building that would be
   useful in my own setup or to others, and worth sharing on GitHub? Start from the *Build on it* sections
   of its experiments, keep at most one idea, and record it in `notes/build-ideas.md` as build, park or
   drop. What gets built lives in its own repository, outside the lab.

## Phase 0 · Set up the lab
Goal: a reproducible chain from code to tracked result.
- [x] 00-hello-lab: tiny CNN on FashionMNIST on the GPU, logged in MLflow (params, metrics, model, `nvidia-smi`)
- [x] 01-reproducibility: same seed twice → same metrics; measure the non-determinism of cuDNN
- [x] 02-mixed-precision: fp32 vs bf16/fp16 autocast, speed and accuracy on the 5060 Ti
- [ ] 03-papers-workflow: one week of `papers/inbox` triaged into `papers/queue.md`

_Phase review:_ `notes/phase-0-review.md` · pending

## Phase 1 · LLMs from the inside
Goal: understand every block of a decoder-only transformer by building and probing it.
- [x] 06-tokenizer: train a BPE tokenizer on TinyStories, inspect merges
- [x] 08-embeddings: word2vec vs learned embeddings, visualize with PCA and t-SNE
- [x] 07-attention-from-scratch: causal self-attention, compare with `scaled_dot_product_attention`
- [x] 09-nanogpt-scaling: nanoGPT-size model on TinyStories, loss curve vs parameters (mini scaling law)
- [ ] KV cache: implement it, measure latency per token with and without
- [ ] Rust tokenizer: the BPE of 06-tokenizer in Rust, called from Python (PyO3); same merges and tokens, encoding speed vs Python
- [ ] Rust inference: the GPT of 09-nanogpt-scaling in Rust with candle; logits within tolerance of PyTorch, tokens per second with and without KV cache
- [ ] LLM evaluation: perplexity, BLEU, ROUGE on the nanoGPT model; discuss when each metric lies
- [ ] Quantization: int8/4-bit a small open model, perplexity vs memory
- [ ] C++ quantization: the same model through llama.cpp/ggml; read the GGUF block formats, perplexity and speed vs the PyTorch path
- [ ] Serving cost: latency and throughput of a local model vs concurrent requests and quantization
- [ ] Go serving: a Go server with batching in front of the model; latency and throughput vs FastAPI under concurrent requests

_Phase review:_ `notes/phase-1-review.md` · pending

## Phase 2 · Fine-tuning and PEFT
Goal: adapt pre-trained models efficiently before using them as components.
- [ ] Full fine-tune vs freeze-and-head on a small classification task _(optional)_
- [ ] LoRA on a 1–3 B model: rank vs performance, memory footprint
- [ ] QLoRA: 4-bit base + LoRA adapters, compare with full-precision LoRA
- [ ] Prompt tuning / prefix tuning: soft prompts on a frozen model _(optional)_

_Phase review:_ `notes/phase-2-review.md` · pending

## Phase 3 · Interpretability
_Optional phase._ Goal: look inside trained models instead of treating them as black boxes.
- [ ] Linear probes on the Phase 1 model's residual stream
- [ ] Attention pattern analysis: induction heads in the small GPT
- [ ] Sparse autoencoder on one layer's activations, inspect features
- [ ] Activation patching on a toy task (indirect object identification-style)

_Phase review:_ `notes/phase-3-review.md` · pending

## Phase 4 · Agents
Goal: build retrieval and agents from primitives before using frameworks, and measure both.
- [ ] RAG baseline and its evaluation: retrieval metrics and answer quality on a fixed question set
- [ ] Tool-calling loop by hand against a local model (gemma4:12b via Ollama)
- [ ] ReAct vs plan-and-execute on a fixed task set, success rate and cost _(optional)_
- [ ] Memory: short-term buffer vs retrieval memory _(optional)_
- [ ] Evaluating agents: a small harness with deterministic checks

_Phase review:_ `notes/phase-4-review.md` · pending

## Phase 5 · New architectures
_Optional phase._ Goal: compare alternatives to the vanilla transformer on equal budgets.
- [ ] State space model (Mamba-style) vs transformer on long-sequence copy
- [ ] Linear attention variant, memory and speed vs sequence length
- [ ] Modern Hopfield layer as associative memory
- [ ] Mixture of experts: routing collapse and load balancing

_Phase review:_ `notes/phase-5-review.md` · pending

## Phase 6 · Modern classical ML
Goal: strong baselines on tabular data and time series, with honest uncertainty.
- [ ] Gradient boosting (LightGBM/XGBoost/CatBoost) vs TabPFN on OpenML tabular sets
- [ ] Conformal prediction: calibrated intervals on a regression task
- [ ] Time series forecasting: classical and boosting models vs a naive baseline, with rolling evaluation
- [ ] Drift and calibration: detect when a deployed model stops being reliable
- [ ] Gaussian processes for small-data regression _(optional)_
- [ ] Causal inference basics: DoWhy on a public observational dataset _(optional)_
- [ ] Tabular showdown: gradient boosting vs fine-tuned LLM on the same classification task — when does the LLM win? _(optional)_

_Phase review:_ `notes/phase-6-review.md` · pending

## Phase 7 · World models
_Optional phase._ Goal: models that learn environment dynamics and plan with them.
- [ ] VAE + RNN world model on a Gymnasium environment (CarRacing or similar)
- [ ] Latent dynamics model and planning (Dreamer-lite)
- [ ] JEPA-style predictive representation on images
- [ ] Video prediction on Moving MNIST

_Phase review:_ `notes/phase-7-review.md` · pending

## Phase 8 · Ontologies and knowledge graphs
Goal: structured knowledge with and without LLMs.
- [x] 04-curriculum-ontology: small ontology (OWL/RDF) of this lab's curriculum: write the questions first, answer them with SPARQL,
      validate the data with SHACL
- [x] 05-ontology-reasoning: what RDFS/OWL inference adds over the same data as a plain graph
- [ ] LLM-based entity and relation extraction into a graph, measured against a gold set: no ontology vs term
      names vs full ontology
- [ ] GraphRAG vs plain RAG on the same question set (reuse the one from phase 4)
- [ ] Knowledge graph embeddings (TransE/RotatE) on FB15k-237 _(optional)_

_Phase review:_ `notes/phase-8-review.md` · pending
