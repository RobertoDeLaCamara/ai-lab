# Roadmap

Each phase is a set of experiments in `experiments/NN-name/`, created with `scripts/new-experiment`.
Tick a box when the experiment README has a filled-in *Result* and *What surprised me*.

**Scope rule for every phase:** general AI/ML only (no cybersecurity, no network traffic).
Use only public datasets. Prefer public datasets with a clear licence (Hugging Face, torchvision, UCI, OpenML).

Hardware used for the results: one RTX 5060 Ti 16 GB. Most early phases also run on CPU or a free
Colab/Kaggle GPU, only slower.

## Phase 0 · Set up the lab
Goal: a reproducible chain from code to tracked result.
- [x] 00-hello-lab: tiny CNN on FashionMNIST on the GPU, logged in MLflow (params, metrics, model, `nvidia-smi`)
- [x] 01-reproducibility: same seed twice → same metrics; measure the non-determinism of cuDNN
- [ ] 02-mixed-precision: fp32 vs bf16/fp16 autocast, speed and accuracy on the 5060 Ti
- [ ] 03-papers-workflow: one week of `papers/inbox` triaged into `papers/queue.md`

## Phase 1 · LLMs from the inside
Goal: understand every block of a decoder-only transformer by building and probing it.
- [ ] Tokenizer: train a BPE tokenizer on TinyStories, inspect merges
- [ ] Embeddings: word2vec vs learned embeddings, visualize with t-SNE/UMAP
- [ ] Attention from scratch: causal self-attention, compare with `scaled_dot_product_attention`
- [ ] nanoGPT-size model on TinyStories, loss curve vs parameters (mini scaling law)
- [ ] KV cache: implement it, measure latency per token with and without
- [ ] Quantization: int8/4-bit a small open model, perplexity vs memory
- [ ] LLM evaluation: perplexity, BLEU, ROUGE on the nanoGPT model; discuss when each metric lies

## Phase 2 · Fine-tuning and PEFT
Goal: adapt pre-trained models efficiently before using them as components.
- [ ] Full fine-tune vs freeze-and-head on a small classification task
- [ ] LoRA on a 1–3 B model: rank vs performance, memory footprint
- [ ] QLoRA: 4-bit base + LoRA adapters, compare with full-precision LoRA
- [ ] Prompt tuning / prefix tuning: soft prompts on a frozen model

## Phase 3 · Interpretability
Goal: look inside trained models instead of treating them as black boxes.
- [ ] Linear probes on the Phase 1 model's residual stream
- [ ] Attention pattern analysis: induction heads in the small GPT
- [ ] Sparse autoencoder on one layer's activations, inspect features
- [ ] Activation patching on a toy task (indirect object identification-style)

## Phase 4 · Agents
Goal: build agents from primitives before using frameworks. Interpretability first (phase 3)
gives intuition for debugging agent failures.
- [ ] Tool-calling loop by hand against a local model (gemma4:12b via Ollama)
- [ ] ReAct vs plan-and-execute on a fixed task set, success rate and cost
- [ ] Memory: short-term buffer vs retrieval memory
- [ ] Evaluating agents: a small harness with deterministic checks

## Phase 5 · New architectures
Goal: compare alternatives to the vanilla transformer on equal budgets.
- [ ] State space model (Mamba-style) vs transformer on long-sequence copy
- [ ] Linear attention variant, memory and speed vs sequence length
- [ ] Modern Hopfield layer as associative memory
- [ ] Mixture of experts: routing collapse and load balancing

## Phase 6 · Modern classical ML
Goal: strong baselines on tabular data, with honest uncertainty.
- [ ] Gradient boosting (LightGBM/XGBoost/CatBoost) vs TabPFN on OpenML tabular sets
- [ ] Conformal prediction: calibrated intervals on a regression task
- [ ] Gaussian processes for small-data regression
- [ ] Causal inference basics: DoWhy on a public observational dataset
- [ ] Tabular showdown: gradient boosting vs fine-tuned LLM on the same classification task — when does the LLM win?

## Phase 7 · World models
Goal: models that learn environment dynamics and plan with them.
- [ ] VAE + RNN world model on a Gymnasium environment (CarRacing or similar)
- [ ] Latent dynamics model and planning (Dreamer-lite)
- [ ] JEPA-style predictive representation on images
- [ ] Video prediction on Moving MNIST

## Phase 8 · Ontologies and knowledge graphs
Goal: structured knowledge with and without LLMs.
- [ ] Build a small ontology (OWL/RDF) for a public domain, query with SPARQL
- [ ] Knowledge graph embeddings (TransE/RotatE) on FB15k-237
- [ ] LLM-based entity and relation extraction into a graph, measured against a gold set
- [ ] GraphRAG vs plain RAG on the same question set
