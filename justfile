# ai-lab task runner
# Install just: https://github.com/casey/just

set dotenv-load

# Default: show available recipes
default:
    @just --list

# ─────────────────────────────────────────────────────────────────────────────
# Development
# ─────────────────────────────────────────────────────────────────────────────

# Install dependencies (core + dev, no GPU)
sync:
    uv sync

# Install with GPU support (PyTorch CUDA 12.8)
sync-gpu:
    uv sync --group gpu

# Install full local lab stack (GPU + interactive kernel for Antigravity / VS Code)
sync-lab:
    uv sync --group gpu --group interactive

# Register the .venv Jupyter kernel for Interactive Window (# %%)
kernel:
    uv run --no-sync python -m ipykernel install --user --name ai-lab --display-name "Python (ai-lab)"

# Run pre-commit hooks on all files
lint:
    uv run --no-sync pre-commit run --all-files

# Format code with ruff
fmt:
    uv run --no-sync ruff format .
    uv run --no-sync ruff check --fix .

# Check code without fixing
check:
    uv run --no-sync ruff check .
    uv run --no-sync ruff format --check .

# ─────────────────────────────────────────────────────────────────────────────
# Testing
# ─────────────────────────────────────────────────────────────────────────────

# Run fast tests only (what CI runs)
test:
    uv run --no-sync pytest -m "not gpu and not slow and not integration" -v

# Run all tests including slow ones (but not GPU)
test-all:
    uv run --no-sync pytest -m "not gpu" -v

# Run GPU tests (requires CUDA)
test-gpu:
    uv run --no-sync pytest -m gpu -v

# Run integration tests (talks to an MLflow server, S3, the internet)
test-integration:
    uv run --no-sync pytest -m integration -v

# Run tests with coverage
test-cov:
    uv run --no-sync pytest -m "not gpu and not slow and not integration" --cov=src/ailab --cov-report=term-missing

# ─────────────────────────────────────────────────────────────────────────────
# Experiments
# ─────────────────────────────────────────────────────────────────────────────

# Create a new experiment: just new 04 attention-from-scratch
new NN NAME:
    ./scripts/new-experiment {{NN}} {{NAME}}

# Run an experiment by folder name: just run 00-hello-lab
run EXP *ARGS:
    uv run --no-sync python experiments/{{EXP}}/train.py {{ARGS}}

# List all experiments with their status
experiments:
    @echo "Experiments:"
    @for d in experiments/*/; do \
        name=$(basename "$d"); \
        if grep -q "Status: done" "$d/README.md" 2>/dev/null; then \
            echo "  ✓ $name"; \
        else \
            echo "  ○ $name"; \
        fi; \
    done

# ─────────────────────────────────────────────────────────────────────────────
# Papers
# ─────────────────────────────────────────────────────────────────────────────

# Run the papers digest (fetches from HF Daily Papers + arXiv)
papers-digest:
    uv run --no-sync python scripts/papers_digest.py

# ─────────────────────────────────────────────────────────────────────────────
# Local LLM (Ollama)
# ─────────────────────────────────────────────────────────────────────────────

ollama_host := env("OLLAMA_HOST", "http://localhost:11434")
ollama_model := env("OLLAMA_MODEL", "gemma4:12b")

# Ask the local model; pipe context in: git diff | just ask "review this"
ask *PROMPT:
    @python3 scripts/ask.py "{{PROMPT}}"

# Load the model and keep it in VRAM until `just llm-unload`
llm-pin MODEL=ollama_model:
    @python3 scripts/ollama_ctl.py pin "{{MODEL}}" --host "{{ollama_host}}"

# Free the model's VRAM (do it before long GPU training runs)
llm-unload MODEL=ollama_model:
    @python3 scripts/ollama_ctl.py unload "{{MODEL}}" --host "{{ollama_host}}"

# Show models loaded in Ollama and when they expire
llm-ps:
    @python3 scripts/ollama_ctl.py ps --host "{{ollama_host}}"

# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

# Open the MLflow UI on the local ./mlruns store (http://127.0.0.1:5000)
mlflow:
    uvx --from "mlflow<3" mlflow ui --backend-store-uri ./mlruns

# Clean Python cache files
clean:
    find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
    find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
    find . -type d -name .ruff_cache -exec rm -rf {} + 2>/dev/null || true
    find . -type f -name "*.pyc" -delete 2>/dev/null || true

# Check GPU availability
gpu-check:
    @uv run --no-sync python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')" 2>/dev/null || echo "PyTorch not installed (run 'just sync-gpu')"
