"""Fast tests for the reproducibility experiment.

These tests verify the seed-setting logic without requiring GPU or MLflow.
Run with: uv run pytest experiments/01-reproducibility/ -v -m "not gpu"
"""

import importlib.util
import io
import random
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")  # GPU group only; CI has no torch


def _load_train_module():
    """Import train.py from this folder (experiments are not a package)."""
    pytest.importorskip("torchvision")
    spec = importlib.util.spec_from_file_location(
        "exp01_train", Path(__file__).with_name("train.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestSeedSetting:
    """Tests for deterministic seed behavior."""

    def test_python_random_is_deterministic(self):
        """Python's random module should give same values for same seed."""
        random.seed(42)
        r1 = [random.random() for _ in range(10)]

        random.seed(42)
        r2 = [random.random() for _ in range(10)]

        random.seed(43)
        r3 = [random.random() for _ in range(10)]

        assert r1 == r2, "Same seed should produce same values"
        assert r1 != r3, "Different seed should produce different values"

    def test_numpy_random_is_deterministic(self):
        """NumPy's random should give same values for same seed."""
        np.random.seed(42)
        a1 = np.random.rand(10)

        np.random.seed(42)
        a2 = np.random.rand(10)

        np.random.seed(43)
        a3 = np.random.rand(10)

        assert np.array_equal(a1, a2), "Same seed should produce same values"
        assert not np.array_equal(a1, a3), "Different seed should produce different values"

    def test_torch_cpu_random_is_deterministic(self):
        """PyTorch CPU random should give same values for same seed."""
        torch.manual_seed(42)
        t1 = torch.rand(10)

        torch.manual_seed(42)
        t2 = torch.rand(10)

        torch.manual_seed(43)
        t3 = torch.rand(10)

        assert torch.equal(t1, t2), "Same seed should produce same values"
        assert not torch.equal(t1, t3), "Different seed should produce different values"

    def test_all_seeds_together(self):
        """Setting all seeds should give reproducible combined state."""

        def get_all_randoms(seed: int) -> tuple:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            return (
                random.random(),
                np.random.rand(),
                torch.rand(1).item(),
            )

        r1 = get_all_randoms(42)
        r2 = get_all_randoms(42)
        r3 = get_all_randoms(43)

        assert r1 == r2, "Same seed should produce same tuple"
        assert r1 != r3, "Different seed should produce different tuple"


class TestTorchDeterministicAPIs:
    """Tests for PyTorch deterministic API existence and behavior."""

    def test_cudnn_flags_exist(self):
        """The cuDNN flags should exist and be settable."""
        # These should not raise
        original_benchmark = torch.backends.cudnn.benchmark
        original_deterministic = torch.backends.cudnn.deterministic

        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        assert torch.backends.cudnn.benchmark is False
        assert torch.backends.cudnn.deterministic is True

        # Restore
        torch.backends.cudnn.benchmark = original_benchmark
        torch.backends.cudnn.deterministic = original_deterministic

    def test_use_deterministic_algorithms_exists(self):
        """torch.use_deterministic_algorithms should exist."""
        assert hasattr(torch, "use_deterministic_algorithms")

        # Should not raise with warn_only=True
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.use_deterministic_algorithms(False)

    def test_deterministic_mode_affects_behavior(self):
        """Setting deterministic mode should change some flag state."""
        torch.use_deterministic_algorithms(False)
        assert not torch.are_deterministic_algorithms_enabled()

        torch.use_deterministic_algorithms(True, warn_only=True)
        assert torch.are_deterministic_algorithms_enabled()

        # Clean up
        torch.use_deterministic_algorithms(False)


class TestModelWeightInitialization:
    """Tests for reproducible weight initialization."""

    def test_linear_layer_init_is_deterministic(self):
        """Linear layer weights should be deterministic with same seed."""
        torch.manual_seed(42)
        layer1 = torch.nn.Linear(10, 5)

        torch.manual_seed(42)
        layer2 = torch.nn.Linear(10, 5)

        torch.manual_seed(43)
        layer3 = torch.nn.Linear(10, 5)

        assert torch.equal(layer1.weight, layer2.weight), "Same seed → same weights"
        assert not torch.equal(layer1.weight, layer3.weight), "Different seed → different weights"

    def test_conv_layer_init_is_deterministic(self):
        """Conv2d layer weights should be deterministic with same seed."""
        torch.manual_seed(42)
        conv1 = torch.nn.Conv2d(1, 32, 3)

        torch.manual_seed(42)
        conv2 = torch.nn.Conv2d(1, 32, 3)

        assert torch.equal(conv1.weight, conv2.weight), "Same seed → same weights"


class TestModelHash:
    """model_hash must change if and only if the weights change."""

    @pytest.fixture(scope="class")
    def train(self):
        return _load_train_module()

    def _model(self, train, seed=0):
        torch.manual_seed(seed)
        return train.SmallCNN(channels=4)

    def test_same_weights_same_hash(self, train):
        assert train.model_hash(self._model(train)) == train.model_hash(self._model(train))

    def test_single_weight_change_changes_hash(self, train):
        model = self._model(train)
        before = train.model_hash(model)
        with torch.no_grad():
            first = next(model.parameters())
            first.view(-1)[0] = torch.nextafter(first.view(-1)[0], torch.tensor(float("inf")))
        assert train.model_hash(model) != before, "One ULP in one weight must change the hash"

    def test_different_seed_different_hash(self, train):
        assert train.model_hash(self._model(train, 0)) != train.model_hash(self._model(train, 1))

    def test_hash_survives_save_load_roundtrip(self, train):
        model = self._model(train)
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        buffer.seek(0)
        clone = train.SmallCNN(channels=4)
        clone.load_state_dict(torch.load(buffer))
        assert train.model_hash(clone) == train.model_hash(model)

    def test_handles_zero_dim_buffers(self, train):
        """BatchNorm's num_batches_tracked is a 0-d tensor."""
        bn = torch.nn.BatchNorm2d(3)
        assert len(train.model_hash(bn)) == 16


class TestDataLoaderSeeding:
    """Tests for DataLoader reproducibility helpers."""

    def test_generator_produces_same_shuffle_order(self):
        """A seeded Generator should produce the same shuffle order."""
        data = list(range(100))

        g1 = torch.Generator()
        g1.manual_seed(42)
        perm1 = torch.randperm(len(data), generator=g1).tolist()

        g2 = torch.Generator()
        g2.manual_seed(42)
        perm2 = torch.randperm(len(data), generator=g2).tolist()

        g3 = torch.Generator()
        g3.manual_seed(43)
        perm3 = torch.randperm(len(data), generator=g3).tolist()

        assert perm1 == perm2, "Same seed → same permutation"
        assert perm1 != perm3, "Different seed → different permutation"


@pytest.mark.gpu
class TestCUDAReproducibility:
    """GPU-specific reproducibility tests. Run with: pytest -m gpu"""

    def test_cuda_available(self):
        """CUDA should be available for GPU tests."""
        assert torch.cuda.is_available(), "CUDA not available"

    def test_cuda_seed_is_deterministic(self):
        """CUDA random should be deterministic with same seed."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        t1 = torch.rand(100, device="cuda").cpu()

        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        t2 = torch.rand(100, device="cuda").cpu()

        assert torch.equal(t1, t2), "Same CUDA seed should produce same values"

    def test_deterministic_conv_on_gpu(self):
        """Convolution should be deterministic in deterministic mode."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        conv = torch.nn.Conv2d(1, 32, 3).cuda()
        x = torch.randn(4, 1, 28, 28, device="cuda")
        out1 = conv(x).detach().cpu()

        # Reset and redo
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        conv = torch.nn.Conv2d(1, 32, 3).cuda()
        x = torch.randn(4, 1, 28, 28, device="cuda")
        out2 = conv(x).detach().cpu()

        assert torch.allclose(out1, out2, atol=1e-6), "Deterministic conv should match"

        # Clean up
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
