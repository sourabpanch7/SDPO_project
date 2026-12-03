"""
Check that our JAX networks compute EXACTLY what the authors' PyTorch networks compute.

How: build the PyTorch network with random weights, copy those weights into JAX
with our converter, feed both the same input, and compare the outputs.

Needs PyTorch, plus:
  * SDPO_UPSTREAM_DIR = path to the authors' SDPO_dna folder (for the diffusion CNN),
  * the gReLU library importable (for the Enformer oracle), e.g.
        pip install grelu==1.0.2        or put an unpacked gReLU source on PYTHONPATH.
Tests are skipped when something is missing.
"""

import importlib.util
import os
import types
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sdpo_dna.jax_sdpo.config import ModelConfig  # noqa: E402
from sdpo_dna.jax_sdpo.diffusion import NEG_INFINITY, subs_parameterization  # noqa: E402
from sdpo_dna.jax_sdpo.diffusion_model import backbone_forward  # noqa: E402
from sdpo_dna.jax_sdpo.enformer_oracle import enformer_forward, positional_features, relative_shift  # noqa: E402
from sdpo_dna.jax_sdpo.sdpo_loss import sdpo_loss_from_scores  # noqa: E402
from sdpo_dna.jax_sdpo.torch_conversion import state_dict_to_nested  # noqa: E402

TOLERANCE = dict(rtol=1e-4, atol=1e-4)


def _upstream_dnaconv():
    folder = os.environ.get("SDPO_UPSTREAM_DIR")
    if not folder or not (Path(folder) / "models" / "dnaconv.py").is_file():
        pytest.skip("set SDPO_UPSTREAM_DIR to the authors' SDPO_dna folder")
    spec = importlib.util.spec_from_file_location("upstream_dnaconv", Path(folder) / "models" / "dnaconv.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_diffusion_backbone_matches_upstream():
    dnaconv = _upstream_dnaconv()
    torch.manual_seed(0)
    args = types.SimpleNamespace(clean_data=False, hidden_dim=128, num_cnn_stacks=4, dropout=0.0,
                                 cls_free_guidance=False)
    torch_model = dnaconv.CNNModel(args, alphabet_size=5, num_cls=3).eval()
    params = state_dict_to_nested(torch_model.state_dict(), prefix="")

    tokens = np.random.default_rng(0).integers(0, 5, (3, 200))
    with torch.no_grad():
        expected = torch_model(torch.from_numpy(tokens), torch.zeros(3)).numpy()
    ours = backbone_forward(params, jnp.asarray(tokens), jnp.zeros(3), ModelConfig())
    np.testing.assert_allclose(np.asarray(ours), expected, **TOLERANCE)


def test_subs_parameterization_matches_upstream():
    """Copy of upstream Diffusion._subs_parameterization, run on the same input."""
    rng = np.random.default_rng(1)
    logits = rng.normal(size=(2, 30, 5)).astype(np.float32)
    tokens = rng.integers(0, 5, (2, 30))

    reference = torch.from_numpy(logits.copy())
    xt = torch.from_numpy(tokens)
    reference[:, :, 4] += NEG_INFINITY
    reference = reference - torch.logsumexp(reference, dim=-1, keepdim=True)
    unmasked = xt != 4
    reference[unmasked] = NEG_INFINITY
    reference[unmasked, xt[unmasked]] = 0

    ours = subs_parameterization(jnp.asarray(logits), jnp.asarray(tokens), 4)
    np.testing.assert_allclose(np.asarray(ours), reference.numpy(), **TOLERANCE)


def test_sdpo_loss_matches_upstream_rkl():
    """Copy of the 'rkl' branch of upstream DiffusionSDPO.training_step."""
    rng = np.random.default_rng(2)
    rewards, model_nll, ref_nll = (rng.normal(size=25) for _ in range(3))
    beta = 0.92
    g = -beta * (torch.tensor(model_nll) - torch.tensor(ref_nll))
    r = torch.tensor(rewards)
    expected = (torch.softmax(r, 0) * (torch.log_softmax(r, 0) - torch.log_softmax(g, 0))).sum().item()
    ours = sdpo_loss_from_scores(jnp.asarray(rewards), jnp.asarray(model_nll), jnp.asarray(ref_nll), beta)
    assert abs(float(ours) - expected) < 1e-5


# ---------------------------------------------------------------------------
# Enformer oracle
# ---------------------------------------------------------------------------
def _grelu_models():
    try:
        from grelu.model import models
    except ImportError:
        pytest.skip("the gReLU library is not importable")
    return models


def test_positional_features_and_shift_match_enformer_pytorch():
    try:
        from enformer_pytorch.modeling_enformer import get_positional_embed
        from enformer_pytorch.modeling_enformer import relative_shift as torch_shift
    except ImportError:
        pytest.skip("enformer_pytorch is not importable")
    # For 200-letter DNA the transformer sees length 2, which must match exactly.
    expected = get_positional_embed(2, 192, "cpu", use_tf_gamma=False).numpy()
    np.testing.assert_allclose(np.asarray(positional_features(2, 192)), expected, rtol=1e-5, atol=1e-6)
    # Longer lengths differ by up to ~0.3% in a few gamma features: float32 lgamma of
    # large numbers is rounded differently by PyTorch and JAX. Unused for this task.
    for length in (7, 25):
        expected = get_positional_embed(length, 192, "cpu", use_tf_gamma=False).numpy()
        np.testing.assert_allclose(np.asarray(positional_features(length, 192)), expected, atol=5e-3)
    scores = np.random.default_rng(3).normal(size=(2, 3, 7, 13)).astype(np.float32)
    np.testing.assert_allclose(np.asarray(relative_shift(jnp.asarray(scores))),
                               torch_shift(torch.from_numpy(scores)).numpy())


def _randomize(model):
    """gReLU starts some layers at zero (e.g. attention output); use random values
    everywhere so the comparison really exercises every weight."""
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, tensor in model.state_dict().items():
            if name.endswith("num_batches_tracked"):
                continue
            if name.endswith("running_var"):
                tensor.copy_(torch.rand(tensor.shape, generator=generator) + 0.5)
            else:
                tensor.copy_(torch.randn(tensor.shape, generator=generator) * 0.05)


def test_checkpoint_conversion_end_to_end(tmp_path):
    """Write Lightning-style .ckpt files, convert them, and compare the JAX outputs."""
    from sdpo_dna.jax_sdpo import checkpoints
    from sdpo_dna.jax_sdpo.oracles import JaxOracle
    from sdpo_dna.jax_sdpo.torch_conversion import convert_diffusion_checkpoint, convert_oracle_checkpoint

    dnaconv = _upstream_dnaconv()
    args = types.SimpleNamespace(clean_data=False, hidden_dim=128, num_cnn_stacks=4, dropout=0.0,
                                 cls_free_guidance=False)
    backbone = dnaconv.CNNModel(args, alphabet_size=5, num_cls=3).eval()
    state = {f"backbone.{name}": tensor for name, tensor in backbone.state_dict().items()}
    torch.save({"state_dict": state, "hyper_parameters": {"config": {"backbone": "cnn"}}}, tmp_path / "pretrained.ckpt")
    convert_diffusion_checkpoint(tmp_path / "pretrained.ckpt", tmp_path / "pretrained.pkl")
    params = checkpoints.load_params(tmp_path / "pretrained.pkl")
    tokens = np.random.default_rng(5).integers(0, 5, (2, 200))
    with torch.no_grad():
        expected = backbone(torch.from_numpy(tokens), torch.zeros(2)).numpy()
    np.testing.assert_allclose(np.asarray(backbone_forward(params, jnp.asarray(tokens), jnp.zeros(2), ModelConfig())),
                               expected, **TOLERANCE)

    models = _grelu_models()
    oracle = models.EnformerModel(n_tasks=7, channels=384, n_transformers=2).eval()
    _randomize(oracle)
    torch.save({
        "state_dict": {f"model.{name}": tensor for name, tensor in oracle.state_dict().items()},
        "hyper_parameters": {"model_params": {"model_type": "EnformerPretrainedModel", "n_tasks": 7},
                             "train_params": {"task": "binary", "loss": "bce"}},
    }, tmp_path / "atac.ckpt")
    convert_oracle_checkpoint(tmp_path / "atac.ckpt", tmp_path / "atac.pkl")
    sequences = ["".join(row) for row in np.array(list("ACGT"))[np.random.default_rng(6).integers(0, 4, (3, 200))]]
    one_hot = np.eye(4, dtype=np.float32)[np.array([["ACGT".index(c) for c in s] for s in sequences])].transpose(0, 2, 1)
    with torch.no_grad():
        expected = torch.sigmoid(oracle(torch.from_numpy(one_hot))).numpy()[:, :, 0]
    jax_scores = JaxOracle(tmp_path / "atac.pkl", batch_size=8).predict(sequences)
    np.testing.assert_allclose(jax_scores, expected, rtol=1e-3, atol=1e-4)

    from sdpo_dna.jax_sdpo.oracles import TorchOracle
    np.testing.assert_allclose(TorchOracle(tmp_path / "atac.ckpt").predict(sequences), jax_scores,
                               rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("pool", ["avg"])
def test_enformer_oracle_matches_grelu(pool):
    models = _grelu_models()
    # A smaller Enformer (384 channels, 2 transformer blocks) with the same structure.
    model = models.EnformerModel(n_tasks=3, channels=384, n_transformers=2, final_pool_func=pool).eval()
    _randomize(model)
    params = state_dict_to_nested(model.state_dict(), prefix="")

    tokens = np.random.default_rng(4).integers(0, 4, (4, 200))
    one_hot = np.eye(4, dtype=np.float32)[tokens].transpose(0, 2, 1)
    with torch.no_grad():
        expected = model(torch.from_numpy(one_hot)).numpy()[:, :, 0]
    ours = enformer_forward(params, jnp.asarray(one_hot), activation="identity", crop_len=0, final_pool_func=pool)
    np.testing.assert_allclose(np.asarray(ours), expected, rtol=1e-3, atol=1e-4)
