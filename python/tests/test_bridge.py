import copy
import json
import os
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ne_gpfa_bridge.common import trials_from_matrix
from ne_gpfa_bridge import blockinv_backend, mgplvm_backend, run_mat

def fixture(n_trials=3):
    rng = np.random.RandomState(1429)
    lengths = [32]*n_trials
    t = np.arange(32)
    L = np.linalg.cholesky(np.exp(-.5*((t-t[:, None])/5)**2)+1e-6*np.eye(32))
    z = np.concatenate([rng.randn(2, 32)@L.T for _ in lengths], axis=1)
    y = rng.randn(8, 2)@z + .15*rng.randn(8, z.shape[1])
    y -= y.mean(axis=1, keepdims=True)  # Match NE's training-only centering.
    cfg = dict(device="cpu", precision="float64", learningRate=.05, mcSamples=5,
               burnin=100, ard=True, ardThreshold=.01, useCutTrials=False, taper="none")
    p = dict(dimension=2, seed=17, binWidthMs=20, maxIterations=500,
             tolerance=1e-4, minVarFraction=.01, verbose=False, startTauMs=100,
             gpfaBackend=cfg)
    return y, lengths, z, p

def similarity(a, b):
    a = a-a.mean(axis=1, keepdims=True)
    b = b-b.mean(axis=1, keepdims=True)
    qa, _ = np.linalg.qr(a.T)
    qb, _ = np.linalg.qr(b.T)
    return np.linalg.svd(qa.T@qb, compute_uv=False).min()

def test_trial_contract():
    y, lengths, _, _ = fixture()
    x = trials_from_matrix(y, lengths)
    assert np.array_equal(np.concatenate(x, axis=1), y)
    with pytest.raises(ValueError, match="equal trial"):
        trials_from_matrix(y, [31, 33, 32], equal=True)
    with pytest.raises(ValueError, match="Nonfinite"):
        trials_from_matrix(y*np.nan, lengths)
    with pytest.raises(ValueError, match="complex"):
        trials_from_matrix(y+1j, lengths)
    with pytest.raises(ValueError, match="sum"):
        trials_from_matrix(y, [32, 32])
    with pytest.raises(ValueError, match="integers"):
        trials_from_matrix(y, [31.5, 32.5, 32])

def test_blockinv_fit_infer_roundtrip(tmp_path):
    pytest.importorskip("blockinvgpfa", reason="Optional BlockInverse dependency absent")
    from scipy.io import savemat, loadmat
    y, _, truth, p = fixture()
    lengths = [27, 36, 33]
    state = np.random.get_state()
    r = blockinv_backend.fit(y, lengths, p)
    assert np.array_equal(np.random.get_state()[1], state[1])
    assert r["latent"].shape == truth.shape
    assert similarity(r["latent"], truth) > .8
    inferred = blockinv_backend.infer(y, lengths, p, r)
    np.testing.assert_allclose(inferred["latent"], r["latent"], atol=1e-9)
    repeat = blockinv_backend.fit(y, lengths, p)
    np.testing.assert_allclose(repeat["latent"], r["latent"], atol=1e-9)
    src, dst = tmp_path/"input.mat", tmp_path/"output.mat"
    savemat(src, dict(values=y, lengths=lengths, optionsJson=json.dumps(p)))
    run_mat(src, dst, "blockinv")
    np.testing.assert_allclose(loadmat(dst)["latent"], r["latent"], atol=1e-9)

def test_mgplvm_cpu_and_precision():
    torch = pytest.importorskip("torch", reason="Optional PyTorch absent")
    pytest.importorskip("mgplvm", reason="Optional mGPLVM absent")
    y, lengths, truth, p = fixture()
    old_dtype = torch.get_default_dtype()
    r = mgplvm_backend.fit(y, lengths, p)
    assert torch.get_default_dtype() == old_dtype
    assert similarity(r["latent"], truth) > .8
    repeated = mgplvm_backend.fit(y, lengths, p)
    np.testing.assert_allclose(r["latent"], repeated["latent"], atol=1e-8)
    p["gpfaBackend"]["precision"] = "float32"
    single = mgplvm_backend.fit(y, lengths, p)
    assert similarity(single["latent"], r["latent"]) > .8
    certificate = r["diagnostics"]["convergence"]
    assert r["diagnostics"]["converged"] == certificate["accepted"]
    assert certificate["driver"] == "NE-mgplvm-fit-v1"
    if certificate["accepted"]:
        assert certificate["checks"][-1]["stableChecks"] >= certificate["window"]
    short_options = copy.deepcopy(p)
    short_options["maxIterations"] = short_options["gpfaBackend"]["burnin"]
    short = mgplvm_backend.fit(y, lengths, short_options)
    assert not short["diagnostics"]["converged"], "Burn-in completion cannot establish convergence."
    assert r["diagnostics"]["completed"]

def test_mgplvm_cuda():
    torch = pytest.importorskip("torch", reason="Optional PyTorch absent")
    pytest.importorskip("mgplvm", reason="Optional mGPLVM absent")
    if not torch.cuda.is_available():
        pytest.skip("CUDA hardware/runtime unavailable")
    y, lengths, truth, p = fixture()
    cpu = mgplvm_backend.fit(y, lengths, p)
    p["gpfaBackend"]["device"] = "cuda"
    gpu = mgplvm_backend.fit(y, lengths, p)
    assert similarity(gpu["latent"], truth) > .8
    assert similarity(cpu["latent"], gpu["latent"]) > .8
    assert gpu["diagnostics"]["device"] == "cuda:0"

def test_missing_cuda(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("mgplvm")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    y, lengths, _, p = fixture()
    p["gpfaBackend"]["device"] = "cuda"
    with pytest.raises(RuntimeError, match="CUDA requested"):
        mgplvm_backend.fit(y, lengths, p)

def test_mgplvm_unequal():
    pytest.importorskip("mgplvm")
    y, lengths, _, p = fixture()
    with pytest.raises(ValueError, match="equal trial"):
        mgplvm_backend.fit(y, [31, 32, 33], p)

def test_dependency_errors(monkeypatch):
    from ne_gpfa_bridge import common
    monkeypatch.setattr(common, 'source_identity', lambda _: {'available': False})
    with pytest.raises(ImportError, match='missing'):
        common.require_dependency('blockinv')
    monkeypatch.setattr(common, 'source_identity', lambda _: {'available': True, 'matchesPin': False})
    with pytest.raises(ImportError, match='differs from the tested commit'):
        common.require_dependency('mgplvm')

def test_bridge_identity():
    from ne_gpfa_bridge.common import bridge_identity
    identity = bridge_identity()
    assert len(identity['sha256']) == 64
    assert 'mgplvm_backend.py' in identity['files']
    assert identity == bridge_identity()

@pytest.fixture(scope="module")
def mgplvm_split():
    """bGPFA fitted on two trials; three further trials were never passed to fit."""
    pytest.importorskip("torch", reason="Optional PyTorch absent")
    pytest.importorskip("mgplvm", reason="Optional mGPLVM absent")
    y, _, z, p = fixture(5)
    train_lengths, test_lengths = [32, 32], [32, 32, 32]
    fitted = mgplvm_backend.fit(y[:, :64], train_lengths, p)
    state = dict(fitted["generative"])
    return dict(fit=fitted, state=state, test=y[:, 64:], truth=z[:, 64:], p=p, lengths=test_lengths)

def infer_with(split, observed=None, values=None, p=None):
    state = dict(split["state"])
    state["observed"] = np.ones(split["test"].shape[0], bool) if observed is None else observed
    return mgplvm_backend.infer(split["test"] if values is None else values, split["lengths"],
                                split["p"] if p is None else p, state)

def test_mgplvm_heldout_inference_freezes_generative_model(mgplvm_split, monkeypatch):
    s = mgplvm_split
    out = infer_with(s)
    d = out["diagnostics"]
    assert d["frozenParametersUnchanged"]
    assert out["latent"].shape == s["truth"].shape
    assert np.all(np.isfinite(out["latent"])) and np.isrealobj(out["latent"])
    assert similarity(out["latent"], s["truth"]) > .8
    assert np.isfinite(out["score"]) and d["elbo"] == out["score"]
    assert d["generativeStateSha256"] == infer_with(s)["diagnostics"]["generativeStateSha256"]
    # The facade must fail if upstream ever changed a frozen tensor.
    import mgplvm
    original = mgplvm.optimisers.svgp.fit
    def corrupting(data, model, **kwargs):
        history = original(data, model, **kwargs)
        model.obs._q_mu.data += 1
        return history
    monkeypatch.setattr(mgplvm.optimisers.svgp, "fit", corrupting)
    with pytest.raises(RuntimeError, match="Frozen generative parameters changed"):
        infer_with(s)

def test_mgplvm_leave_unit_out_has_no_target_leakage(mgplvm_split):
    s = mgplvm_split
    observed = np.ones(8, bool)
    observed[[0, 3, 6]] = False
    base = infer_with(s, observed)
    rng = np.random.RandomState(5)
    altered = s["test"].copy()
    altered[~observed] = 100*rng.randn(*altered[~observed].shape)
    leaked = infer_with(s, observed, altered)
    np.testing.assert_allclose(leaked["latent"], base["latent"], atol=1e-10)
    assert leaked["diagnostics"]["inferSteps"] == base["diagnostics"]["inferSteps"]
    assert leaked["score"] == pytest.approx(base["score"])
    # Positive control: the observed units do drive the latent estimate.
    moved = s["test"].copy()
    moved[1] += 5
    assert np.abs(infer_with(s, observed, moved)["latent"]-base["latent"]).max() > 1e-3
    # Held-out units are predicted better than the constant (training-mean) baseline.
    C = s["fit"]["C"]
    target = s["test"][~observed]
    prediction = C[~observed]@base["latent"]
    assert 1-((target-prediction)**2).sum()/(target**2).sum() > 0

def test_mgplvm_inference_through_mat_boundary(mgplvm_split, tmp_path):
    from scipy.io import savemat, loadmat
    s = mgplvm_split
    state = dict(s["state"])
    state["observed"] = np.ones(8, bool)
    src, dst = tmp_path/"input.mat", tmp_path/"output.mat"
    savemat(src, dict(values=s["test"], lengths=s["lengths"], optionsJson=json.dumps(s["p"]), **state))
    run_mat(src, dst, "mgplvm", "infer")
    np.testing.assert_allclose(loadmat(dst)["latent"], infer_with(s)["latent"], atol=1e-9)

def test_mgplvm_inference_cuda(mgplvm_split):
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA hardware/runtime unavailable")
    s = mgplvm_split
    cpu = infer_with(s)
    gpu_options = json.loads(json.dumps(s["p"]))
    gpu_options["gpfaBackend"]["device"] = "cuda"
    gpu = infer_with(s, p=gpu_options)
    assert gpu["diagnostics"]["device"] == "cuda:0"
    assert similarity(gpu["latent"], cpu["latent"]) > .8

def test_blockinv_scores_and_leave_unit_out_use_upstream(tmp_path):
    pytest.importorskip("blockinvgpfa", reason="Optional BlockInverse dependency absent")
    y, _, truth, p = fixture(5)
    fitted = blockinv_backend.fit(y[:, :64], [32, 32], p)
    test, lengths = y[:, 64:], [32, 32, 32]
    observed = np.ones(8, bool)
    observed[[1, 4]] = False
    state = dict(fitted)
    full = blockinv_backend.infer(test, lengths, p, state)
    masked_state = dict(fitted, C=fitted["C"][observed], R=fitted["R"][np.ix_(observed, observed)],
                        d=fitted["d"][observed])
    masked = blockinv_backend.infer(test[observed], lengths, p, masked_state)
    assert np.isfinite(full["score"]) and np.isfinite(masked["score"])
    altered = test.copy()
    altered[~observed] += 50
    again = blockinv_backend.infer(altered[observed], lengths, p, masked_state)
    np.testing.assert_allclose(again["native"], masked["native"], atol=1e-10)
    assert again["score"] == pytest.approx(masked["score"])

