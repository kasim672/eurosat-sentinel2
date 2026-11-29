"""Unit tests: band selection/reorder, nested stratified subsets, split disjointness,
and metric functions against sklearn."""
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from constants import EUROSAT_BAND_ORDER, SSL4EO_BAND_ORDER, RGB_BANDS, band_indices  # noqa: E402
from datasets.subsets import nested_stratified_subsets, verify_nested, FRACTIONS  # noqa: E402
from evaluation.metrics import summary_metrics, confusion_matrix  # noqa: E402


def test_rgb_band_indices():
    assert band_indices(RGB_BANDS) == [3, 2, 1]  # B04,B03,B02 positions in file order


def test_ssl4eo_reorder_moves_b08a():
    idx = band_indices(SSL4EO_BAND_ORDER)
    # B08A is last in file (index 12), must land in position 8 (after B08)
    assert idx[8] == 12
    assert idx == [0, 1, 2, 3, 4, 5, 6, 7, 12, 8, 9, 10, 11]


def test_reorder_is_permutation():
    idx = band_indices(SSL4EO_BAND_ORDER)
    assert sorted(idx) == list(range(13))


def test_band_indices_identity():
    assert band_indices(EUROSAT_BAND_ORDER) == list(range(13))


def test_nested_subsets_are_nested():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 10, size=5000)
    subs = nested_stratified_subsets(labels, FRACTIONS, seed=0)
    assert verify_nested(subs)


def test_nested_subsets_at_least_one_per_class():
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 10, size=2000)
    subs = nested_stratified_subsets(labels, [0.01], seed=0)
    chosen = labels[subs[0.01]]
    assert set(np.unique(chosen)) == set(np.unique(labels))


def test_nested_subsets_deterministic():
    labels = np.repeat(np.arange(10), 100)
    a = nested_stratified_subsets(labels, FRACTIONS, seed=3)
    b = nested_stratified_subsets(labels, FRACTIONS, seed=3)
    for f in FRACTIONS:
        assert np.array_equal(a[f], b[f])


def test_train_val_test_disjoint():
    """Simulated split index arrays must not overlap."""
    rng = np.random.default_rng(0)
    all_idx = rng.permutation(100)
    tr, va, te = all_idx[:60], all_idx[60:80], all_idx[80:]
    assert set(tr).isdisjoint(va)
    assert set(tr).isdisjoint(te)
    assert set(va).isdisjoint(te)


def test_confusion_matrix_basic():
    y = np.array([0, 0, 1, 1, 2])
    p = np.array([0, 1, 1, 1, 2])
    cm = confusion_matrix(y, p, 3)
    assert cm[0, 0] == 1 and cm[0, 1] == 1
    assert cm[1, 1] == 2
    assert cm[2, 2] == 1


def test_metrics_match_sklearn():
    sklearn = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(5)
    y = rng.integers(0, 10, size=500)
    p = rng.integers(0, 10, size=500)
    m = summary_metrics(y, p, 10)
    assert np.isclose(m["accuracy"], sklearn.accuracy_score(y, p))
    assert np.isclose(m["macro_f1"], sklearn.f1_score(y, p, average="macro"), atol=1e-6)
    assert np.isclose(m["macro_precision"], sklearn.precision_score(y, p, average="macro", zero_division=0), atol=1e-6)
    assert np.isclose(m["macro_recall"], sklearn.recall_score(y, p, average="macro", zero_division=0), atol=1e-6)


from label_equivalence import equivalent_labels  # noqa: E402


def test_label_equivalence_toy_curve():
    """On a known toy curve, interpolation in log10(n) recovers the expected point.

    n = [10, 100, 1000, 10000]; acc = [0.60, 0.80, 0.90, 0.95].
    Target 0.85 sits halfway between the 100 and 1000 points in accuracy, so the
    answer must be 10**((log10(100)+log10(1000))/2) = 10**2.5 ~= 316.23."""
    n_by = {0.01: 10, 0.05: 100, 0.10: 1000, 1.00: 10000}
    acc_by = {0.01: 0.60, 0.05: 0.80, 0.10: 0.90, 1.00: 0.95}
    val, flag = equivalent_labels(0.85, n_by, acc_by)
    assert flag == "interp"
    assert np.isclose(val, 10 ** 2.5, rtol=1e-6)


def test_label_equivalence_exceeds_100():
    n_by = {0.01: 10, 0.05: 100, 0.10: 1000, 1.00: 10000}
    acc_by = {0.01: 0.60, 0.05: 0.80, 0.10: 0.90, 1.00: 0.95}
    val, flag = equivalent_labels(0.99, n_by, acc_by)
    assert flag == ">100%"
    assert np.isnan(val)


def test_label_equivalence_hits_measured_point():
    """A target equal to a measured accuracy returns that measured label count."""
    n_by = {0.01: 10, 0.05: 100, 0.10: 1000, 1.00: 10000}
    acc_by = {0.01: 0.60, 0.05: 0.80, 0.10: 0.90, 1.00: 0.95}
    val, flag = equivalent_labels(0.90, n_by, acc_by)
    assert np.isclose(val, 1000.0, rtol=1e-6)


def test_spatial_split_no_overlap():
    """The committed EuroSAT spatial split lists must be pairwise disjoint and cover
    the same 27000 images as the random split."""
    d = REPO / "data" / "eurosat"
    if not (d / "eurosat-spatial-train.txt").exists():
        pytest.skip("spatial split files not present")

    def stems(f):
        return set(Path(x).stem for x in (d / f).read_text().split() if x.strip())

    tr = stems("eurosat-spatial-train.txt")
    va = stems("eurosat-spatial-val.txt")
    te = stems("eurosat-spatial-test.txt")
    assert tr.isdisjoint(va)
    assert tr.isdisjoint(te)
    assert va.isdisjoint(te)
    assert len(tr) + len(va) + len(te) == 27000
    rtr = stems("eurosat-train.txt")
    rva = stems("eurosat-val.txt")
    rte = stems("eurosat-test.txt")
    assert (tr | va | te) == (rtr | rva | rte)


def test_finetune_two_step_smoke():
    """Two optimisation steps of src/finetune.train_step on random synthetic tensors
    with a tiny model. No dataset, no pretrained weights, no GPU needed."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    pytest.importorskip("torchgeo")
    import finetune as ft  # noqa: E402

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Conv2d(13, 4, 3), torch.nn.AdaptiveAvgPool2d(1),
                                torch.nn.Flatten(), torch.nn.Linear(4, 10))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    x, y = torch.randn(8, 13, 16, 16), torch.randint(0, 10, (8,))
    before = [p.detach().clone() for p in model.parameters()]
    losses = [ft.train_step(model, opt, sched, scaler, torch.nn.CrossEntropyLoss(), x, y).item()
              for _ in range(2)]
    assert all(np.isfinite(losses))
    assert any(not torch.equal(b, p) for b, p in zip(before, model.parameters()))


def test_finetune_cli_dirs_and_checkpoint(tmp_path):
    """--checkpoint-dir and --output-dir are parsed; defaults are checkpoints/ and
    experiments/finetune; save_checkpoint writes <run_id>.pt. No data or GPU needed."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    pytest.importorskip("torchgeo")
    import finetune as ft  # noqa: E402

    d = ft.build_parser().parse_args(["r50_ssl4eo_13:0.01:0"])
    assert d.checkpoint_dir.name == "checkpoints"
    assert d.output_dir.parts[-2:] == ("experiments", "finetune")
    a = ft.build_parser().parse_args(["--checkpoint-dir", str(tmp_path / "ck"),
                                      "--output-dir", str(tmp_path / "out"), "r50_ssl4eo_13:0.01:0"])
    assert a.checkpoint_dir == tmp_path / "ck" and a.output_dir == tmp_path / "out"
    assert ft.parse_jobs(a.jobs) == [("r50_ssl4eo_13", 0.01, 0)]
    path = ft.save_checkpoint(torch.nn.Linear(2, 2).state_dict(), a.checkpoint_dir, "run_x")
    assert path == tmp_path / "ck" / "run_x.pt" and path.exists()
