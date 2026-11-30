"""Tests for the code of the planned experiments: LoRA, Prithvi band adapter, GEO-Bench loader,
spatial option of the fine-tuning script. No dataset, pretrained weights or GPU is required;
tests that need downloaded files skip when the files are absent."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from constants import EUROSAT_BAND_ORDER  # noqa: E402


# ---------------------------------------------------------------- LoRA
def _tiny_vit(in_chans=13):
    timm = pytest.importorskip("timm")
    return timm.create_model("vit_small_patch16_224", pretrained=False, in_chans=in_chans,
                             num_classes=0, img_size=32, patch_size=16, embed_dim=64,
                             depth=2, num_heads=4)


def test_lora_two_step_smoke():
    """Two optimisation steps with LoRA adapters on synthetic tensors: finite losses, adapters
    and head change, frozen base weights do not."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    import finetune as ft
    import lora_finetune as lf

    torch.manual_seed(0)
    model = lf.LoraClassifier(_tiny_vit(), feat_dim=64, rank=4, alpha=8)
    named = dict(model.named_parameters())
    trainable = {n for n, p in named.items() if p.requires_grad}
    assert trainable and all(("lora_" in n) or n.startswith("head.") for n in trainable)
    before = {n: p.detach().clone() for n, p in named.items()}
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    x, y = torch.randn(8, 13, 32, 32), torch.randint(0, 10, (8,))
    losses = [ft.train_step(model, opt, sched, scaler, torch.nn.CrossEntropyLoss(), x, y).item()
              for _ in range(2)]
    assert all(np.isfinite(losses))
    after = dict(model.named_parameters())
    assert any(not torch.equal(before[n], after[n]) for n in trainable)
    frozen = set(named) - trainable
    assert frozen and all(torch.equal(before[n], after[n]) for n in frozen)
    state = ft.state_of(model, trainable_only=True)
    assert set(state) == trainable
    total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_train < 0.5 * total


def test_lora_targets_match_vit_s_module_names():
    """The default target modules exist in every block of the ViT-S/16 used in the study."""
    pytest.importorskip("peft")
    import lora_finetune as lf
    vit = _tiny_vit()
    names = [n for n, _ in vit.named_modules()]
    for target in lf.TARGET_MODULES:
        assert sum(n.endswith(target) for n in names) == 2  # depth 2 in the tiny model


def test_lora_cli_and_unsupported_backbone(tmp_path):
    pytest.importorskip("peft")
    import lora_finetune as lf
    a = lf.build_parser().parse_args(["--checkpoint-dir", str(tmp_path / "ck"), "--output-dir",
                                      str(tmp_path / "out"), "--rank", "4", "vit_ssl4eo_13:0.01:0"])
    assert a.checkpoint_dir == tmp_path / "ck" and a.output_dir == tmp_path / "out"
    assert a.rank == 4 and a.alpha == lf.ALPHA and a.split == "random"
    d = lf.build_parser().parse_args(["vit_ssl4eo_13:0.01:0"])
    assert d.checkpoint_dir.parts[-2:] == ("checkpoints", "lora")
    with pytest.raises(ValueError):
        lf.build_model("r50_ssl4eo_13")


# ---------------------------------------------------------------- fine-tuning options
def test_finetune_defaults_and_split_option():
    pytest.importorskip("torch")
    pytest.importorskip("timm")
    pytest.importorskip("torchgeo")
    import finetune as ft
    assert ft.STEPS == 1500 and ft.SELECT_EVERY == 100
    a = ft.build_parser().parse_args(["--split", "spatial", "--steps", "10", "r50_ssl4eo_13:0.01:0"])
    assert (a.split, a.steps, a.select_every) == ("spatial", 10, ft.SELECT_EVERY)
    split = np.array([0, 0, 1, 2])
    tr, va, te = ft.split_indices("random", ["a", "b", "c", "d"], split)
    assert tr.tolist() == [0, 1] and va.tolist() == [2] and te.tolist() == [3]
    with pytest.raises(ValueError):
        ft.split_indices("other", [], split)


def test_split_indices_spatial_matches_list_order():
    pytest.importorskip("torch")
    pytest.importorskip("timm")
    pytest.importorskip("torchgeo")
    import finetune as ft
    meta = REPO / "data" / "cache" / "meta.npz"
    if not meta.exists() or not (REPO / "data" / "eurosat" / "eurosat-spatial-train.txt").exists():
        pytest.skip("cache or spatial lists absent")
    names = [str(n) for n in np.load(meta, allow_pickle=True)["names"]]
    tr, va, te = ft.split_indices("spatial", names, None)
    listed = [Path(x).stem for x in (REPO / "data" / "eurosat" / "eurosat-spatial-train.txt").read_text().split()]
    assert [names[i] for i in tr] == listed
    assert len(set(tr) | set(va) | set(te)) == len(tr) + len(va) + len(te) == 27000


def test_merge_rows_keeps_split_and_method(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("timm")
    pytest.importorskip("torchgeo")
    import csv
    import finetune as ft
    path = tmp_path / "runs.csv"
    base = {"backbone": "b", "fraction": 0.01, "seed": 0, "n_train_images": 163, "method": "finetune",
            "trainable_params": 1, "best_val_macro_f1": 0.5, "test_accuracy": 0.5,
            "test_macro_f1": 0.5, "train_sec": 1.0, "peak_vram_mb": 1.0}
    ft.merge_rows([{**base, "split": "random"}, {**base, "split": "spatial"}], path=path)
    ft.merge_rows([{**base, "split": "random", "test_accuracy": 0.9}], path=path)
    rows = list(csv.DictReader(open(path)))
    assert len(rows) == 2
    assert {r["split"]: r["test_accuracy"] for r in rows} == {"random": "0.9", "spatial": "0.5"}


# ---------------------------------------------------------------- Prithvi adapter
def test_prithvi_band_indices_follow_model_card():
    """Model card order: Blue, Green, Red, Narrow NIR, SWIR 1, SWIR 2 = B02, B03, B04, B8A, B11, B12.
    EuroSAT files store B8A last."""
    pytest.importorskip("torch")
    from models import prithvi as P
    assert P.EUROSAT_TO_PRITHVI == [1, 2, 3, 12, 10, 11]
    assert [EUROSAT_BAND_ORDER[i] for i in P.EUROSAT_TO_PRITHVI] == P.PRITHVI_BANDS_S2


def test_prithvi_adapter_selects_and_normalises():
    torch = pytest.importorskip("torch")
    from models import prithvi as P
    # band k of the input holds the constant 100 * (k + 1)
    x = torch.stack([torch.full((2, 64, 64), 100.0 * (k + 1)) for k in range(13)], dim=1)
    mean, std = [10.0, 20, 30, 40, 50, 60], [2.0, 4, 5, 8, 10, 20]
    out = P.eurosat_to_prithvi(x, P.PrithviNormalizer(mean, std), size=32)
    assert out.shape == (2, 6, 32, 32)
    expected_raw = [200.0, 300, 400, 1300, 1100, 1200]  # indices 1, 2, 3, 12, 10, 11
    for c in range(6):
        assert torch.allclose(out[:, c], torch.full_like(out[:, c], (expected_raw[c] - mean[c]) / std[c]))
    with pytest.raises(ValueError):
        P.eurosat_to_prithvi(x[:, :6], P.PrithviNormalizer(mean, std))


def _prithvi_snapshot():
    pytest.importorskip("torch")
    pytest.importorskip("einops")
    pytest.importorskip("huggingface_hub")
    from models import prithvi as P
    try:
        return P, P.snapshot_dir()
    except Exception:  # noqa: BLE001
        pytest.skip("Prithvi snapshot not downloaded")


def test_prithvi_config_matches_adapter():
    P, snap = _prithvi_snapshot()
    cfg = P.load_config(snap)
    assert cfg["bands"] == ["B02", "B03", "B04", "B05", "B06", "B07"]  # HLS names
    assert cfg["in_chans"] == 6 and len(cfg["mean"]) == len(cfg["std"]) == 6


def test_prithvi_forward_smoke_random_input():
    torch = pytest.importorskip("torch")
    P, snap = _prithvi_snapshot()
    if not (snap / P.PRITHVI_WEIGHTS).exists():
        pytest.skip("weights absent")
    model, norm, report = P.build_prithvi(snap)
    assert report["unexpected"] == [] and report["missing"] == ["pos_embed"]
    x = P.eurosat_to_prithvi(torch.randint(0, 4000, (2, 13, 64, 64)).float(), norm)
    f = model(x)
    assert f.shape == (2, model.feature_dim) and bool(torch.isfinite(f).all())


# ---------------------------------------------------------------- GEO-Bench loader
def _write_sample(path, values, label):
    h5py = pytest.importorskip("h5py")
    from datasets import geobench_eurosat as G
    with h5py.File(path, "w") as f:
        for key, v in zip(G.POSITIONAL_BAND_KEYS, values):
            f.create_dataset(key, data=np.full((64, 64), v, dtype=np.uint16))
        f.attrs["pickle"] = str(pickle.dumps({"label": label}))


def test_geobench_read_sample_and_split(tmp_path):
    pytest.importorskip("h5py")
    from datasets import geobench_eurosat as G
    _write_sample(tmp_path / "id_1.hdf5", list(range(13)), 3)
    x, lab = G.read_sample(tmp_path / "id_1.hdf5")
    assert x.shape == (13, 64, 64) and lab == 3
    assert x[:, 0, 0].tolist() == [float(i) for i in range(13)]


def test_geobench_class_map_covers_repository_classes():
    from constants import CLASSES
    from datasets import geobench_eurosat as G
    assert sorted(G.CLASS_NAME_MAP.values()) == sorted(CLASSES)


def test_geobench_unpickler_does_not_execute_code():
    from datasets import geobench_eurosat as G

    class Evil:
        def __reduce__(self):
            import os
            return (os.system, ("echo should-not-run",))

    out = G._safe_loads(pickle.dumps({"label": 1, "x": Evil()}))
    assert out["label"] == 1 and not isinstance(out["x"], int)


def test_geobench_band_order_check_detects_swap():
    from datasets import geobench_eurosat as G
    ref = np.stack([np.full((4, 64, 64), v) for v in
                    [1400, 1100, 1000, 900, 1200, 2000, 2400, 2300, 700, 12, 1800, 1100, 2600]],
                   axis=1).astype(np.float64)
    assert G.check_band_order(ref.astype(np.float32), ref)["ok"]
    swapped = ref[:, [0, 1, 2, 3, 4, 5, 6, 7, 12, 8, 9, 10, 11]]
    assert not G.check_band_order(swapped.astype(np.float32), ref)["ok"]


def test_geobench_eval_summary():
    pytest.importorskip("torch")
    pytest.importorskip("timm")
    pytest.importorskip("torchgeo")
    import geobench_eval as E
    runs = [{"backbone": "b", "fraction": 0.01, "test_accuracy": a} for a in (0.5, 0.7)]
    s = E.summarise(runs)
    assert s[0]["n_seeds"] == 2 and abs(s[0]["test_accuracy_mean"] - 0.6) < 1e-9


def test_planned_scripts_write_no_files_on_import(tmp_path):
    """Importing the new scripts must not create result files."""
    pytest.importorskip("torch")
    pytest.importorskip("timm")
    pytest.importorskip("torchgeo")
    before = sorted(p.name for p in (REPO / "results").glob("*")) if (REPO / "results").exists() else []
    import geobench_eval  # noqa: F401
    import prithvi_probe  # noqa: F401
    after = sorted(p.name for p in (REPO / "results").glob("*")) if (REPO / "results").exists() else []
    assert before == after
