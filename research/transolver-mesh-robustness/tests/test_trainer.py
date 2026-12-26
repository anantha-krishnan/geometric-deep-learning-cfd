"""Exercise the full trainer lifecycle on small variable-size CPU meshes."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from data.dataset import AirfoilMeshDataset, collate_airfoil_batch
from data.hdf5_io import AirfoilSample
from data.normalization import AirfoilNormalizer
from models.transolver import AirfoilTransolver, TransolverConfig
from physics.se2_features import SE2_FEATURE_DIM, SE2FeatureNormalizer

from train import TrainConfig, run_training, trainer


@pytest.fixture(autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _sample(sample_id: str, nodes: int, offset: float) -> AirfoilSample:
    x = np.arange(nodes, dtype=np.float64)
    return AirfoilSample(
        sample_id=sample_id,
        fidelity_id="07",
        fidelity_raw=0.25,  # Training and validation must use fixed conditioning.
        coords=np.column_stack((x + offset, x % 2)),
        u_in=np.column_stack((x + 2, x + 3)),
        sdf=(x + 1)[:, None],
        normals=np.column_stack((np.zeros_like(x), np.ones_like(x))),
        on_surface=(x % 2 == 0).astype(np.float64)[:, None],
        u=np.column_stack((x + 10 + offset, -x - 3)),
        p=(3 * x + 20)[:, None],
        wss=np.column_stack((x + 1, x - 2)),
        connectivity=np.arange(nodes - 2, dtype=np.int64)[:, None] + np.arange(3),
        aero_line_connectivity=np.empty((0, 2), dtype=np.int64),
        aero_line_length=np.empty(0),
        aero_line_normals=np.empty((0, 2)),
        aero_to_internal=np.empty(0, dtype=np.int64),
        cd_openfoam=0.1,
        cl_openfoam=1.0,
        metadata_json={},
        coeff_ref_json=None,
        raw_keys=[],
        raw_dtypes={},
    )


@pytest.fixture
def samples() -> tuple[list[AirfoilSample], list[AirfoilSample]]:
    # Five cases at batch_size=2 put the step-4 restart mid-epoch.
    return (
        [_sample(f"train-{i}", 4 + i, float(i)) for i in range(5)],
        [_sample("val-a", 4, 20.0), _sample("val-b", 7, 40.0)],
    )


@pytest.fixture
def config() -> TrainConfig:
    return TrainConfig(
        total_steps=4, eval_every=2, log_every=1, device="cpu", use_bf16=False
    )


@pytest.fixture
def model_config() -> TransolverConfig:
    return TransolverConfig(
        num_layers=2,
        hidden_dim=16,
        num_heads=2,
        slice_num=8,
        gradient_checkpointing=True,
        dropout=0.1,
    )


def _history(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (path / "history.jsonl").read_text(encoding="utf-8").splitlines()
    ]


def test_stage4_cli_exposes_model_arguments() -> None:
    script = (
        Path(__file__).resolve().parents[1] / "scripts" / "stage4_train_baseline.py"
    )
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--use-area-quadrature" in result.stdout
    assert "--use-se2-features" in result.stdout
    assert "--quadrature-eps" in result.stdout
    assert "--quadrature-sdf-beta" in result.stdout
    assert "--quadrature-sdf-delta" in result.stdout
    assert "--coord-scale" in result.stdout


def test_training_persists_coord_scale(tmp_path, samples, config, model_config):
    train, val = samples
    config = replace(config, coord_scale=250.0, total_steps=1)
    with patch.object(
        trainer,
        "TransolverConfig",
        side_effect=lambda **kwargs: replace(model_config, **kwargs),
    ):
        record = run_training(config, train[:1], val[:1], tmp_path)

    assert record["status"] == "completed"
    best = torch.load(
        tmp_path / "best_checkpoint.pt", map_location="cpu", weights_only=True
    )
    saved_record = json.loads(
        (tmp_path / "run_record.json").read_text(encoding="utf-8")
    )
    assert best["model_config"]["coord_scale"] == 250.0
    assert saved_record["model_config"]["coord_scale"] == 250.0


@pytest.mark.parametrize("coord_scale", [0.0, -1.0, float("nan"), float("inf")])
def test_training_rejects_invalid_coord_scale(tmp_path, samples, config, coord_scale):
    train, val = samples
    with pytest.raises(ValueError, match="coord_scale"):
        run_training(replace(config, coord_scale=coord_scale), train, val, tmp_path)


def test_training_and_validation_forward_weights_with_quadrature(
    tmp_path, samples, config, model_config
):
    train, val = samples
    config = replace(config, use_area_quadrature=True, quadrature_eps=1e-12)
    forward = AirfoilTransolver.forward
    modes = set()

    def spy_forward(self, coords, features, node_mask, fidelity, *, node_weights):
        assert node_weights.dtype == torch.float32
        assert node_weights.device == coords.device
        assert node_weights.shape == node_mask.shape
        assert (node_weights[~node_mask] == 0.0).all()
        torch.testing.assert_close(
            node_weights.sum(dim=1), torch.ones_like(coords[:, 0, 0])
        )
        modes.add(self.training)
        return forward(
            self, coords, features, node_mask, fidelity, node_weights=node_weights
        )

    with (
        patch.object(
            trainer,
            "TransolverConfig",
            side_effect=lambda **kwargs: replace(model_config, **kwargs),
        ),
        patch.object(AirfoilTransolver, "forward", spy_forward),
    ):
        record = run_training(config, train, val, tmp_path)
    assert record["status"] == "completed"
    assert record["model_config"]["use_area_quadrature"] is True
    assert record["model_config"]["quadrature_eps"] == config.quadrature_eps
    assert modes == {True, False}


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {"use_area_quadrature": False, "quadrature_sdf_beta": 1.0},
            "use_area_quadrature",
        ),
        *[
            ({"quadrature_sdf_beta": value}, "quadrature_sdf_beta")
            for value in (-1.0, float("nan"), float("inf"))
        ],
        *[
            ({"quadrature_sdf_delta": value}, "quadrature_sdf_delta")
            for value in (0.0, -1.0, float("nan"), float("inf"))
        ],
    ],
)
def test_train_config_rejects_invalid_sdf_quadrature(kwargs, match):
    with pytest.raises(ValueError, match=match):
        TrainConfig(**kwargs)


def test_training_persists_sdf_quadrature_and_reloads_identically(
    tmp_path, samples, config, model_config
):
    train, val = samples
    config = replace(
        config,
        total_steps=1,
        use_area_quadrature=True,
        quadrature_sdf_beta=1.0,
        quadrature_sdf_delta=1e-4,
    )
    # The four-node training and validation meshes each have two equal-area
    # triangles; the two middle nodes receive twice the area of the endpoints.
    sdf = np.array([-1.0, 0.0, 1.0, 2.0])[:, None]
    train_sample = replace(train[0], sdf=sdf)
    val_sample = replace(val[0], sdf=sdf)
    expected = torch.tensor([1 / 1e-4, 2 / 1e-4, 2 / 1.0001, 1 / 2.0001])
    expected /= expected.sum()
    forward = AirfoilTransolver.forward
    modes = set()

    def spy_forward(self, coords, features, node_mask, fidelity, *, node_weights):
        torch.testing.assert_close(node_weights, expected[None])
        modes.add(self.training)
        return forward(
            self, coords, features, node_mask, fidelity, node_weights=node_weights
        )

    with patch.object(AirfoilTransolver, "forward", spy_forward):
        record = run_training(
            config,
            [train_sample],
            [val_sample],
            tmp_path,
            replace(model_config, use_area_quadrature=True),
        )

    best = torch.load(
        tmp_path / "best_checkpoint.pt", map_location="cpu", weights_only=True
    )
    saved_record = json.loads(
        (tmp_path / "run_record.json").read_text(encoding="utf-8")
    )
    assert record["status"] == "completed"
    assert modes == {True, False}
    assert saved_record["reloaded_val_total_loss"] == best["best_val_loss"]
    assert saved_record["reload_abs_diff"] == 0.0
    for saved_config in (best["config"], saved_record["config"]):
        assert saved_config["quadrature_sdf_beta"] == 1.0
        assert saved_config["quadrature_sdf_delta"] == 1e-4
        assert TrainConfig(**saved_config) == config


def _se2_sample(sample_id: str, nodes: int, offset: float) -> AirfoilSample:
    sample = _sample(sample_id, nodes, offset)
    wall = np.arange(3, dtype=np.int64)
    coords = sample.coords.copy()
    coords[wall] = np.array([[0.0, 0.0], [0.24, 0.16], [1.3, 0.03]]) + [offset, 0.0]
    lines = np.column_stack((wall, np.roll(wall, -1)))
    edges = coords[lines[:, 1]] - coords[lines[:, 0]]
    lengths = np.linalg.norm(edges, axis=1)
    return replace(
        sample,
        coords=coords,
        u_in=np.tile([4.0 + offset, 1.0], (nodes, 1)),
        sdf=np.where(np.arange(nodes)[:, None] < 3, 0.0, sample.sdf),
        on_surface=(np.arange(nodes)[:, None] < 3).astype(np.float64),
        aero_to_internal=wall,
        aero_line_connectivity=lines,
        aero_line_length=lengths,
        aero_line_normals=np.column_stack((edges[:, 1], -edges[:, 0]))
        / lengths[:, None],
    )


def test_se2_training_reloads_and_predicts_equivariantly(
    tmp_path, config, model_config, monkeypatch
):
    train = [_se2_sample("train-a", 5, 0.0), _se2_sample("train-b", 7, 0.5)]
    sample = _se2_sample("val", 6, 1.0)
    val = [sample]
    config = replace(
        config, use_se2_features=True, use_area_quadrature=True, quadrature_sdf_beta=1.0
    )
    # Check the default model-config wiring without instantiating the production model.
    with patch.object(
        trainer,
        "TransolverConfig",
        side_effect=lambda **kwargs: replace(model_config, **kwargs),
    ):
        record = run_training(config, train, val, tmp_path)

    assert record["status"] == "completed"
    assert record["step"] == 4
    assert record["reload_abs_diff"] < 1e-5
    se2_path = tmp_path / "se2_normalizer.json"
    assert Path(record["artifact_paths"]["se2_normalizer"]) == se2_path
    se2_normalizer = SE2FeatureNormalizer.load_json(se2_path)
    assert se2_normalizer.to_dict() == SE2FeatureNormalizer.fit(train).to_dict()

    with patch.object(
        SE2FeatureNormalizer,
        "fit",
        side_effect=AssertionError("unexpected fit on resume"),
    ):
        resumed = run_training(config, train, val, tmp_path, resume=True)
    assert resumed["status"] == "completed"
    assert resumed["reload_abs_diff"] < 1e-5

    best = torch.load(
        tmp_path / "best_checkpoint.pt", map_location="cpu", weights_only=True
    )
    cfg = TransolverConfig(**best["model_config"])
    assert cfg.use_se2_features and cfg.use_area_quadrature
    assert cfg.feature_dim == SE2_FEATURE_DIM
    model = AirfoilTransolver(cfg).eval()
    model.load_state_dict(best["model"])

    legacy_normalizer = AirfoilNormalizer.load_json(tmp_path / "normalizer.json")
    dataset = AirfoilMeshDataset(
        train, legacy_normalizer, se2_normalizer=se2_normalizer
    )
    batch = collate_airfoil_batch([dataset[0], dataset[1]])
    assert batch["rot_lab_to_wind"].shape == (2, 2, 2)
    for i, case in enumerate(train):
        expected_targets = np.concatenate([case.u, case.p, case.wss], axis=-1)
        np.testing.assert_array_equal(
            batch["targets_phys"][i, : len(case.coords)], expected_targets
        )
    assert (batch["targets_phys"][~batch["node_mask"]] == 0).all()

    angle = np.deg2rad(37.0)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s], [s, c]])
    transformed = replace(
        sample,
        coords=sample.coords @ rotation.T + [10.5, -4.2],
        u_in=sample.u_in @ rotation.T,
        normals=sample.normals @ rotation.T,
        u=sample.u @ rotation.T,
        wss=sample.wss @ rotation.T,
        aero_line_normals=sample.aero_line_normals @ rotation.T,
    )
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from stage5_evaluate_baseline import predict_physical_fields

    predictions = [
        predict_physical_fields(
            model,
            case,
            se2_normalizer,
            config.fixed_fidelity,
            torch.device("cpu"),
            False,
            quadrature_sdf_beta=config.quadrature_sdf_beta,
            quadrature_sdf_delta=config.quadrature_sdf_delta,
        )
        for case in (sample, transformed)
    ]
    pred, transformed_pred = predictions
    expected = np.column_stack(
        (pred[:, :2] @ rotation.T, pred[:, 2], pred[:, 3:] @ rotation.T)
    )
    assert np.linalg.norm(transformed_pred - expected) < 1e-4


def test_training_artifacts_and_extended_resume(
    tmp_path, samples, config, model_config
):
    train, val = samples
    record = run_training(config, train, val, tmp_path, model_config)

    for name in (
        "normalizer.json",
        "history.jsonl",
        "best_checkpoint.pt",
        "latest_checkpoint.pt",
        "run_record.json",
    ):
        assert (tmp_path / name).is_file()
    assert record == json.loads(
        (tmp_path / "run_record.json").read_text(encoding="utf-8")
    )
    assert record["status"] == "completed"
    assert record["step"] == 4
    assert record["reload_abs_diff"] < 1e-5
    assert record["hardware"]["device"] == "cpu"
    assert record["peak_vram_gib"] == 0
    normalizer_path = tmp_path / "normalizer.json"
    saved_normalizer = normalizer_path.read_bytes()
    assert (
        AirfoilNormalizer.load_json(normalizer_path).to_dict()
        == AirfoilNormalizer.fit(train).to_dict()
    )
    before = _history(tmp_path)
    assert [row["step"] for row in before if row["event"] == "val"] == [2, 4]
    assert record["best_val_loss"] == min(
        row["val_total_loss"] for row in before if row["event"] == "val"
    )

    # Force the resumed training to use the serialized normalizer, not refit it.
    with patch.object(
        AirfoilNormalizer, "fit", side_effect=AssertionError("unexpected fit")
    ):
        resumed = run_training(
            replace(config, total_steps=6), train, val, tmp_path, resume=True
        )
    latest = torch.load(
        tmp_path / "latest_checkpoint.pt", map_location="cpu", weights_only=True
    )
    assert resumed["status"] == "completed"
    assert resumed["reload_abs_diff"] < 1e-5
    assert resumed["best_val_loss"] <= record["best_val_loss"]
    assert resumed["started_at"] == record["started_at"]
    assert resumed["step"] == latest["step"] == latest["scheduler"]["last_epoch"] == 6
    assert latest["scheduler"]["total_steps"] == 6
    after = _history(tmp_path)
    assert after[: len(before)] == before
    assert [(row["event"], row["step"]) for row in after[len(before) :]] == [
        ("train", 5),
        ("train", 6),
        ("val", 6),
    ]
    assert resumed["best_val_loss"] == min(
        row["val_total_loss"] for row in after if row["event"] == "val"
    )
    assert normalizer_path.read_bytes() == saved_normalizer
    assert not list(tmp_path.glob("*.tmp"))


def test_same_budget_resume_matches_uninterrupted_run(
    tmp_path, samples, config, model_config
):
    train, val = samples
    full_dir, resume_dir = tmp_path / "full", tmp_path / "resumed"
    full_record = run_training(config, train, val, full_dir, model_config)
    original_step = trainer._train_step
    calls = 0

    def stop_after_checkpoint(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls > 2:
            raise InterruptedError("simulated interruption")
        return original_step(*args, **kwargs)

    with (
        patch.object(trainer, "_train_step", side_effect=stop_after_checkpoint),
        pytest.raises(InterruptedError, match="simulated interruption"),
    ):
        run_training(config, train, val, resume_dir, model_config)
    # Also model an interruption before latest was promoted to best.
    (resume_dir / "best_checkpoint.pt").unlink()
    # Older Stage 4 checkpoints lack S1 and quadrature keys and the training coord_scale.
    latest_path = resume_dir / "latest_checkpoint.pt"
    legacy = torch.load(latest_path, map_location="cpu", weights_only=True)
    for key in ("config", "model_config"):
        legacy[key].pop("use_area_quadrature", None)
        legacy[key].pop("quadrature_eps", None)
        legacy[key].pop("use_se2_features", None)
    legacy["config"].pop("coord_scale")
    legacy["config"].pop("quadrature_sdf_beta")
    legacy["config"].pop("quadrature_sdf_delta")
    torch.save(legacy, latest_path)
    resumed = run_training(config, train, val, resume_dir, resume=True)
    assert resumed["status"] == "completed"
    assert (resumed["best_step"], resumed["best_val_loss"]) == (
        full_record["best_step"],
        full_record["best_val_loss"],
    )
    full = torch.load(
        full_dir / "latest_checkpoint.pt", map_location="cpu", weights_only=True
    )
    replay = torch.load(
        resume_dir / "latest_checkpoint.pt", map_location="cpu", weights_only=True
    )
    assert replay["scheduler"] == full["scheduler"]
    torch.testing.assert_close(replay["model"], full["model"], atol=0, rtol=0)


@pytest.mark.parametrize("phase", ["train loss", "train gradient", "validation loss"])
def test_nonfinite_values_stop_training(tmp_path, samples, config, model_config, phase):
    train, val = samples
    if phase == "train loss":
        train = [replace(sample, p=np.full_like(sample.p, np.nan)) for sample in train]
    if phase == "validation loss":
        val = [replace(sample, p=np.full_like(sample.p, np.inf)) for sample in val]
    if phase == "train gradient":
        with patch.object(
            torch.nn.utils, "clip_grad_norm_", return_value=torch.tensor(torch.inf)
        ):
            record = run_training(config, train, val, tmp_path, model_config)
        assert "Gradient norm" in record["failure_reason"]
    else:
        record = run_training(config, train, val, tmp_path, model_config)
        assert "total_loss" in record["failure_reason"]
    assert record["status"] == "failed_nonfinite"
    assert record["step"] == (2 if phase == "validation loss" else 0)
    assert record["failed_step"] == (2 if phase == "validation loss" else 1)
    assert not (tmp_path / "latest_checkpoint.pt").exists()
    assert record == json.loads(
        (tmp_path / "run_record.json").read_text(encoding="utf-8")
    )
