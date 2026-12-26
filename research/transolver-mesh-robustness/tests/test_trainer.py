"""Exercise the full trainer lifecycle on small variable-size CPU meshes."""

import hashlib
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
from physics.dimensionless import (
    RE_PHYSICAL_REL_TOL,
    REFERENCE_KINEMATIC_VISCOSITY_M2_S,
    S2_CONTINUOUS_CHANNEL_INDICES,
    S2_FEATURE_NAMES,
    S2_SCHEMA_VERSION,
    S2DimensionlessNormalizer,
    build_dimensionless_features,
    dimensionless_wind_targets,
    dimensionless_wind_to_lab,
    physical_reynolds_from_speed,
    rotate_dimensionless_targets_to_lab,
    validate_sample_reynolds,
)
from physics.quadrature import nodal_area_weights, sdf_compensated_area_weights
from physics.se2_features import (
    SE2_FEATURE_DIM,
    SE2_FEATURE_NAMES,
    SE2FeatureNormalizer,
    build_se2_features,
)

from physics import dimensionless
from train import AirfoilRelL2Loss, TrainConfig, run_training, trainer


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
    u_inf = float(np.linalg.norm([4.0 + offset, 1.0]))
    reynolds = u_inf / REFERENCE_KINEMATIC_VISCOSITY_M2_S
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
        metadata_json={
            "simulation_params": {
                "Uinf": u_inf,
                "reynolds": reynolds,
                "nu": REFERENCE_KINEMATIC_VISCOSITY_M2_S,
            }
        },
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

    latest_path = tmp_path / "latest_checkpoint.pt"
    legacy_s1 = torch.load(latest_path, map_location="cpu", weights_only=True)
    legacy_s1["config"].pop("use_dimensionless_physics")
    torch.save(legacy_s1, latest_path)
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


def test_s2_fixed_re_speed_scaling_and_schema_separation(monkeypatch):
    sample = _se2_sample("fixed-re", 6, 0.0)
    base_re = float(sample.metadata_json["simulation_params"]["reynolds"])
    base_nu = REFERENCE_KINEMATIC_VISCOSITY_M2_S
    normalizer = S2DimensionlessNormalizer.fit([sample])
    base_features = build_dimensionless_features(sample)
    base_targets = dimensionless_wind_targets(sample)
    base_decoded = dimensionless_wind_to_lab(sample, base_targets)
    np.testing.assert_allclose(
        base_decoded,
        np.concatenate((sample.u, sample.p, sample.wss), axis=1),
        atol=1e-12,
        rtol=1e-12,
    )
    model = AirfoilTransolver(
        TransolverConfig(
            feature_dim=SE2_FEATURE_DIM,
            use_se2_features=True,
            num_layers=2,
            hidden_dim=16,
            num_heads=2,
            slice_num=8,
            use_area_quadrature=True,
        )
    ).eval()
    coords = torch.from_numpy(sample.coords.astype(np.float32)).unsqueeze(0)
    mask = torch.ones(coords.shape[:2], dtype=torch.bool)
    fidelity = torch.tensor([[0.7]])
    model_features = torch.from_numpy(
        normalizer.normalize_features(base_features)
    ).unsqueeze(0)
    weights = sdf_compensated_area_weights(
        sample.coords, sample.connectivity, sample.sdf, beta=1.0, delta=1e-4
    )
    weights = torch.from_numpy((weights / weights.sum()).astype(np.float32)).unsqueeze(
        0
    )
    with torch.no_grad():
        base_prediction = model(
            coords, model_features, mask, fidelity, node_weights=weights
        )
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from stage5_evaluate_baseline import predict_physical_fields

    base_inference = predict_physical_fields(
        model,
        sample,
        normalizer,
        0.7,
        torch.device("cpu"),
        False,
        quadrature_sdf_beta=1.0,
        quadrature_sdf_delta=1e-4,
    )
    expected_inference = dimensionless_wind_to_lab(
        sample,
        normalizer.denormalize_targets(base_prediction[0]).numpy(),
    )
    np.testing.assert_allclose(base_inference, expected_inference, atol=1e-5, rtol=1e-6)
    base_predicted_dimless = normalizer.denormalize_targets(base_prediction[0]).numpy()
    base_predicted_lab = dimensionless_wind_to_lab(sample, base_predicted_dimless)

    for factor in (0.5, 1.0, 1.75):
        scaled = replace(
            sample,
            u_in=sample.u_in * factor,
            u=sample.u * factor,
            p=sample.p * factor**2,
            wss=sample.wss * factor**2,
            metadata_json={
                "simulation_params": {
                    "Uinf": float(np.linalg.norm(sample.u_in[0]) * factor),
                    "reynolds": base_re,
                    "nu": base_nu * factor,
                }
            },
        )
        monkeypatch.setattr(
            dimensionless, "REFERENCE_KINEMATIC_VISCOSITY_M2_S", base_nu * factor
        )
        re_value, u_inf = validate_sample_reynolds(scaled, expected_reynolds=base_re)
        sim = scaled.metadata_json["simulation_params"]
        assert np.isclose(u_inf / float(sim["nu"]), re_value, rtol=1e-12)
        assert re_value == base_re
        assert np.isclose(u_inf, np.linalg.norm(sample.u_in[0]) * factor)
        scaled_features = build_dimensionless_features(scaled)
        scaled_targets = dimensionless_wind_targets(scaled)
        np.testing.assert_allclose(scaled_features, base_features, atol=1e-6, rtol=0)
        np.testing.assert_allclose(scaled_targets, base_targets, atol=1e-12, rtol=1e-12)
        scaled_model_features = torch.from_numpy(
            normalizer.normalize_features(scaled_features)
        ).unsqueeze(0)
        torch.testing.assert_close(
            scaled_model_features, model_features, atol=1e-6, rtol=0
        )
        with torch.no_grad():
            scaled_prediction = model(
                coords,
                scaled_model_features,
                mask,
                fidelity,
                node_weights=weights,
            )
        torch.testing.assert_close(
            scaled_prediction, base_prediction, atol=1e-5, rtol=0
        )
        decoded = dimensionless_wind_to_lab(scaled, scaled_targets)
        np.testing.assert_allclose(
            decoded[:, :2], base_decoded[:, :2] * factor, atol=1e-12, rtol=1e-12
        )
        np.testing.assert_allclose(
            decoded[:, 2], base_decoded[:, 2] * factor**2, atol=1e-12, rtol=1e-12
        )
        np.testing.assert_allclose(
            decoded[:, 3:], base_decoded[:, 3:] * factor**2, atol=1e-12, rtol=1e-12
        )
        predicted_dimless = normalizer.denormalize_targets(scaled_prediction[0]).numpy()
        predicted_lab = dimensionless_wind_to_lab(scaled, predicted_dimless)
        np.testing.assert_allclose(
            predicted_lab[:, :2],
            base_predicted_lab[:, :2] * factor,
            atol=1e-4,
            rtol=1e-5,
        )
        np.testing.assert_allclose(
            predicted_lab[:, 2:],
            base_predicted_lab[:, 2:] * factor**2,
            atol=1e-4,
            rtol=1e-5,
        )
        scaled_inference = predict_physical_fields(
            model,
            scaled,
            normalizer,
            0.7,
            torch.device("cpu"),
            False,
            quadrature_sdf_beta=1.0,
            quadrature_sdf_delta=1e-4,
        )
        np.testing.assert_allclose(
            scaled_inference[:, :2],
            base_inference[:, :2] * factor,
            atol=1e-4,
            rtol=1e-5,
        )
        np.testing.assert_allclose(
            scaled_inference[:, 2:],
            base_inference[:, 2:] * factor**2,
            atol=1e-4,
            rtol=1e-5,
        )
    monkeypatch.setattr(dimensionless, "REFERENCE_KINEMATIC_VISCOSITY_M2_S", base_nu)
    saved = normalizer.to_dict()
    assert saved["mode"] == "s2_buckingham_pi"
    assert saved["schema_version"] == S2_SCHEMA_VERSION == 3
    assert saved["feature_names"] == list(S2_FEATURE_NAMES)
    assert saved["feature_channel_15"] == "log_physical_reynolds"
    assert saved["continuous_channel_indices"] == list(S2_CONTINUOUS_CHANNEL_INDICES)
    with pytest.raises(ValueError, match="schema"):
        S2DimensionlessNormalizer.from_dict({**saved, "mode": "s1_se2"})
    with pytest.raises(ValueError, match="channel layout"):
        S2DimensionlessNormalizer.from_dict(
            {**saved, "feature_names": list(SE2_FEATURE_NAMES)}
        )
    with pytest.raises(ValueError, match="channel layout"):
        S2DimensionlessNormalizer.from_dict(
            {**saved, "continuous_channel_indices": [0, 1, 2, 3, 4]}
        )
    with pytest.raises(ValueError, match="schema-tagged"):
        SE2FeatureNormalizer.from_dict(saved)
    with pytest.raises(ValueError, match="Re metadata disagrees with manifest"):
        validate_sample_reynolds(sample, expected_reynolds=2_500_001.0)
    speed = float(np.linalg.norm(sample.u_in[0]))
    derived_re = physical_reynolds_from_speed(speed)
    rounded_reported_re = derived_re * (1.0 + 0.75 * RE_PHYSICAL_REL_TOL)
    rounded = replace(
        sample,
        metadata_json={
            "simulation_params": {
                "Uinf": speed,
                "reynolds": rounded_reported_re,
                "nu": REFERENCE_KINEMATIC_VISCOSITY_M2_S,
            }
        },
    )
    rounded_features = build_dimensionless_features(rounded)
    assert np.isclose(rounded_features[0, 15], np.log(derived_re), rtol=0.0, atol=1e-6)
    assert not np.isclose(
        rounded_features[0, 15], np.log(rounded_reported_re), rtol=0.0, atol=1e-7
    )
    bad_relation = replace(
        sample,
        u_in=sample.u_in * 1.5,
        metadata_json={
            "simulation_params": {
                "Uinf": float(np.linalg.norm(sample.u_in[0]) * 1.5),
                "reynolds": base_re,
                "nu": base_nu,
            }
        },
    )
    with pytest.raises(ValueError, match="U_inf\\*c/nu"):
        validate_sample_reynolds(
            bad_relation,
            expected_reynolds=base_re,
            expected_u_inf=float(np.linalg.norm(sample.u_in[0]) * 1.5),
        )


def test_s2_training_uses_train_only_stats_and_reloads_exactly(
    tmp_path, config, model_config
):
    train = [_se2_sample("s2-train-a", 5, 0.0), _se2_sample("s2-train-b", 7, 0.5)]
    val = [_se2_sample("s2-val", 6, 1.0)]
    config = replace(
        config,
        total_steps=2,
        eval_every=1,
        use_area_quadrature=True,
        quadrature_sdf_beta=1.0,
        use_se2_features=True,
        use_dimensionless_physics=True,
    )
    model_config = replace(
        model_config,
        use_area_quadrature=True,
        use_se2_features=True,
        feature_dim=SE2_FEATURE_DIM,
    )
    record = run_training(config, train, val, tmp_path, model_config)
    saved = S2DimensionlessNormalizer.load_json(tmp_path / "s2_normalizer.json")
    expected = S2DimensionlessNormalizer.fit(train)
    assert record["status"] == "completed"
    assert record["reload_abs_diff"] < 1e-5
    assert saved.to_dict() == expected.to_dict()
    assert saved.to_dict() != S2DimensionlessNormalizer.fit([*train, *val]).to_dict()
    source_hashes = record["manifest_meta"]["python_source_sha256"]
    assert list(source_hashes) == sorted(source_hashes)
    assert source_hashes == trainer.python_source_sha256_map()

    best = torch.load(
        tmp_path / "best_checkpoint.pt", map_location="cpu", weights_only=True
    )
    assert best["manifest_meta"]["python_source_sha256"] == source_hashes
    saved_normalizer_bytes = (tmp_path / "s2_normalizer.json").read_bytes()
    normalizer_sha256 = hashlib.sha256(saved_normalizer_bytes).hexdigest()
    assert best["s2_normalizer_sha256"] == normalizer_sha256
    assert record["s2_normalizer_sha256"] == normalizer_sha256
    model = AirfoilTransolver(TransolverConfig(**best["model_config"])).eval()
    model.load_state_dict(best["model"], strict=True)
    legacy = AirfoilNormalizer.load_json(tmp_path / "normalizer.json")
    item = AirfoilMeshDataset(
        val,
        legacy,
        fixed_fidelity=config.fixed_fidelity,
        quadrature_sdf_beta=config.quadrature_sdf_beta,
        quadrature_sdf_delta=config.quadrature_sdf_delta,
        s2_normalizer=saved,
    )[0]
    batch = collate_airfoil_batch([item])
    with torch.no_grad():
        prediction = model(
            batch["coords"],
            batch["features"],
            batch["node_mask"],
            batch["fidelity"],
            node_weights=batch["node_weights"],
        )
    dimensionless = saved.denormalize_targets(prediction)
    duplicate = AirfoilTransolver(TransolverConfig(**best["model_config"])).eval()
    duplicate.load_state_dict(best["model"], strict=True)
    with torch.no_grad():
        duplicate_prediction = duplicate(
            batch["coords"],
            batch["features"],
            batch["node_mask"],
            batch["fidelity"],
            node_weights=batch["node_weights"],
        )
    torch.testing.assert_close(prediction, duplicate_prediction, atol=0, rtol=0)
    assert torch.isfinite(dimensionless).all()
    assert np.isfinite(
        dimensionless_wind_to_lab(
            val[0], saved.denormalize_targets_np(prediction[0].numpy())
        )
    ).all()

    (tmp_path / "s2_normalizer.json").write_bytes(saved_normalizer_bytes + b" ")
    with pytest.raises(ValueError, match="normalizer digest"):
        run_training(config, train, val, tmp_path, model_config, resume=True)
    (tmp_path / "s2_normalizer.json").write_bytes(saved_normalizer_bytes)
    with patch.object(
        S2DimensionlessNormalizer, "fit", side_effect=AssertionError("unexpected fit")
    ):
        resumed = run_training(config, train, val, tmp_path, model_config, resume=True)
    assert resumed["status"] == "completed"
    assert resumed["reload_abs_diff"] < 1e-5
    assert (
        S2DimensionlessNormalizer.load_json(tmp_path / "s2_normalizer.json").to_dict()
        == saved.to_dict()
    )


def test_s2_loss_denormalizes_and_rotates_wind_vectors_to_lab_axes(
    config, model_config
):
    samples = [_se2_sample("s2-loss-a", 5, 0.0), _se2_sample("s2-loss-b", 7, 0.5)]
    assert np.all(np.abs(samples[0].u_in[:, 1]) > 0.0)
    legacy = AirfoilNormalizer.fit(samples)
    normalizer = S2DimensionlessNormalizer.fit(samples)
    batch = collate_airfoil_batch(
        [
            AirfoilMeshDataset(
                samples,
                legacy,
                s2_normalizer=normalizer,
            )[index]
            for index in range(len(samples))
        ]
    )
    model = AirfoilTransolver(
        replace(model_config, use_se2_features=True, feature_dim=SE2_FEATURE_DIM)
    )
    pred_norm = torch.full_like(batch["targets"], 0.2, requires_grad=True)
    with patch.object(AirfoilTransolver, "forward", return_value=pred_norm):
        actual, _ = trainer._batch_loss(
            model,
            batch,
            AirfoilRelL2Loss(),
            legacy,
            torch.device("cpu"),
            False,
            s2_normalizer=normalizer,
        )
    prediction_dimensionless = normalizer.denormalize_targets(pred_norm)
    rotation = batch["rot_lab_to_wind"]
    prediction_lab = rotate_dimensionless_targets_to_lab(
        prediction_dimensionless, rotation
    )
    target_lab = rotate_dimensionless_targets_to_lab(
        batch["targets_dimensionless"], rotation
    )
    expected, _ = AirfoilRelL2Loss().forward_physical(
        prediction_lab,
        target_lab,
        batch["on_surface"],
        batch["node_mask"],
    )
    wind_axis_loss, _ = AirfoilRelL2Loss().forward_physical(
        prediction_dimensionless,
        batch["targets_dimensionless"],
        batch["on_surface"],
        batch["node_mask"],
    )
    torch.testing.assert_close(actual, expected)
    assert not torch.isclose(actual, wind_axis_loss)
    actual.backward()
    assert pred_norm.grad is not None
    assert torch.isfinite(pred_norm.grad).all()
    assert pred_norm.grad[~batch["node_mask"]].count_nonzero() == 0
    assert pred_norm.grad[batch["node_mask"]].abs().sum() > 0


def test_existing_s1_checkpoint_predictor_parity(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    run_dir = root / "artifacts" / "stage8_s1" / "s1_se2_h3_lvl07_seed43"
    checkpoint_path = run_dir / "best_checkpoint.pt"
    normalizer_path = run_dir / "se2_normalizer.json"
    if not checkpoint_path.is_file() or not normalizer_path.is_file():
        pytest.skip("Existing Stage 8A S1 checkpoint is not present")

    monkeypatch.syspath_prepend(str(root / "scripts"))
    from stage5_evaluate_baseline import predict_physical_fields

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model_config = TransolverConfig(**checkpoint["model_config"])
    model = AirfoilTransolver(model_config).eval()
    model.load_state_dict(checkpoint["model"], strict=True)
    normalizer = SE2FeatureNormalizer.load_json(normalizer_path)
    sample = _se2_sample("s1-checkpoint-parity", 6, 0.0)
    raw_features, rotation = build_se2_features(
        sample,
        r_anchor_delta=normalizer.r_anchor_delta,
        sdf_delta=normalizer.sdf_delta,
    )
    coords = torch.from_numpy(sample.coords.astype(np.float32)).unsqueeze(0)
    features = torch.from_numpy(normalizer.normalize_features(raw_features)).unsqueeze(
        0
    )
    mask = torch.ones(coords.shape[:2], dtype=torch.bool)
    fidelity = torch.tensor([[0.7]])
    area = nodal_area_weights(sample.coords, sample.connectivity)
    area *= np.power(np.maximum(sample.sdf[:, 0], 0.0) + 1e-4, -1.0)
    area /= area.sum()
    node_weights = torch.from_numpy(area.astype(np.float32)).unsqueeze(0)
    with torch.no_grad():
        pred_norm = model(coords, features, mask, fidelity, node_weights=node_weights)[
            0
        ]
        expected = normalizer.denormalize_and_rotate_targets_to_lab(
            pred_norm, torch.from_numpy(rotation)
        )
    actual = predict_physical_fields(
        model,
        sample,
        normalizer,
        0.7,
        torch.device("cpu"),
        False,
        quadrature_sdf_beta=1.0,
        quadrature_sdf_delta=1e-4,
    )
    np.testing.assert_array_equal(actual, expected.numpy())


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
        legacy[key].pop("use_dimensionless_physics", None)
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
