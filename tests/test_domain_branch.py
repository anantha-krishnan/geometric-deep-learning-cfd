import pytest
import torch

from model import DomainBranch


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize(
    "kind",
    [
        "volume",
        "surface",
        "nearwall",
        "geometry",
        "geometry_norm",
        "surface_geometry",
    ],
)
def test_branch_conditions_volume(kind, dimension):
    positions = torch.randn(10, dimension)
    surface = torch.arange(10) < 3
    distances = torch.arange(10).float()
    edges = torch.stack((torch.arange(9), torch.arange(1, 10)))
    features = torch.randn(9, 2 * dimension + 1)
    normals = torch.nn.functional.normalize(torch.randn(10, dimension), dim=-1)
    hidden = torch.randn(10, 16, requires_grad=True)
    branch = DomainBranch(kind, 16, dimension, features.size(1), 4)
    result = branch(hidden, positions, surface, distances, edges, features, normals)
    assert result.shape == hidden.shape
    result[~surface].square().mean().backward()
    assert all(param.grad is not None for param in branch.parameters())
    assert any(param.grad.abs().sum() > 0 for param in branch.parameters())


def test_geometry_norm_is_translation_and_scale_invariant():
    torch.manual_seed(0)
    positions = torch.randn(12, 3)
    surface = torch.arange(12) < 5
    distances = torch.arange(12).float()
    edges = torch.stack((torch.arange(11), torch.arange(1, 12)))
    features = torch.randn(11, 7)
    normals = torch.nn.functional.normalize(torch.randn(12, 3), dim=-1)
    hidden = torch.randn(12, 16)
    branch = DomainBranch("geometry_norm", 16, 3, 7, 4)
    out1 = branch(hidden, positions, surface, distances, edges, features, normals)
    shifted_scaled = positions * 3.0 + torch.tensor([5.0, -2.0, 1.5])
    out2 = branch(hidden, shifted_scaled, surface, distances, edges, features, normals)
    torch.testing.assert_close(out1, out2, rtol=1e-5, atol=1e-5)
