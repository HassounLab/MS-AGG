import json
import numpy as np
from msagg.data import Candidates
from msagg.models import predict
from reproduction.artifacts.import_checkpoint import convert


def test_retained_linear_checkpoint_prediction(tmp_path):
    source = tmp_path / "saved.npz"
    np.savez(source, mu=[1.0, 2.0], sd=[2.0, 4.0], coef=[[0.7, -0.3]], intercept=[0.2])
    out = tmp_path / "model"
    convert(source, out, "pairwise", ["a", "b"])
    x = np.array([[2.0, 6.0], [3.0, 2.0]], dtype=np.float32)
    data = Candidates(x, [0, 2], ["q"], ["x", "y"], ["x"], ["a", "b"])
    np.testing.assert_allclose(
        predict(data, out), ((x - [1, 2]) / [2, 4]) @ [0.7, -0.3] + 0.2
    )
    assert json.loads((out / "model.json").read_text())["imported"]


def test_retained_torch_checkpoint_to_numpy(tmp_path):
    import pytest

    torch = pytest.importorskip("torch")
    from msagg.models import neural_net

    source = tmp_path / "saved"
    source.mkdir()
    model = neural_net(2, 4).eval()
    torch.save(model.state_dict(), source / "model.pt")
    np.savez(source / "normalization.npz", mean=[1.0, 2.0], std=[2.0, 4.0])
    output = tmp_path / "portable"
    convert(source, output, "mlp", ["a", "b"])
    x = np.array([[2.0, 6.0], [3.0, 2.0]], dtype=np.float32)
    data = Candidates(x, [0, 2], ["q"], ["x", "y"], ["x"], ["a", "b"])
    with torch.no_grad():
        expected = (
            model(torch.tensor((x - [1, 2]) / [2, 4], dtype=torch.float32))
            .flatten()
            .numpy()
        )
    np.testing.assert_allclose(predict(data, output), expected, atol=1e-7)
