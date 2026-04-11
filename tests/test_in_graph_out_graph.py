import torch
import gfn


def _setup_gfn():
    weight = torch.tensor([[1, 10, 100], [2, 20, 200]], dtype=float)
    bias = torch.tensor([1, 10], dtype=float)

    in_graph = torch.tensor([(1, 0), (1, 1), (0, 0)])
    out_graph = torch.tensor([(10, 10), (10, 20)])

    gfn_layer = gfn.GFN(in_graph, out_graph, dtype=float)

    with torch.no_grad():
        gfn_layer.weight.copy_(weight)
        gfn_layer.bias.copy_(bias)

    return gfn_layer


def test_prediction():
    gfn_layer = _setup_gfn()
    x = torch.tensor([100, 10, 1], dtype=float).reshape(1, -1)

    in_graph = torch.tensor([(0.75, 0), (-1, -1), (-0.5, 0)])
    out_graph = torch.tensor([(11, 20), (10, 25), (11, 9)])

    y_gfn = gfn_layer(x, in_graph=in_graph, out_graph=out_graph)

    weights_expected = torch.tensor(
        [
            [2 + 20, 200 / 2, 200 / 2],
            [2 + 20, 200 / 2, 200 / 2],
            [1 + 10, 100 / 2, 100 / 2],
        ],
        dtype=float,
    )

    bias_expected = torch.tensor([10, 10, 1], dtype=float)
    expected = x @ weights_expected.T + bias_expected

    torch.testing.assert_close(y_gfn, expected)

    ((y_gfn - 1) ** 2).sum().backward()

    assert gfn_layer.weight.grad is not None
    assert gfn_layer.bias.grad is not None
