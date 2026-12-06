"""Run the original NeDO network (nedo/nn/network.py) on random inputs and save a fixture
that test/cpu.test.ts replays against the TypeScript port.

Usage: python tools/make_reference.py path/to/nedo-repo test/fixtures/network_ref.json
"""
import importlib.util
import json
import sys
import types
from pathlib import Path

import torch


def load_network(repo: Path):
    # Import state.py and nn/network.py only; the package __init__ pulls in Warp and Triton.
    for name in ("nedo", "nedo.nn"):
        module = types.ModuleType(name)
        module.__path__ = []
        sys.modules[name] = module
    loaded = {}
    for name, file in (("nedo.state", "nedo/state.py"), ("nedo.nn.network", "nedo/nn/network.py")):
        spec = importlib.util.spec_from_file_location(name, repo / file)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        loaded[name] = module
    return loaded["nedo.nn.network"], loaded["nedo.state"]


def main(repo, target):
    repo = Path(repo)
    network_module, state_module = load_network(repo)
    checkpoint = torch.load(repo / "checkpoints/2026-12-05.pt", map_location="cpu", weights_only=True)
    network = network_module.LearnedOptimizer(**checkpoint["config"]["network"]).eval()
    network.load_state_dict(checkpoint["network"])

    torch.manual_seed(7)
    nx, nz = 7, 5
    grid = torch.arange(nx * nz).reshape(nx, nz)
    a = grid[:-1, :-1].reshape(-1)
    b = a + nz
    faces = torch.stack((torch.stack((a, b + 1, b), 1), torch.stack((a, a + 1, b + 1), 1)), 1).reshape(-1, 3)
    pairs = torch.cat((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges = pairs.sort(dim=1).values.unique(dim=0)
    vertices = nx * nz
    loops = torch.arange(vertices).expand(2, -1)
    graph = network_module.MeshGraph.build(torch.cat((edges.T, edges.T.flip(0), loops), dim=1), vertices)
    pinned = torch.zeros(vertices, dtype=torch.bool)
    pinned[[0, nz - 1]] = True

    history = network.initial_history(torch.zeros(1, vertices, 3))
    steps = []
    with torch.no_grad():
        for scale in (3.0, 0.02, 250.0):
            gradient = torch.randn(1, vertices, 3) * scale
            update, history = network(gradient=gradient, history=history, pinned=pinned, graph=graph)
            steps.append({
                "gradient": gradient.flatten().tolist(),
                "update": update.flatten().tolist(),
                "log_scale": history.log_scale.flatten().tolist(),
            })
    Path(target).write_text(json.dumps({
        "nx": nx, "nz": nz, "faces": faces.flatten().tolist(),
        "pinned": pinned.int().tolist(), "steps": steps,
    }))
    print("wrote", target, [s["log_scale"] for s in steps])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
