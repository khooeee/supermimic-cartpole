"""The web demo must behave exactly like the Python it was ported from."""

import base64
import json
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from supermimic_cartpole.cartpole_physics import cartpole_physics
from supermimic_cartpole.policy import Policy
from supermimic_cartpole.world_model import WorldModel

SCRIPT = """
const S = require(process.argv[1]);
const c = JSON.parse(require("fs").readFileSync(0));
const policy = S.loadNetwork(c.policy), model = S.loadNetwork(c.world_model);
console.log(JSON.stringify(c.states.map((s, i) => [
  S.chooseAction(policy, s, c.targets[i], () => 0),
  ...S.learnedStep(model, s, c.actions[i][0], c.contexts[i]),
  ...S.exactStep(s, c.actions[i][0], c.contexts[i]),
])));
"""


def pack(network: torch.nn.Module) -> dict[str, str]:
    return {
        k: base64.b64encode(v.numpy().tobytes()).decode() for k, v in network.state_dict().items()
    }


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_the_page_matches_python():
    torch.manual_seed(0)
    policy, model = Policy((128, 128)), WorldModel((128, 128))
    policy.normalizer.update(2 * torch.randn(100, 8) + 1)
    model.normalizer.update(2 * torch.randn(100, 7) + 1)
    states, targets = torch.randn(20, 4), torch.randn(20, 5)
    actions, contexts = 2 * torch.rand(20, 1) - 1, 0.1 + torch.rand(20, 3)
    with torch.no_grad():
        obs = torch.cat([states[:, 1:], targets - states[:, :1]], dim=-1)
        expected = torch.cat(
            [
                policy(obs),
                model(states, actions, contexts),
                cartpole_physics(states, actions, contexts),
            ],
            dim=-1,
        )
    data = {"policy": pack(policy), "world_model": pack(model), "states": states.tolist()}
    data |= {"targets": targets.tolist(), "actions": actions.tolist()}
    data |= {"contexts": contexts.tolist()}
    simulation = Path(__file__).parent.parent / "demo" / "simulation.js"
    result = subprocess.run(
        ["node", "-e", SCRIPT, str(simulation)],
        input=json.dumps(data), capture_output=True, text=True, check=True,
    )  # fmt: skip
    assert torch.allclose(torch.tensor(json.loads(result.stdout)), expected, atol=1e-4)
