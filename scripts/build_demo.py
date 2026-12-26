"""Pack a trained controller into one web page: uv run scripts/build_demo.py

Run scripts/train.py first. The result, results/demo.html, opens in any browser.
"""

import argparse
import base64
import json
from pathlib import Path

import torch

DEMO = Path(__file__).parent.parent / "demo"


def pack(network: dict[str, torch.Tensor]) -> dict[str, str]:
    return {
        name: base64.b64encode(value.numpy().astype("<f4").tobytes()).decode()
        for name, value in network.items()
    }


def build(saved: dict) -> str:
    weights = {name: pack(saved[name]) for name in ("policy", "world_model")}
    scripts = [f"const WEIGHTS = {json.dumps(weights)};"]
    scripts += [(DEMO / name).read_text() for name in ("simulation.js", "target.js", "page.js")]
    return (DEMO / "page.html").read_text().replace("{{SCRIPTS}}", "\n".join(scripts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--controller", default="runs/supermimic-0.pt")
    parser.add_argument("--out", type=Path, default=Path("results/demo.html"))
    args = parser.parse_args()
    args.out.write_text(build(torch.load(args.controller)))
    print("Saved", args.out)
