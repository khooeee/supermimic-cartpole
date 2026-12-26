# SuperMimic cartpole

[SuperMimic](https://arxiv.org/abs/2610.28480) trains a humanoid robot's controller inside a learned copy of the simulator. This repo rebuilds that training method from the paper on a cartpole, small enough to train on a laptop in about a minute.

It tests whether the method works. It says nothing about the paper's humanoid results.

![The same controller in the learned model and in the simulator](results/rollout.gif)

*An episode with a fast-moving target, chosen from the 94% that stay up in both views.*

To try it live, open `results/demo.html` in a browser. The controller runs in the page: lead the target with your pointer and push the pole.

## The idea

The cart must follow a moving target (orange) while keeping the pole up. The target stands in for the paper's reference motion. Training repeats three steps:

1. **Collect.** Run the current controller in the simulator, with a little random push added, and remember what happened.
2. **Learn the simulator.** Train a network to predict 8 steps ahead from those memories. Unlike the simulator, it can report how a small change in a push changes the result.
3. **Improve the controller.** Imagine 32 steps inside the network and adjust the controller directly along the slope of the reward. A second network, the critic, estimates the reward that comes after those 32 steps.

## Results

Score is the share of the best possible reward over 10 seconds in the simulator, on 512 episodes not used in training. Each number is the average of 3 runs, all given the same 614,400 simulator steps.

| Method | Score (each run) | Falls | Off target by | Training time |
|---|---|---|---|---|
| SuperMimic | 0.87 (0.88, 0.87, 0.86) | 2.9% | 7.0 cm | 38 s |
| Same, imagining with exact physics | 0.87 (0.88, 0.85, 0.88) | 3.5% | 6.9 cm | not timed alone |
| PPO, trial and error in the simulator | 0.87 (0.88, 0.87, 0.85) | 4.4% | 6.6 cm | 14 s |

![Score against simulator steps](results/methods.png)

**The method works.** The learned model is good enough that swapping in the exact physics makes no difference to the final score.

**It has no advantage over PPO here.** PPO, the usual method and the paper's baseline, ends level in about a third of the time. A cartpole has one motor and a very cheap simulator, so there is little for a learned model to save. The paper's claim is about humanoids, and this neither supports nor contradicts it. SuperMimic's learning rate and error weights were tuned a little; PPO's settings were common defaults.

**The critic is what makes short imagined rollouts work,** the same pattern the paper reports. Without one, every run failed at 32 steps or fewer within this training budget. The paper's critic-free runs failed at 16 or fewer and worked at 32, so the cut-off differs.

![Final score by number of steps imagined](results/horizons.png)

**The learned model holds up when the controller is steering.** Over 10 seconds the first run's controller scored 0.85 inside the model and 0.86 in the simulator. Replaying fixed pushes with nothing correcting them is harder: the model is off by about 3 cm and 4° after 32 steps, and useless by 100, because tiny errors tip a pole over.

Falls come early, mostly from starts where the pole is already tipping away from the target: half happen within about 0.6 seconds and 90% within about 2. This was checked on one PPO controller.

## Run it

```bash
uv run scripts/train.py              # train one controller, about a minute
uv run scripts/animate.py            # redraw the animation from that controller
uv run scripts/compare.py methods    # 9 runs on 8 cores, about 2 minutes
uv run scripts/compare.py horizons   # 21 runs on 8 cores, about 3 minutes
uv run scripts/plot.py               # redraw the charts
uv run scripts/build_demo.py         # rebuild the live page from that controller
```

## What differs from the paper

- **Smaller everything:** 256 simulators instead of 4,096, networks 128 wide instead of 2,048, and 300 updates instead of 320,000. `src/supermimic_cartpole/config.py` lists the paper's value next to each one.
- **More learning per simulator step.** The paper sets this ratio to 0.4; here it is 4.
- **World model error weights.** The official weights are set for a humanoid. Here they barely counted the pole: its 32-step error doubled to about 9° and one run in three never learned. The weights are now balanced for a cartpole.
- **Left out:** the shared motion encoder, observation history, and choosing hard motions more often.
- **Optimizer.** The paper lists Adam. The [official code](https://github.com/HybridRobotics/supermimic) uses Muon for the hidden layers. This repo follows the paper.

## License

[MIT](LICENSE)
