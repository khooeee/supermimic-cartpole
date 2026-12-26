// The trained controller, its learned simulator and the exact physics, ported from Python.
// tests/test_demo.py checks that both languages give the same numbers.
const Simulation = (() => {
  const DT = 0.02, SUBSTEPS = 4, MAX_FORCE = 10, GRAVITY = 9.81, CART_MASS = 1;
  const LOOKAHEAD_STEPS = [0, 5, 10, 15, 20];
  const SENSOR_NOISE = [0.05, 0.01, 0.05];

  function unpack(text) {
    return new Float32Array(Uint8Array.from(atob(text), (c) => c.charCodeAt(0)).buffer);
  }

  function loadNetwork(packed) {
    return Object.fromEntries(Object.entries(packed).map(([k, v]) => [k, unpack(v)]));
  }

  function linear(x, weight, bias) {
    return Array.from(bias, (b, row) => {
      let sum = b;
      for (let i = 0; i < x.length; i++) sum += weight[row * x.length + i] * x[i];
      return sum;
    });
  }

  function layerNorm(x, weight, bias) {
    const mean = x.reduce((a, b) => a + b, 0) / x.length;
    const variance = x.reduce((a, b) => a + (b - mean) ** 2, 0) / x.length;
    return x.map((v, i) => ((v - mean) / Math.sqrt(variance + 1e-5)) * weight[i] + bias[i]);
  }

  function erf(x) {
    const t = 1 / (1 + 0.3275911 * Math.abs(x));
    const poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
      + 0.254829592) * t;
    return Math.sign(x) * (1 - poly * Math.exp(-x * x));
  }

  const gelu = (x) => 0.5 * x * (1 + erf(x / Math.SQRT2));

  function forward(net, input) {
    let x = input.map((v, i) =>
      (v - net["normalizer.mean"][i]) / (Math.sqrt(net["normalizer.var"][i]) + 0.01));
    for (const i of [0, 3]) {
      x = linear(x, net[`mlp.${i}.weight`], net[`mlp.${i}.bias`]);
      x = layerNorm(x, net[`mlp.${i + 1}.weight`], net[`mlp.${i + 1}.bias`]).map(gelu);
    }
    return linear(x, net["mlp.6.weight"], net["mlp.6.bias"]);
  }

  function gaussian() {
    return Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
  }

  // `targets` holds the target position now and at each lookahead step.
  function chooseAction(policy, state, targets, noise = gaussian) {
    const sensors = state.slice(1).map((v, i) => v + SENSOR_NOISE[i] * noise());
    return Math.tanh(forward(policy, [...sensors, ...targets.map((t) => t - state[0])])[0]);
  }

  function learnedStep(worldModel, [x, v, angle, spin], action, context) {
    const [dv, dspin] = forward(worldModel, [v, angle, spin, action, ...context]);
    const c = (SUBSTEPS + 1) / (2 * SUBSTEPS);
    return [x + DT * (v + c * dv), v + dv, angle + DT * (spin + c * dspin), spin + dspin];
  }

  function exactStep([x, v, angle, spin], action, [length, mass, friction]) {
    const dt = DT / SUBSTEPS, total = CART_MASS + mass;
    const force = MAX_FORCE * Math.max(-1, Math.min(1, action));
    for (let i = 0; i < SUBSTEPS; i++) {
      const sin = Math.sin(angle), cos = Math.cos(angle);
      const push = (force - friction * v + mass * length * spin ** 2 * sin) / total;
      const spinAcc = (GRAVITY * sin - cos * push) / (length * (4 / 3 - (mass * cos ** 2) / total));
      v += dt * (push - (mass * length * spinAcc * cos) / total);
      spin += dt * spinAcc;
      x += dt * v;
      angle += dt * spin;
    }
    return [x, v, angle, spin];
  }

  const hasFailed = (state, target) =>
    Math.abs(state[0] - target) > 1 || Math.abs(state[2]) > 0.6;

  return { DT, LOOKAHEAD_STEPS, loadNetwork, chooseAction, learnedStep, exactStep, hasFailed };
})();

if (typeof module !== "undefined") module.exports = Simulation;
