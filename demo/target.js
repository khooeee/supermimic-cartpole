// The orange target: sways by itself, or follows the pointer at a pace the cart can match.
const Target = (() => {
  const MAX_ACCELERATION = 2;

  function advance({ x, v, time }, pointer, dt) {
    const wanted = pointer ?? 0.9 * Math.sin(2 * Math.PI * 0.15 * time);
    const pull = 16 * (wanted - x) - 8 * v;
    v += dt * Math.max(-MAX_ACCELERATION, Math.min(MAX_ACCELERATION, pull));
    return { x: x + dt * v, v, time: time + dt };
  }

  // Where the target will be at each lookahead step if the pointer stays put.
  function lookAhead(target, pointer, steps, dt) {
    const positions = [];
    for (let step = 0; step <= Math.max(...steps); step++) {
      if (steps.includes(step)) positions.push(target.x);
      target = advance(target, pointer, dt);
    }
    return positions;
  }

  return { advance, lookAhead };
})();

if (typeof module !== "undefined") module.exports = Target;
