// Runs both views at 50 steps a second and draws them.
const policy = Simulation.loadNetwork(WEIGHTS.policy);
const worldModel = Simulation.loadNetwork(WEIGHTS.world_model);
const CONTEXT = [0.5, 0.12, 0.25]; // pole half-length (m), pole mass (kg), cart friction
const NUDGE = 1; // rad/s added to the pole's spin
const HALF_TRACK = 1.7; // metres shown either side of the middle
const RESTART_AFTER = 1.2; // seconds

const views = [
  { id: "real", step: (s, a) => Simulation.exactStep(s, a, CONTEXT) },
  { id: "learned", step: (s, a) => Simulation.learnedStep(worldModel, s, a, CONTEXT) },
].map((view) => ({
  ...view,
  canvas: document.getElementById(view.id),
  status: document.getElementById(`${view.id}-status`),
  state: [0, 0, 0.1, 0],
  upFor: 0,
  fallenFor: null,
}));

let target = { x: 0, v: 0, time: 0 };
let pointer = null;

function stepView(view, targets) {
  if (view.fallenFor !== null) {
    view.fallenFor += Simulation.DT;
    if (view.fallenFor > RESTART_AFTER) {
      Object.assign(view, { state: [target.x, target.v, 0, 0], upFor: 0, fallenFor: null });
    }
    return;
  }
  view.state = view.step(view.state, Simulation.chooseAction(policy, view.state, targets));
  view.upFor += Simulation.DT;
  if (Simulation.hasFailed(view.state, target.x)) view.fallenFor = 0;
}

function step() {
  const { LOOKAHEAD_STEPS, DT } = Simulation;
  const targets = Target.lookAhead(target, pointer, LOOKAHEAD_STEPS, DT);
  target = Target.advance(target, pointer, DT);
  views.forEach((view) => stepView(view, targets));
}

function nudge(direction) {
  for (const view of views) if (view.fallenFor === null) view.state[3] += direction * NUDGE;
}

function draw(view) {
  const { canvas, state, status } = view;
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
  }
  const style = getComputedStyle(document.documentElement);
  const color = (name) => style.getPropertyValue(name).trim();
  const pen = canvas.getContext("2d");
  pen.setTransform(ratio, 0, 0, ratio, 0, 0);
  pen.clearRect(0, 0, width, height);

  const metre = width / (2 * HALF_TRACK);
  const floor = height - 34;
  const toX = (metres) => width / 2 + metres * metre;
  pen.fillStyle = color("--line");
  pen.fillRect(0, floor, width, 2);

  const mark = toX(target.x);
  pen.fillStyle = color("--target");
  pen.beginPath();
  pen.moveTo(mark, floor + 7);
  pen.lineTo(mark - 9, floor + 23);
  pen.lineTo(mark + 9, floor + 23);
  pen.fill();

  const x = toX(state[0]), pivot = floor - 24;
  pen.globalAlpha = view.fallenFor === null ? 1 : 0.35;
  pen.fillStyle = color("--ink");
  pen.beginPath();
  pen.roundRect(x - 30, floor - 26, 60, 22, 5);
  pen.fill();
  const reach = Math.min(2 * CONTEXT[0] * metre, pivot - 12);
  pen.strokeStyle = color("--pole");
  pen.lineWidth = 8;
  pen.lineCap = "round";
  pen.beginPath();
  pen.moveTo(x, pivot);
  pen.lineTo(x + reach * Math.sin(state[2]), pivot - reach * Math.cos(state[2]));
  pen.stroke();
  pen.globalAlpha = 1;

  status.textContent =
    view.fallenFor === null ? `Up for ${Math.floor(view.upFor)} s` : "Failed, restarting";
}

for (const { canvas } of views) {
  const lead = (event) => {
    const box = canvas.getBoundingClientRect();
    const metres = ((event.clientX - box.left) / box.width - 0.5) * 2 * HALF_TRACK;
    pointer = Math.max(-1.2, Math.min(1.2, metres));
  };
  canvas.addEventListener("pointerdown", lead);
  canvas.addEventListener("pointermove", lead);
  canvas.addEventListener("pointerleave", () => (pointer = null));
}
document.getElementById("left").addEventListener("click", () => nudge(-1));
document.getElementById("right").addEventListener("click", () => nudge(1));
document.addEventListener("keydown", (event) => {
  if (event.key === "ArrowLeft") nudge(-1);
  if (event.key === "ArrowRight") nudge(1);
});

let last = performance.now(), owed = 0;
function frame(now) {
  owed = Math.min(owed + (now - last) / 1000, 0.1); // don't race to catch up after a pause
  last = now;
  for (; owed >= Simulation.DT; owed -= Simulation.DT) step();
  views.forEach(draw);
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
