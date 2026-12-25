// Drawing and controls only. The network is network.py, run in the browser by Pyodide.
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
const STEPS_PER_FRAME = 5; // slow enough to watch: a run takes about four seconds
const NAMES = { relu: "ReLU", tanh: "tanh", sigmoid: "sigmoid" };
const DARK = [43, 41, 33];
const BRIGHT = [255, 205, 0];

const $ = (selector) => document.querySelector(selector);
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const clamp = (value) => Math.min(1, Math.max(0, value)) || 0;
const percent = (share) => `${+(share * 100).toFixed(1)}%`;
const shade = (share) => `rgb(${DARK.map((dark, i) => dark + (BRIGHT[i] - dark) * clamp(share))})`;
// Guessing (50%) is dark, and only a square that works (95%) gets full brightness.
const glow = (accuracy) => shade(accuracy >= 0.95 ? 1 : (accuracy * 2 - 1) * 0.6);

function add(parent, tag, attributes = {}, text = "") {
  const isSvg = tag === "svg" || parent.namespaceURI.endsWith("svg");
  const namespace = isSvg ? "http://www.w3.org/2000/svg" : "http://www.w3.org/1999/xhtml";
  const element = document.createElementNS(namespace, tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  element.textContent = text;
  parent.append(element);
  return element;
}

const results = await (await fetch("results.json")).json();
const { steps, rates, scales, healthy, breaks } = results;
let settings = { ...healthy, ...settingsFromLink() };
let touched = location.hash !== ""; // the opening headline stays until something is changed
let outcome = "";
let lab; // lab.py, once Python has loaded
let current; // the run on screen

// ---------------------------------------------------------------- settings

// A link such as #sigmoid-8-0.05-1 holds the neurons, layers, learning rate and weights.
function settingsFromLink() {
  const [activation, ...numbers] = location.hash.slice(1).split("-");
  const [depth, learning_rate, weight_scale] = numbers.map(Number);
  const known =
    results.accuracy[activation]?.[depth] &&
    rates.includes(learning_rate) &&
    scales.includes(weight_scale);
  return known ? { activation, depth, learning_rate, weight_scale } : {};
}

function change(changes) {
  settings = { ...settings, ...changes };
  touched = true;
  outcome = "";
  drawSettings();
  start();
}

const describe = ({ activation, depth, learning_rate, weight_scale }) =>
  `${depth} ${NAMES[activation]} layers, learning rate ${learning_rate}, starting weights ×${weight_scale}`;

function drawReadout(shown = settings) {
  const row = results.accuracy[shown.activation][shown.depth][scales.indexOf(shown.weight_scale)];
  const average = percent(row[rates.indexOf(shown.learning_rate)]);
  const isLive = outcome && describe(shown) === describe(settings);
  const live = isLive ? ` This run: ${outcome.toLowerCase()}.` : "";
  $("#readout").textContent = `${describe(shown)}: ${average} right on average.${live}`;
}

function drawSettings() {
  const { activation, depth, learning_rate, weight_scale } = settings;
  $("#setup").textContent = describe(settings);
  document.querySelectorAll("#breaks [aria-pressed]").forEach((button) => {
    const target = { ...healthy, ...breaks[button.textContent] };
    button.ariaPressed = Object.keys(target).every((key) => target[key] === settings[key]);
  });
  $(`#networks [value="${activation}-${depth}"]`).checked = true;

  const topRowFirst = results.accuracy[activation][depth].toReversed().flat();
  document.querySelectorAll(".cells i").forEach((cell, i) => {
    cell.style.background = glow(topRowFirst[i]);
  });
  $("#rate").value = rates.indexOf(learning_rate);
  $("#scale").value = scales.indexOf(weight_scale);
  $("#rate").ariaValueText = learning_rate;
  $("#scale").ariaValueText = `times ${weight_scale}`;
  $("#map").style.setProperty("--rate", $("#rate").value);
  $("#map").style.setProperty("--scale", $("#scale").value);
  drawReadout();
}

function buildControls() {
  for (const [name, changes] of Object.entries(breaks)) {
    const button = add($("#breaks"), "button", { type: "button", "aria-pressed": false }, name);
    $("#fix").before(button);
    button.onclick = () => change({ ...healthy, ...changes });
  }
  $("#fix").onclick = () => change(healthy);

  const networks = $("#networks");
  const depths = Object.keys(results.works.relu);
  add(networks, "span");
  for (const depth of depths) add(networks, "span", {}, `${depth} layers`);
  for (const [activation, name] of Object.entries(NAMES)) {
    add(networks, "span", {}, name);
    for (const depth of depths) {
      const works = percent(results.works[activation][depth]);
      const label = add(networks, "label");
      const input = add(label, "input", {
        type: "radio",
        name: "network",
        value: `${activation}-${depth}`,
        "aria-label": `${name}, ${depth} layers: ${works} of settings work`,
      });
      input.onchange = () => change({ activation, depth: +depth });
      const thumbnail = add(label, "canvas", { width: rates.length, height: scales.length });
      const pen = thumbnail.getContext("2d");
      results.accuracy[activation][depth].forEach((row, s) =>
        row.forEach((accuracy, r) => {
          pen.fillStyle = glow(accuracy);
          pen.fillRect(r, scales.length - 1 - s, 1, 1);
        }),
      );
      add(label, "span", {}, works);
    }
  }

  const map = $("#map");
  map.style.setProperty("--rates", rates.length);
  map.style.setProperty("--scales", scales.length);
  const cells = $(".cells");
  for (let i = 0; i < rates.length * scales.length; i++) add(cells, "i");
  const isPowerOfTen = (value) => Number.isInteger(Math.log10(value));
  rates.forEach((rate, i) => {
    if (isPowerOfTen(rate)) add($(".ticks:not(.up)"), "span", { style: `--at: ${i}` }, rate);
  });
  scales.forEach((scale, i) => {
    if (!scale || isPowerOfTen(scale)) add($(".ticks.up"), "span", { style: `--at: ${i}` }, `×${scale}`);
  });

  $("#rate").max = rates.length - 1;
  $("#scale").max = scales.length - 1;
  $("#rate").oninput = (event) => change({ learning_rate: rates[event.target.value] });
  $("#scale").oninput = (event) => change({ weight_scale: scales[event.target.value] });

  const settingUnder = ({ clientX, clientY }) => {
    const box = cells.getBoundingClientRect();
    const pick = (list, share) => list[Math.min(list.length - 1, Math.floor(clamp(share) * list.length))];
    return {
      ...settings,
      learning_rate: pick(rates, (clientX - box.left) / box.width),
      weight_scale: pick(scales, (box.bottom - clientY) / box.height),
    };
  };
  cells.onclick = (event) => change(settingUnder(event));
  cells.onpointermove = (event) => drawReadout(settingUnder(event));
  cells.onpointerleave = () => drawReadout();
}

// ---------------------------------------------------------------- the live run

async function start() {
  if (!lab) return;
  const run = lab.Run.callKwargs(settings);
  current = run;
  const isCurrent = () => run === current;
  const snapshot = () => {
    const proxy = run.snapshot();
    const view = proxy.toJs();
    proxy.destroy(); // free Python's copy now, not whenever JavaScript gets round to it
    return view;
  };

  run.step();
  let view = snapshot();
  buildLayers(view.gradients);
  draw(view);
  // Let the first backward pass finish crossing the screen before training on.
  await Promise.allSettled($("#layers").getAnimations({ subtree: true }).map((a) => a.finished));
  // Browsers limit how often the address may change, so skip runs already dragged past.
  if (isCurrent() && touched) {
    history.replaceState(null, "", `#${Object.values(settings).join("-")}`);
  }

  let drawn = 0;
  while (isCurrent() && view.step < steps) {
    const now = await new Promise(requestAnimationFrame);
    if (now - drawn < 15) continue; // at most 60 a second: faster screens would rush the run and strobe
    drawn = now;
    for (let i = view.step; i < Math.min(steps, view.step + STEPS_PER_FRAME); i++) run.step();
    view = snapshot();
    if (isCurrent() && (!calm.matches || view.step === steps)) draw(view);
  }
  run.destroy();
}

function draw(view) {
  drawBelief(view);
  drawSignal(view);
  $("#loss .now").setAttribute("d", lossLine(view.losses));
  if (!touched) return;
  document.body.classList.toggle("broken", !["Training", "It works"].includes(view.title));
  if ($("#detail").textContent !== view.detail) $("#detail").textContent = view.detail;
  if (outcome === view.title) return;
  outcome = view.title;
  $("#title").textContent = view.title;
  drawReadout();
}

let picture = []; // the belief on screen, pixel by pixel

function drawBelief({ step, belief, accuracy }) {
  // A thrashing network flips its answer at every step. Drawn as it is, that would strobe at
  // 30 flashes a second, which can trigger seizures, so the picture eases between beliefs.
  const ease = step > 1 && step < steps ? 0.05 : 1;
  picture = belief.map((yes, i) => (ease === 1 ? yes : picture[i] + (yes - picture[i]) * ease));
  const canvas = $("#belief canvas");
  const pixels = new ImageData(canvas.width, canvas.height);
  picture.forEach((yes, i) => pixels.data.set([...BRIGHT, 255 * yes], i * 4));
  canvas.getContext("2d").putImageData(pixels, 0, 0);
  $("#accuracy").textContent = `${percent(accuracy)} right on new points`;
}

function drawDots() {
  const classes = lab.Y.toJs();
  lab.X.toJs().forEach(([x, y], i) => {
    const kind = classes[i][0] ? "yes" : "no";
    add($("#belief svg"), "circle", { class: kind, cx: x, cy: -y, r: 0.028 });
  });
}

function buildLayers(gradients) {
  const layers = $("#layers");
  const width = gradients[0].length;
  const last = gradients.length - 1;
  layers.replaceChildren();

  const neurons = add(layers, "div", { class: "neurons", "aria-hidden": true });
  const box = `0 0 ${gradients.length} ${width}`;
  const mesh = add(neurons, "svg", { viewBox: box, preserveAspectRatio: "none" });
  const height = (i, layer) => ((i + 0.5) * width) / layer.length;
  let lines = "";
  for (let l = 0; l < last; l++) {
    gradients[l].forEach((_, i) =>
      gradients[l + 1].forEach((_, j) => {
        lines += `M${l + 0.5} ${height(i, gradients[l])}L${l + 1.5} ${height(j, gradients[l + 1])}`;
      }),
    );
  }
  add(mesh, "path", { d: lines });
  gradients.forEach((layer, l) => {
    const column = add(neurons, "div", { class: "layer", style: `--from-output: ${last - l}` });
    layer.forEach(() => add(column, "i"));
  });

  const table = add(layers, "table");
  const addRow = (name, fill) => {
    const row = add(table, "tr");
    add(row, "th", { scope: "row" }, name);
    gradients.forEach((layer, l) => fill(add(row, "td"), layer, l));
  };
  addRow("Layer", (cell, _, l) => (cell.textContent = l === last ? "out" : l + 1));
  addRow("Step 1", writePower);
  addRow("Now", (cell) => cell.classList.add("now"));
}

function writePower(cell, layer) {
  const size = Math.hypot(...layer) / Math.sqrt(layer.length);
  cell.textContent = size ? "10" : "0";
  if (size) add(cell, "sup", {}, Math.round(Math.log10(size)));
}

function drawSignal({ gradients, stuck }) {
  const columns = document.querySelectorAll(".layer");
  const cells = document.querySelectorAll("#layers .now");
  gradients.forEach((layer, l) => {
    writePower(cells[l], layer);
    layer.forEach((gradient, i) => {
      const neuron = columns[l].children[i];
      neuron.style.backgroundColor = shade((Math.log10(gradient) + 8) / 6); // 10^-8 to 10^-2
      neuron.classList.toggle("stuck", Boolean(stuck[l]?.[i]));
    });
  });
}

// Loss is drawn on a log scale, from 0.001 up to 100 and beyond.
const lossX = (step) => 36 + (step / steps) * 260;
const lossY = (loss) => 10 + clamp((2 - Math.log10(loss)) / 5) * 316;
const lossLine = (losses) =>
  `M${Array.from(losses.filter(Number.isFinite), (loss, i) => `${lossX(i + 1)} ${lossY(loss)}`).join("L")}`;

function buildLoss() {
  const chart = $("#loss svg");
  for (const loss of [100, 10, 1, 0.1, 0.01, 0.001]) {
    add(chart, "path", { class: "grid", d: `M36 ${lossY(loss)}H296` });
    add(chart, "text", { x: 30, y: lossY(loss) + 4, "text-anchor": "end" }, loss);
  }
  add(chart, "text", { x: 36, y: 350 }, "step 1");
  add(chart, "text", { x: 296, y: 350, "text-anchor": "end" }, steps.toLocaleString("en"));
  add(chart, "path", { class: "guess", d: `M36 ${lossY(Math.LN2)}H296` });
  add(chart, "text", { x: 296, y: lossY(Math.LN2) + 16, "text-anchor": "end" }, "guessing, 0.69");
  add(chart, "path", { class: "healthy", d: lossLine(results.healthy_losses) });
  // Beside the healthy line on its way down, where no other line goes.
  const step = results.healthy_losses.findIndex((loss) => loss < 0.05);
  const beside = { x: lossX(step) - 12, y: lossY(0.05) + 4, "text-anchor": "end" };
  add(chart, "text", beside, "healthy run");
  add(chart, "path", { class: "now" });
}

// ---------------------------------------------------------------- start

buildControls();
buildLoss();
drawSettings();
buildLayers([...Array(settings.depth).fill(Array(results.width).fill(0)), [0]]);
onhashchange = () => change(settingsFromLink());

try {
  const { loadPyodide } = await import(`${PYODIDE}pyodide.mjs`);
  const python = await loadPyodide();
  await python.loadPackage("numpy");
  for (const file of ["network.py", "lab.py"]) {
    python.FS.writeFile(file, await (await fetch(file)).text());
  }
  lab = python.pyimport("lab");
  const source = python.FS.readFile("network.py", { encoding: "utf8" });
  $("#backward").textContent = source.match(/ {4}def backward.*?(?=\n\n)/s)[0].replace(/^ {4}/gm, "");
  $("#loading").remove();
  drawDots();
  start();
} catch (error) {
  $("#loading").textContent = "Python could not start. Check your connection, then reload.";
  throw error;
}
