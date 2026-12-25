// Drawing and controls only. The network is network.py.
const NAMES = { relu: "ReLU", tanh: "tanh", sigmoid: "sigmoid" };
const DARK = [43, 41, 33];
const BRIGHT = [255, 205, 0];

const $ = (selector) => document.querySelector(selector);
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
const { rates, scales, healthy, breaks } = results;
let settings = healthy;

// ---------------------------------------------------------------- settings

function change(changes) {
  settings = { ...settings, ...changes };
  drawSettings();
}

const describe = ({ activation, depth, learning_rate, weight_scale }) =>
  `${depth} ${NAMES[activation]} layers, learning rate ${learning_rate}, starting weights ×${weight_scale}`;

function drawReadout(shown = settings) {
  const row = results.accuracy[shown.activation][shown.depth][scales.indexOf(shown.weight_scale)];
  const average = percent(row[rates.indexOf(shown.learning_rate)]);
  $("#readout").textContent = `${describe(shown)}: ${average} right on average.`;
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

// ---------------------------------------------------------------- start

buildControls();
drawSettings();
