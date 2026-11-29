// Small SVG charts for the explainer: line/points/step/range series on one y-axis, and a vote matrix.
// No dependencies. Every chart gets a hover readout.

const SVG_NS = "http://www.w3.org/2000/svg";
const MARGIN = { left: 64, right: 18, top: 14, bottom: 42 };

export const COLORS = {
  blue: "#257de0", orange: "#f47230", aqua: "#00a888", violet: "#6a4ce2",
  red: "#dc3c3d", green: "#0a8a23", gray: "#8a8a8a", ink: "#191919",
};

function element(tag, attrs = {}, parent = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [name, value] of Object.entries(attrs)) node.setAttribute(name, value);
  if (parent) parent.appendChild(node);
  return node;
}

export function formatNumber(value, digits = 4) {
  if (value === null || value === undefined || Number.isNaN(value)) return "–";
  const magnitude = Math.abs(value);
  if (magnitude !== 0 && (magnitude < 1e-3 || magnitude >= 1e6)) return value.toExponential(2);
  return Number(value.toPrecision(digits)).toString();
}

function niceStep(span, target) {
  const raw = span / target;
  const power = Math.pow(10, Math.floor(Math.log10(raw)));
  const scaled = raw / power;
  const choice = scaled < 1.5 ? 1 : scaled < 3 ? 2 : scaled < 7 ? 5 : 10;
  return choice * power;
}

function linearTicks(lowest, highest, target = 6) {
  if (!(highest > lowest)) return [lowest];
  const step = niceStep(highest - lowest, target);
  const ticks = [];
  for (let tick = Math.ceil(lowest / step) * step; tick <= highest + step * 1e-9; tick += step) {
    ticks.push(Math.abs(tick) < step * 1e-9 ? 0 : tick);
  }
  return ticks;
}

function logTicks(lowest, highest) {
  const ticks = [];
  const decades = Math.ceil(Math.log10(highest)) - Math.floor(Math.log10(lowest));
  const stride = Math.max(1, Math.ceil(decades / 6));
  const first = Math.ceil(Math.floor(Math.log10(lowest)) / stride) * stride;
  for (let power = first; power <= Math.ceil(Math.log10(highest)); power += stride) {
    const tick = Math.pow(10, power);
    if (tick >= lowest * 0.999 && tick <= highest * 1.001) ticks.push(tick);
  }
  return ticks.length >= 2 ? ticks : [lowest, highest];
}

function makeScale(lowest, highest, pixelLow, pixelHigh, isLog) {
  if (isLog) {
    const logLow = Math.log10(lowest), logHigh = Math.log10(highest);
    return (value) => pixelLow + (Math.log10(value) - logLow) / (logHigh - logLow) * (pixelHigh - pixelLow);
  }
  return (value) => pixelLow + (value - lowest) / (highest - lowest) * (pixelHigh - pixelLow);
}

function extent(values, isLog) {
  const usable = values.filter((value) => value !== null && Number.isFinite(value) && (!isLog || value > 0));
  if (!usable.length) return [0, 1];
  let lowest = Math.min(...usable), highest = Math.max(...usable);
  if (lowest === highest) {
    const pad = isLog ? lowest * 0.5 : Math.abs(lowest) * 0.05 || 1;
    lowest -= pad; highest += pad;
  }
  if (!isLog) {
    const pad = (highest - lowest) * 0.05;
    return [lowest - pad, highest + pad];
  }
  return [lowest / 1.3, highest * 1.3];
}

function seriesValues(series, key) {
  const values = [];
  for (const entry of series) {
    if (entry.kind === "range" && key === "y") values.push(...entry.lo, ...entry.hi);
    else values.push(...entry[key]);
  }
  return values;
}

function addLegend(host, series) {
  const named = series.filter((entry) => entry.name && !entry.hideLegend);
  if (named.length < 2) return;
  const legend = document.createElement("div");
  legend.className = "legend";
  for (const entry of named) {
    const item = document.createElement("span");
    item.className = "legend-item";
    const key = document.createElement("span");
    key.className = entry.kind === "points" ? "legend-dot" : "legend-line";
    key.style.background = entry.color;
    if (entry.dashed) key.classList.add("legend-dashed");
    item.appendChild(key);
    item.appendChild(document.createTextNode(entry.name));
    legend.appendChild(item);
  }
  host.appendChild(legend);
}

function makeTooltip(host) {
  const tooltip = document.createElement("div");
  tooltip.className = "tooltip";
  tooltip.hidden = true;
  host.appendChild(tooltip);
  return tooltip;
}

function showTooltip(tooltip, host, pixelX, pixelY, title, rows) {
  tooltip.replaceChildren();
  const head = document.createElement("div");
  head.className = "tooltip-head";
  head.textContent = title;
  tooltip.appendChild(head);
  for (const row of rows) {
    const line = document.createElement("div");
    line.className = "tooltip-row";
    const key = document.createElement("span");
    key.className = "tooltip-key";
    key.style.background = row.color;
    const value = document.createElement("strong");
    value.textContent = row.value;
    const label = document.createElement("span");
    label.className = "tooltip-label";
    label.textContent = row.label;
    line.append(key, value, label);
    tooltip.appendChild(line);
  }
  tooltip.hidden = false;
  const hostWidth = host.clientWidth;
  const left = pixelX + 14 + tooltip.offsetWidth > hostWidth ? pixelX - tooltip.offsetWidth - 14 : pixelX + 14;
  tooltip.style.left = `${Math.max(0, left)}px`;
  tooltip.style.top = `${Math.max(0, pixelY - 10)}px`;
}

// spec: { xLabel, yLabel, logX, logY, height, xDomain, yDomain, series: [...], vlines: [{x, label}],
//         hlines: [{y, label}], xFormat, yFormat }
// series: { name, color, kind: "line" | "points" | "step" | "range", x, y, lo, hi, dashed, width, offset }
export function lineChart(host, spec) {
  host.replaceChildren();
  host.classList.add("chart");
  const width = Math.max(320, host.clientWidth || 640);
  const height = spec.height || 300;
  const plotLeft = MARGIN.left, plotRight = width - MARGIN.right;
  const plotTop = MARGIN.top, plotBottom = height - MARGIN.bottom;
  const series = spec.series.filter((entry) => entry.x && entry.x.length);
  const xValues = seriesValues(series, "x").concat((spec.vlines || []).map((line) => line.x));
  const yValues = seriesValues(series, "y").concat((spec.hlines || []).map((line) => line.y));
  const [xLow, xHigh] = spec.xDomain || extent(xValues, spec.logX);
  const [yLow, yHigh] = spec.yDomain || extent(yValues, spec.logY);
  const scaleX = makeScale(xLow, xHigh, plotLeft, plotRight, spec.logX);
  const scaleY = makeScale(yLow, yHigh, plotBottom, plotTop, spec.logY);
  const xFormat = spec.xFormat || formatNumber;
  const yFormat = spec.yFormat || formatNumber;

  const svgRoot = element("svg", { width, height, viewBox: `0 0 ${width} ${height}`, role: "img" });
  if (spec.title) element("title", {}, svgRoot).textContent = spec.title;
  const clipId = `clip-${Math.random().toString(36).slice(2)}`;
  const defs = element("defs", {}, svgRoot);
  element("rect", { x: plotLeft, y: plotTop, width: plotRight - plotLeft, height: plotBottom - plotTop }, element("clipPath", { id: clipId }, defs));

  const yTicks = spec.logY ? logTicks(yLow, yHigh) : linearTicks(yLow, yHigh, 5);
  for (const tick of yTicks) {
    const pixel = scaleY(tick);
    element("line", { x1: plotLeft, x2: plotRight, y1: pixel, y2: pixel, class: "grid" }, svgRoot);
    const label = element("text", { x: plotLeft - 8, y: pixel + 4, class: "tick", "text-anchor": "end" }, svgRoot);
    label.textContent = yFormat(tick);
  }
  const xTicks = spec.logX ? logTicks(xLow, xHigh) : linearTicks(xLow, xHigh, Math.max(3, Math.floor(width / 110)));
  for (const tick of xTicks) {
    const pixel = scaleX(tick);
    element("line", { x1: pixel, x2: pixel, y1: plotBottom, y2: plotBottom + 4, class: "axis" }, svgRoot);
    const label = element("text", { x: pixel, y: plotBottom + 18, class: "tick", "text-anchor": "middle" }, svgRoot);
    label.textContent = xFormat(tick);
  }
  element("line", { x1: plotLeft, x2: plotRight, y1: plotBottom, y2: plotBottom, class: "axis" }, svgRoot);
  if (spec.xLabel) {
    const label = element("text", { x: (plotLeft + plotRight) / 2, y: height - 6, class: "axis-title", "text-anchor": "middle" }, svgRoot);
    label.textContent = spec.xLabel;
  }
  if (spec.yLabel) {
    const label = element("text", { x: 14, y: (plotTop + plotBottom) / 2, class: "axis-title", "text-anchor": "middle",
      transform: `rotate(-90 14 ${(plotTop + plotBottom) / 2})` }, svgRoot);
    label.textContent = spec.yLabel;
  }

  const plotLayer = element("g", { "clip-path": `url(#${clipId})` }, svgRoot);
  for (const line of spec.vlines || []) {
    const pixel = scaleX(line.x);
    element("line", { x1: pixel, x2: pixel, y1: plotTop, y2: plotBottom, class: "ref-line" }, plotLayer);
    if (line.label) {
      const label = element("text", { x: pixel + 4, y: plotTop + 12, class: "ref-label" }, svgRoot);
      label.textContent = line.label;
    }
  }
  for (const line of spec.hlines || []) {
    const pixel = scaleY(line.y);
    element("line", { x1: plotLeft, x2: plotRight, y1: pixel, y2: pixel, class: "ref-line" }, plotLayer);
    if (line.label) {
      const label = element("text", { x: plotRight - 4, y: pixel - 5, class: "ref-label", "text-anchor": "end" }, svgRoot);
      label.textContent = line.label;
    }
  }

  const valid = (value) => value !== null && Number.isFinite(value) && (!spec.logY || value > 0);
  for (const entry of series) {
    const strokeWidth = entry.width || 2;
    if (entry.kind === "range") {
      const offset = entry.offset || 0;
      entry.x.forEach((xValue, index) => {
        if (!valid(entry.lo[index]) || !valid(entry.hi[index])) return;
        const pixel = scaleX(xValue) + offset;
        element("line", { x1: pixel, x2: pixel, y1: scaleY(entry.lo[index]), y2: scaleY(entry.hi[index]),
          stroke: entry.color, "stroke-width": 4, "stroke-linecap": "round" }, plotLayer);
      });
      continue;
    }
    if (entry.kind === "points") {
      entry.x.forEach((xValue, index) => {
        if (!valid(entry.y[index])) return;
        element("circle", { cx: scaleX(xValue), cy: scaleY(entry.y[index]), r: entry.radius || 4,
          fill: entry.color, stroke: "#ffffff", "stroke-width": 2 }, plotLayer);
      });
      continue;
    }
    let path = "";
    let drawing = false;
    entry.x.forEach((xValue, index) => {
      const yValue = entry.y[index];
      if (!valid(yValue)) { drawing = false; return; }
      const pixelX = scaleX(xValue), pixelY = scaleY(yValue);
      if (!drawing) path += `M${pixelX},${pixelY}`;
      else if (entry.kind === "step") path += `H${pixelX}V${pixelY}`;
      else path += `L${pixelX},${pixelY}`;
      drawing = true;
    });
    element("path", { d: path, fill: "none", stroke: entry.color, "stroke-width": strokeWidth,
      "stroke-linejoin": "round", "stroke-linecap": "round", "stroke-dasharray": entry.dashed ? "6 4" : "none" }, plotLayer);
  }

  const crosshair = element("line", { y1: plotTop, y2: plotBottom, class: "crosshair", visibility: "hidden" }, svgRoot);
  const overlay = element("rect", { x: plotLeft, y: plotTop, width: plotRight - plotLeft, height: plotBottom - plotTop,
    fill: "transparent" }, svgRoot);
  host.appendChild(svgRoot);
  addLegend(host, series);
  const tooltip = makeTooltip(host);

  const allX = [...new Set(series.flatMap((entry) => entry.x))].sort((left, right) => left - right);
  overlay.addEventListener("pointermove", (event) => {
    const bounds = svgRoot.getBoundingClientRect();
    const pointerX = event.clientX - bounds.left;
    let nearest = allX[0], best = Infinity;
    for (const xValue of allX) {
      const distance = Math.abs(scaleX(xValue) - pointerX);
      if (distance < best) { best = distance; nearest = xValue; }
    }
    crosshair.setAttribute("x1", scaleX(nearest));
    crosshair.setAttribute("x2", scaleX(nearest));
    crosshair.setAttribute("visibility", "visible");
    const rows = [];
    for (const entry of series) {
      let index = -1, closest = Infinity;
      entry.x.forEach((xValue, position) => {
        const distance = Math.abs(xValue - nearest);
        if (distance < closest) { closest = distance; index = position; }
      });
      if (index < 0 || Math.abs(scaleX(entry.x[index]) - scaleX(nearest)) > 6) continue;
      const value = entry.kind === "range"
        ? `${yFormat(entry.lo[index])} – ${yFormat(entry.hi[index])}`
        : yFormat(entry.y[index]);
      rows.push({ color: entry.color, value, label: entry.name || "" });
    }
    showTooltip(tooltip, host, pointerX, event.clientY - bounds.top, `${spec.xLabel || "x"} = ${xFormat(nearest)}`, rows);
  });
  overlay.addEventListener("pointerleave", () => {
    crosshair.setAttribute("visibility", "hidden");
    tooltip.hidden = true;
  });
}

// Vote matrix: rows = strikes, columns = trial forwards (sorted), cells -1 / 0 / +1.
export function voteMatrix(host, spec) {
  host.replaceChildren();
  host.classList.add("chart");
  const width = Math.max(320, host.clientWidth || 640);
  const rowCount = spec.rows.length, colCount = spec.columns.length;
  const cellHeight = 18;
  const height = MARGIN.top + rowCount * cellHeight + 56;
  const plotLeft = 64, plotRight = width - MARGIN.right;
  const cellWidth = (plotRight - plotLeft) / colCount;
  const svgRoot = element("svg", { width, height, viewBox: `0 0 ${width} ${height}`, role: "img" });
  const fills = { "-1": COLORS.blue, "0": "#ececec", "1": COLORS.red };
  const words = { "-1": "too low (raise F)", "0": "no vote", "1": "too high (lower F)" };
  const tooltip = makeTooltip(host);
  spec.rows.forEach((rowLabel, rowIndex) => {
    const top = MARGIN.top + rowIndex * cellHeight;
    const label = element("text", { x: plotLeft - 8, y: top + cellHeight * 0.7, class: "tick", "text-anchor": "end" }, svgRoot);
    label.textContent = rowLabel;
    spec.columns.forEach((columnValue, columnIndex) => {
      const vote = spec.votes[columnIndex][rowIndex];
      const cell = element("rect", { x: plotLeft + columnIndex * cellWidth + 1, y: top + 1,
        width: Math.max(1, cellWidth - 2), height: cellHeight - 2, rx: 2, fill: fills[String(vote)],
        class: "cell" }, svgRoot);
      cell.addEventListener("pointermove", (event) => {
        const bounds = svgRoot.getBoundingClientRect();
        showTooltip(tooltip, host, event.clientX - bounds.left, event.clientY - bounds.top,
          `F = ${formatNumber(columnValue, 7)}, K = ${rowLabel}`,
          [{ color: fills[String(vote)], value: words[String(vote)], label: "" }]);
      });
      cell.addEventListener("pointerleave", () => { tooltip.hidden = true; });
    });
  });
  const axisTop = MARGIN.top + rowCount * cellHeight + 14;
  const labelEvery = Math.max(1, Math.ceil(colCount / Math.floor((plotRight - plotLeft) / 70)));
  spec.columns.forEach((columnValue, columnIndex) => {
    if (columnIndex % labelEvery) return;
    const label = element("text", { x: plotLeft + (columnIndex + 0.5) * cellWidth, y: axisTop, class: "tick",
      "text-anchor": "middle" }, svgRoot);
    label.textContent = formatNumber(columnValue, 5);
  });
  const title = element("text", { x: (plotLeft + plotRight) / 2, y: height - 10, class: "axis-title", "text-anchor": "middle" }, svgRoot);
  title.textContent = "trial forwards the search priced, sorted (columns are not evenly spaced in F)";
  host.insertBefore(svgRoot, tooltip);
  const legend = document.createElement("div");
  legend.className = "legend";
  for (const vote of ["-1", "0", "1"]) {
    const item = document.createElement("span");
    item.className = "legend-item";
    const key = document.createElement("span");
    key.className = "legend-box";
    key.style.background = fills[vote];
    item.append(key, document.createTextNode(words[vote]));
    legend.appendChild(item);
  }
  host.appendChild(legend);
}
