// Explainer page logic: read the case bar, call one endpoint per section, draw what comes back.
import { COLORS, formatNumber, lineChart, voteMatrix } from "./charts.js";

const form = document.getElementById("case-form");
const byId = (name) => document.getElementById(name);
const SNAPSHOT_COLORS = [COLORS.blue, COLORS.orange, COLORS.aqua, COLORS.violet];

function fixed(value, digits = 6) {
  if (value === null || value === undefined || Number.isNaN(value)) return "–";
  return Number(value).toFixed(digits);
}
function sci(value) {
  if (value === null || value === undefined || Number.isNaN(value)) return "–";
  return Number(value).toExponential(2);
}
function millis(value) { return `${Number(value).toFixed(value < 10 ? 1 : 0)} ms`; }

function parseDividends(text) {
  return text.split(",").map((chunk) => chunk.trim()).filter(Boolean).map((chunk) => {
    const [frac, delta] = chunk.split(":").map(Number);
    return [frac, delta];
  }).filter(([frac, delta]) => Number.isFinite(frac) && Number.isFinite(delta));
}

function readCase() {
  const data = new FormData(form);
  return {
    flag: data.get("flag"), spot: Number(data.get("spot")), strike: Number(data.get("strike")),
    rate: Number(data.get("rate")), borrow: Number(data.get("borrow")), sigma: Number(data.get("sigma")),
    divs: parseDividends(String(data.get("divs"))),
    closes: Math.max(1, Math.round(Number(data.get("closes")))), first: Number(data.get("first")),
  };
}

async function post(path, body) {
  const response = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body) });
  if (!response.ok) throw new Error(`${path}: ${response.status} ${await response.text()}`);
  return response.json();
}

function makeTable(host, headers, rows, numeric = []) {
  const tableNode = document.createElement("table");
  tableNode.className = "data";
  const head = tableNode.createTHead().insertRow();
  headers.forEach((text, index) => {
    const cell = document.createElement("th");
    cell.textContent = text;
    if (numeric.includes(index)) cell.className = "num";
    head.appendChild(cell);
  });
  const bodyNode = tableNode.createTBody();
  for (const row of rows) {
    const line = bodyNode.insertRow();
    row.forEach((text, index) => {
      const cell = line.insertCell();
      cell.textContent = text;
      if (numeric.includes(index)) cell.className = "num";
    });
  }
  host.appendChild(tableNode);
  return tableNode;
}

function block(host, title) {
  const wrap = document.createElement("div");
  if (title) {
    const heading = document.createElement("h4");
    heading.textContent = title;
    wrap.appendChild(heading);
  }
  host.appendChild(wrap);
  return wrap;
}

function paragraph(host, text, className = "") {
  const node = document.createElement("p");
  node.textContent = text;
  if (className) node.className = className;
  host.appendChild(node);
  return node;
}

async function section(sectionId, work) {
  const panel = byId(sectionId);
  panel.classList.add("busy");
  panel.querySelectorAll(":scope > .error").forEach((node) => node.remove());
  try {
    await work();
  } catch (failure) {
    const note = document.createElement("p");
    note.className = "error";
    note.textContent = String(failure.message || failure);
    panel.appendChild(note);
    console.error(failure);
  } finally {
    panel.classList.remove("busy");
  }
}

// ---- case bar ---------------------------------------------------------------------------------------

function showDerived(caseInput) {
  const divFactor = caseInput.divs.filter(([frac]) => frac >= 0 && frac < 1)
    .reduce((product, [, delta]) => product * (1 - delta), 1);
  const discount = Math.exp(-caseInput.rate);
  const forwardValue = caseInput.spot * divFactor * Math.exp(caseInput.rate - caseInput.borrow);
  byId("derived").textContent =
    `→ D = e^(−r) = ${fixed(discount, 6)}   ∏(1−δ) = ${fixed(divFactor, 6)}   F = S·∏(1−δ)·e^(r−q) = ${fixed(forwardValue, 4)}` +
    `   x₀ = ln(S/K) = ${fixed(Math.log(caseInput.spot / caseInput.strike), 4)}` +
    `   life = ${fixed(caseInput.first + caseInput.closes - 1, 2)} days, first close at t = ${fixed(caseInput.first / (caseInput.first + caseInput.closes - 1), 4)}`;
}

// ---- 1, 2. overview & conventions -------------------------------------------------------------------

async function renderOverview(caseInput) {
  const data = await post("/api/overview", caseInput);
  const host = byId("overview-out");
  host.replaceChildren();
  const left = block(host, "Market the engine sees");
  makeTable(left, ["quantity", "value"], [
    ["D (discount)", fixed(data.discount, 8)],
    ["F (forward, after dividends)", fixed(data.forward, 6)],
    ["∏(1−δᵢ)", fixed(data.div_factor, 8)],
    ["r = −ln D", fixed(data.rate, 8)],
    ["q backed out of F", sci(data.q_implied)],
    ["x₀ = ln(S/K)", fixed(data.log_moneyness, 6)],
    ["exercise closes", `${data.exercise.length}: t = ${fixed(data.exercise[0], 4)}, ${data.exercise.length > 1 ? fixed(data.exercise[1], 4) + ", …, " : ""}1`],
    ["path", data.shortcut ? `call shortcut: only the closes before a drop, and expiry (${data.grid.n_steps} steps)`
      : `every close (${data.grid.n_steps} steps)`],
  ], [1]);
  const right = block(host, "Prices");
  makeTable(right, ["", "price", "delta", "gamma", "time"], [
    ["American (daily closes), N = 512", fixed(data.price.price), fixed(data.price.delta, 5), fixed(data.price.gamma, 5), millis(data.price.ms)],
    [`same, N = ${data.reference.N}`, fixed(data.reference.price), "", "", ""],
    ["European by COS", fixed(data.european), "", "", ""],
    ["Black on F (exact European)", fixed(data.black), "", "", ""],
    ["intrinsic, max on spot", fixed(data.intrinsic), "", "", ""],
    ["early-exercise premium (American − European)", fixed(data.price.price - data.european), "", "", ""],
  ], [1, 2, 3, 4]);
  paragraph(right, `COS European − Black = ${sci(data.european - data.black)}: with proportional dividends S_T is exactly lognormal with mean F, so the European is Black on F.`, "note");
  const grid = block(byId("overview-out"), "The grid the backward pass runs on");
  makeTable(grid, ["steps", "first step (now → today's close)", "shortest later step", "steps carrying a drop", "N asked", "N used", "b − a"],
    [[data.grid.n_steps, fixed(data.grid.first_dt, 5), fixed(data.grid.rest_dt_min, 5), data.grid.shifted, data.grid.N_asked, data.grid.N_used, fixed(data.grid.range, 3)]],
    [0, 1, 2, 3, 4, 5, 6]);
  return data;
}

function renderConventions(caseInput, overview) {
  const host = byId("conventions-out");
  host.replaceChildren();
  makeTable(host, ["", "value"], [
    ["borrow typed in the bar", fixed(caseInput.borrow, 12)],
    ["q the library backs out of F", fixed(overview.q_implied, 12)],
    ["difference", sci(overview.q_implied - caseInput.borrow)],
    ["call shortcut condition q ≤ 1e-12 and r ≥ 0", overview.q_implied <= 1e-12 && overview.rate >= 0 ? "met" : "not met"],
  ], [1]);
}

// ---- 3. cosine expansion ----------------------------------------------------------------------------

async function renderDensity(caseInput) {
  const terms = Number(byId("terms").value);
  byId("terms-label").textContent = terms;
  const data = await post("/api/density", { ...caseInput, n_terms: terms });
  lineChart(byId("density-chart"), {
    xLabel: "y = ln(S_T / K)", yLabel: "density", height: 280,
    series: [
      { name: "exact normal", color: COLORS.gray, x: data.grid, y: data.exact, width: 3 },
      { name: `cosine series, N = ${terms}`, color: COLORS.blue, x: data.grid, y: data.series },
    ],
    vlines: [{ x: data.mean, label: "mean" }],
  });
  lineChart(byId("density-conv"), {
    xLabel: "N (terms)", yLabel: "abs. error", logY: true, logX: true, height: 280,
    series: [
      { name: "max density error", color: COLORS.blue, x: data.convergence.map((row) => row.terms), y: data.convergence.map((row) => row.density_err) },
      { name: "European price error vs Black", color: COLORS.orange, x: data.convergence.map((row) => row.terms), y: data.convergence.map((row) => Math.max(row.price_err, 1e-16)) },
    ],
    vlines: [{ x: terms, label: `N = ${terms}` }],
  });
  const index = data.coeff_abs.map((_, position) => position);
  lineChart(byId("density-coeff"), {
    xLabel: "k", yLabel: "|A_k|", logY: true, height: 240, yDomain: [1e-16, 1],
    series: [
      { name: "envelope 2/(b−a)·exp(−σ²u_k²/2)", color: COLORS.orange, x: index, y: data.envelope },
      { name: "|A_k|", color: COLORS.blue, kind: "points", radius: 2.5, x: index, y: data.coeff_abs.map((value) => (value > 1e-16 ? value : null)) },
    ],
    vlines: [{ x: terms, label: `N = ${terms}` }],
  });
  const host = byId("density-out");
  host.replaceChildren();
  makeTable(host, ["range and drift", "value"], [
    ["a", fixed(data.a, 5)], ["b", fixed(data.b, 5)], ["b − a", fixed(data.b - data.a, 5)],
    ["L (pad, in σ√T)", data.L], ["μ = r − q − σ²/2", fixed(data.mu, 6)],
    ["Σ ln(1−δᵢ), the dividend shift", fixed(data.shift, 6)], ["mean of y = x₀ + μ + shift", fixed(data.mean, 6)],
  ], [1]);
}

// ---- 4. recursion -----------------------------------------------------------------------------------

async function renderRecursion(caseInput) {
  const data = await post("/api/recursion", caseInput);
  const snapshotSeries = data.snapshots.map((snap, position) => ({
    name: `continuation, t = ${fixed(snap.t, 3)}`, color: SNAPSHOT_COLORS[position % 4],
    x: snap.moneyness.map((ratio) => ratio * caseInput.strike), y: snap.continuation,
  }));
  const first = data.snapshots[0];
  const stars = data.snapshots.filter((snap) => snap.s_star !== null);
  lineChart(byId("rec-snapshots"), {
    xLabel: "S at that close", yLabel: "value", height: 300,
    series: [
      { name: "payoff", color: COLORS.ink, width: 1.5, x: first.moneyness.map((ratio) => ratio * caseInput.strike), y: first.payoff },
      ...snapshotSeries,
      { name: "S*", color: COLORS.red, kind: "points", x: stars.map((snap) => snap.s_star),
        y: stars.map((snap) => (caseInput.flag === "c" ? snap.s_star - caseInput.strike : caseInput.strike - snap.s_star)) },
    ],
  });
  const exercised = data.boundary.filter((row) => row.s_star !== null);
  lineChart(byId("rec-boundary"), {
    xLabel: "t (fraction of the option's life)", yLabel: "S*", height: 300, xDomain: [0, 1],
    series: [{ name: "S*(t)", color: COLORS.blue, kind: "points", radius: 3,
      x: exercised.map((row) => row.t), y: exercised.map((row) => row.s_star) }],
    vlines: data.ex_dates.map((when) => ({ x: when })),
  });
  const index = data.expiry_coeffs.map((_, position) => position);
  lineChart(byId("rec-coeffs"), {
    xLabel: "k", yLabel: "|V_k|", logY: true, height: 230,
    series: [
      { name: "at expiry (payoff)", color: COLORS.gray, x: index, y: data.expiry_coeffs.map((value) => Math.max(value, 1e-18)) },
      { name: "at today's close", color: COLORS.blue, x: index, y: data.start_coeffs.map((value) => Math.max(value, 1e-18)) },
    ],
  });
  const host = byId("rec-out");
  host.replaceChildren();
  makeTable(host, ["", "value"], [
    ["steps (one per close)", data.n_steps], ["first step, now → today's close", fixed(data.first_dt, 5)],
    ["N used", data.N], ["[a, b]", `[${fixed(data.a, 3)}, ${fixed(data.b, 3)}]`],
    ["Bermudan price, Python loop shown here", fixed(data.price_opened, 10)],
    ["Bermudan price, compiled bermudan_pass", fixed(data.price_compiled, 10)],
    ["difference", sci(data.price_opened - data.price_compiled)],
    ["closes with an exercise region", `${exercised.length} of ${data.boundary.length}`],
    ["American (library call, N = 512), for comparison", fixed(data.price_american, 10)],
  ], [1]);
}

// ---- 5. dividends -----------------------------------------------------------------------------------

async function renderDividends(caseInput) {
  const data = await post("/api/dividends", caseInput);
  const host = byId("div-table");
  host.replaceChildren();
  makeTable(host, ["same forward reached by", "carry q", "call American", "call European", "put American", "put European"], [
    ["discrete proportional drops", sci(data.q_discrete), fixed(data.discrete.c.american), fixed(data.discrete.c.european),
      fixed(data.discrete.p.american), fixed(data.discrete.p.european)],
    ["continuous yield, no drops", fixed(data.q_continuous, 6), fixed(data.continuous.c.american), fixed(data.continuous.c.european),
      fixed(data.continuous.p.american), fixed(data.continuous.p.european)],
    ["difference", "", fixed(data.discrete.c.american - data.continuous.c.american), sci(data.discrete.c.european - data.continuous.c.european),
      fixed(data.discrete.p.american - data.continuous.p.american), sci(data.discrete.p.european - data.continuous.p.european)],
  ], [1, 2, 3, 4, 5]);
  paragraph(host, data.call_shortcut ? "The discrete call here takes the shortcut: it is priced on the closes before the drops, and expiry." :
    "The call shortcut is off here: the borrow is positive or the rate negative, so the call can be exercised at any close.", "note");
  makeTable(host, ["ex-date (frac)", "drop δ", "rides on the step from the close at", "ln(1−δ)"],
    data.divs.map((row) => [fixed(row.t, 4), fixed(row.delta, 4), row.anchor === 0 ? "now (t = 0)" : fixed(row.anchor, 4), fixed(row.log_shift, 6)]),
    [0, 1, 2, 3]);
  const starts = data.step_starts;
  const ends = data.exercise;
  const widths = starts.map((start, position) => ends[position] - start);
  const shifted = starts.map((start, position) => (data.step_shifts[position] !== 0 ? position : -1)).filter((position) => position >= 0);
  lineChart(byId("div-grid"), {
    xLabel: "t", yLabel: "step length Δ", height: 260, xDomain: [0, 1],
    series: [
      { name: "step starting at t", color: COLORS.blue, kind: "points", radius: 2.5, x: starts, y: widths },
      { name: "step carrying a dividend shift", color: COLORS.red, kind: "points", radius: 5,
        x: shifted.map((position) => starts[position]), y: shifted.map((position) => widths[position]) },
    ],
    vlines: data.divs.map((dividend) => ({ x: dividend.t })),
  });
  const discrete = data.boundary_discrete.filter((row) => row.s_star !== null);
  const continuous = data.boundary_continuous.filter((row) => row.s_star !== null);
  lineChart(byId("div-boundary"), {
    xLabel: "t", yLabel: `S* (${caseInput.flag === "c" ? "call" : "put"})`, height: 260, xDomain: [0, 1],
    series: [
      { name: "discrete dividends", color: COLORS.blue, kind: "points", radius: 3, x: discrete.map((row) => row.t), y: discrete.map((row) => row.s_star) },
      { name: "continuous yield", color: COLORS.orange, kind: "points", radius: 2.5, x: continuous.map((row) => row.t), y: continuous.map((row) => row.s_star) },
    ],
    vlines: data.divs.map((dividend) => ({ x: dividend.t })),
  });
}

// ---- 6. exercise frequency -------------------------------------------------------------------------

async function renderFrequency(caseInput) {
  const data = await post("/api/frequency", caseInput);
  const counts = data.points.map((row) => row.count);
  lineChart(byId("freq-chart"), {
    xLabel: "exercise times over the life (log scale)", yLabel: "price", logX: true, height: 300,
    series: [
      { name: "evenly spaced exercise times", color: COLORS.blue, x: counts, y: data.points.map((row) => row.price) },
      { name: "evenly spaced (points)", color: COLORS.blue, kind: "points", radius: 3, hideLegend: true, x: counts, y: data.points.map((row) => row.price) },
      { name: `this case's daily grid (${data.own.count} closes)`, color: COLORS.red, kind: "points", radius: 6, x: [data.own.count], y: [data.own.price] },
    ],
    hlines: [{ y: data.european, label: `European ${fixed(data.european, 4)}` }],
    yFormat: (value) => formatNumber(value, 6),
  });
  const host = byId("freq-out");
  host.replaceChildren();
  const densest = data.points[data.points.length - 1];
  makeTable(host, ["exercise times", "price", "− European", "time"],
    data.points.map((row) => [row.count, fixed(row.price, 6), fixed(row.price - data.european, 6), millis(row.ms)])
      .concat([[`this case: ${data.own.count} daily closes`, fixed(data.own.price, 6), fixed(data.own.price - data.european, 6), millis(data.own.ms)]]),
    [0, 1, 2, 3]);
  paragraph(host, `A continuous-exercise model (approximated here by ${densest.count} times) would price this option ${fixed(densest.price - data.own.price, 6)} above the daily contract.`, "note");
}

// ---- 7. chain ---------------------------------------------------------------------------------------

async function renderChain(caseInput) {
  const data = await post("/api/chain", { ...caseInput, lower: Number(byId("chain-lo").value), upper: Number(byId("chain-hi").value), count: 41 });
  const strikeLine = [{ x: caseInput.spot, label: "S" }];
  lineChart(byId("chain-price"), {
    xLabel: "K", yLabel: "price", height: 260, vlines: strikeLine,
    series: [
      { name: "American", color: COLORS.blue, x: data.strikes, y: data.american },
      { name: "European", color: COLORS.orange, x: data.strikes, y: data.european },
      { name: "intrinsic", color: COLORS.gray, width: 1.5, x: data.strikes, y: data.intrinsic },
    ],
  });
  lineChart(byId("chain-eep"), {
    xLabel: "K", yLabel: "American − European", height: 260, vlines: strikeLine,
    series: [{ name: "early-exercise premium", color: COLORS.blue, x: data.strikes, y: data.american.map((value, position) => value - data.european[position]) }],
  });
  lineChart(byId("chain-delta"), { xLabel: "K", yLabel: "Δ", height: 240, vlines: strikeLine,
    series: [{ name: "delta", color: COLORS.blue, x: data.strikes, y: data.delta }] });
  lineChart(byId("chain-gamma"), { xLabel: "K", yLabel: "Γ", height: 240, vlines: strikeLine,
    series: [{ name: "gamma", color: COLORS.blue, x: data.strikes, y: data.gamma }] });
  const host = byId("chain-out");
  host.replaceChildren();
  const check = data.greeks_check;
  makeTable(host, ["", "value"], [
    [`41 strikes, one recursion (N = 512)`, millis(data.chain_ms)],
    ["41 strikes one at a time (estimated from 3)", millis(data.one_by_one_ms)],
    [`delta at K = ${caseInput.strike}: series / bump ±${fixed(check.bump, 3)} in S`, `${fixed(check.delta, 6)} / ${fixed(check.delta_fd, 6)}`],
    [`gamma at K = ${caseInput.strike}: series / bump`, `${fixed(check.gamma, 6)} / ${fixed(check.gamma_fd, 6)}`],
  ], [1]);
  paragraph(host, "Deep enough in the money, the price meets intrinsic and the option is exercised now: there delta is exactly ±1 and gamma 0 (the floor in cos_py.american), so gamma drops to zero at that strike. Narrow the range and that region leaves the chart.", "note");
}

// ---- 8. implied vols --------------------------------------------------------------------------------

let ivData = null;

function drawIvColumn() {
  if (!ivData) return;
  const position = Number(byId("iv-pick").value);
  const column = (matrix) => matrix.map((row) => row[position]);
  const target = ivData.prices[position];
  const result = ivData.library[position];
  lineChart(byId("iv-column"), {
    xLabel: "σ (total, log scale)", yLabel: "price", logX: true, height: 280,
    series: [
      { name: "coarse grid (12 log-spaced σ)", color: COLORS.gray, kind: "points", x: ivData.coarse, y: column(ivData.coarse_prices) },
      { name: `fine grid (${ivData.fine.length} σ, ratio 1.03)`, color: COLORS.blue, kind: "points", radius: 3, x: ivData.fine, y: column(ivData.fine_prices) },
    ],
    hlines: [{ y: target, label: `target ${fixed(target, 4)}` }],
    vlines: result ? [{ x: result, label: `σ = ${fixed(result, 5)}` }] : [],
  });
  const fineLow = ivData.fine[0], fineHigh = ivData.fine[ivData.fine.length - 1];
  const inside = (sigma) => sigma >= fineLow * 0.98 && sigma <= fineHigh * 1.02;
  const coarseInside = ivData.coarse.map((sigma, index) => [sigma, column(ivData.coarse_prices)[index]]).filter(([sigma]) => inside(sigma));
  lineChart(byId("iv-column-fine"), {
    xLabel: "σ (total)", yLabel: "price", height: 280, xDomain: [fineLow * 0.98, fineHigh * 1.02],
    series: [
      { name: "fine grid", color: COLORS.blue, kind: "points", radius: 3.5, x: ivData.fine, y: column(ivData.fine_prices) },
      { name: "coarse grid", color: COLORS.gray, kind: "points", x: coarseInside.map((pair) => pair[0]), y: coarseInside.map((pair) => pair[1]) },
    ],
    hlines: [{ y: target, label: `target ${fixed(target, 4)}` }],
    vlines: result ? [{ x: result, label: `σ = ${fixed(result, 5)}` }] : [],
  });
}

async function renderImpliedVols(caseInput) {
  ivData = await post("/api/implied_vols", { ...caseInput, skew: Number(byId("iv-skew").value), curvature: Number(byId("iv-curv").value) });
  const picker = byId("iv-pick");
  const previous = picker.value;
  picker.replaceChildren(...ivData.strikes.map((strike, position) => {
    const option = document.createElement("option");
    option.value = position;
    option.textContent = fixed(strike, 2);
    return option;
  }));
  picker.value = previous && Number(previous) < ivData.strikes.length ? previous : String(Math.floor(ivData.strikes.length / 2));
  lineChart(byId("iv-smile"), {
    xLabel: "K", yLabel: "σ total", height: 280,
    series: [
      { name: "true vol", color: COLORS.gray, width: 3, x: ivData.strikes, y: ivData.true_vol },
      { name: "after the coarse grid", color: COLORS.orange, kind: "points", radius: 3, x: ivData.strikes, y: ivData.iv_coarse },
      { name: "library result", color: COLORS.blue, kind: "points", x: ivData.strikes, y: ivData.library },
    ],
    vlines: [{ x: caseInput.spot, label: "S" }],
  });
  const errors = ivData.library.map((value, position) => (value ? value - ivData.true_vol[position] : null));
  lineChart(byId("iv-err"), {
    xLabel: "K", yLabel: "σ error", height: 220,
    series: [{ name: "library − true", color: COLORS.blue, kind: "points", x: ivData.strikes, y: errors }],
    hlines: [{ y: 0 }],
    yFormat: (value) => formatNumber(value, 2),
  });
  drawIvColumn();
  const host = byId("iv-out");
  host.replaceChildren();
  const exercised = ivData.library.filter((value) => value === 0).length;
  makeTable(host, ["", "value"], [
    ["17 strikes by the chain inverter", millis(ivData.library_ms)],
    [`one strike (K = ${fixed(ivData.single_strike, 2)}) by Brent root search`, `${millis(ivData.single_ms)}, σ = ${fixed(ivData.single_iv, 6)}`],
    ["strikes at the exercise sentinel 0.0", `${exercised} (in the money, price at intrinsic)`],
    ["max |error| on non-sentinel strikes", sci(Math.max(...errors.filter((value) => value !== null).map(Math.abs)))],
  ], [1]);
  makeTable(host, ["sentinel case (S = 100, D = 0.999, F = 100.08)", "cos_implied_vol"],
    ivData.sentinels.map((row) => [row.quote, row.iv === null ? "NaN" : String(row.iv === 0 ? "0.0" : fixed(row.iv, 6))]), [1]);
}

// ---- 9. forward band --------------------------------------------------------------------------------

let forwardData = null;

function drawIntervals() {
  if (!forwardData) return;
  const row = forwardData.trace[Number(byId("fw-pick").value)];
  if (!row) return;
  lineChart(byId("fw-intervals"), {
    xLabel: "K", yLabel: "σ total (bid – ask)", height: 280,
    series: [
      { name: "call [bid vol, ask vol]", color: COLORS.blue, kind: "range", offset: -4, x: forwardData.chosen, lo: row.call_bid, hi: row.call_ask },
      { name: "put [bid vol, ask vol]", color: COLORS.orange, kind: "range", offset: 4, x: forwardData.chosen, lo: row.put_bid, hi: row.put_ask },
    ],
    yFormat: (value) => formatNumber(value, 3),
  });
}

async function runForward() {
  const button = byId("fw-run");
  button.disabled = true;
  byId("fw-status").textContent = "Running forward_band_cos…";
  await section("forward", async () => {
    forwardData = await post("/api/forward", { ...readCase(), spread: Number(byId("fw-spread").value) / 100,
      n_strikes: Number(byId("fw-n").value), bad_quote: Number(byId("fw-bad").value), skew: Number(byId("fw-skew").value) });
    const [bandBid, bandAsk] = forwardData.band;
    const host = byId("fw-out");
    host.replaceChildren();
    makeTable(host, ["", "value"], [
      ["true forward (used to make the quotes)", fixed(forwardData.true_forward, 6)],
      ["parity start (mean of K + (C_mid − P_mid)/D)", fixed(forwardData.start, 6)],
      ["band [F_bid, F_ask]", `[${fixed(bandBid, 6)}, ${fixed(bandAsk, 6)}]`],
      ["band width", fixed(bandAsk - bandBid, 6)],
      ["true F inside the band", forwardData.true_forward >= bandBid && forwardData.true_forward <= bandAsk ? "yes" : "no"],
      ["trial forwards priced", forwardData.trace.length],
      ["usable strikes / chosen", `${forwardData.usable.filter(Boolean).length} / ${forwardData.chosen.length}`],
      ["marked-up strike", forwardData.bad_strike === null ? "none" : fixed(forwardData.bad_strike, 2)],
      ["time", millis(forwardData.band_ms)],
    ], [1]);
    paragraph(host, "The parity start is biased: C − P = D(F − K) only holds for Europeans, and the call's and the put's early-exercise premia differ. Whichever is larger moves the start: dividends ahead make the call's large and push it up, a high rate makes the put's large and pulls it down. That bias is why the forward is searched for with the American model instead.", "note");
    const forwards = forwardData.trace.map((row) => row.forward);
    lineChart(byId("fw-balance"), {
      xLabel: "trial F", yLabel: "#too high − #too low", height: 280,
      series: [{ name: "balance", color: COLORS.blue, kind: "step", x: forwards, y: forwardData.trace.map((row) => row.balance) },
        { name: "trial forwards", color: COLORS.blue, kind: "points", radius: 3, x: forwards, y: forwardData.trace.map((row) => row.balance), hideLegend: true }],
      vlines: [{ x: forwardData.true_forward, label: "true F" }, { x: bandBid, label: "F_bid" }, { x: bandAsk, label: "F_ask" }],
      xFormat: (value) => formatNumber(value, 6),
    });
    const picker = byId("fw-pick");
    const middle = 0.5 * (bandBid + bandAsk);
    let nearest = 0;
    forwards.forEach((value, position) => { if (Math.abs(value - middle) < Math.abs(forwards[nearest] - middle)) nearest = position; });
    picker.replaceChildren(...forwards.map((value, position) => {
      const option = document.createElement("option");
      option.value = position;
      option.textContent = `${fixed(value, 5)}  (balance ${forwardData.trace[position].balance})`;
      return option;
    }));
    picker.value = String(nearest);
    drawIntervals();
    voteMatrix(byId("fw-votes"), {
      rows: forwardData.chosen.map((strike) => fixed(strike, 1)),
      columns: forwards,
      votes: forwardData.trace.map((row) => row.votes),
    });
  });
  byId("fw-status").textContent = "Done. Change the inputs and run again.";
  button.disabled = false;
}

// ---- 10. validation ---------------------------------------------------------------------------------

async function renderValidation() {
  const response = await fetch("/api/validation");
  const data = await response.json();
  const host = byId("val-out");
  host.replaceChildren();
  makeTable(host, ["case", "N", "quadrature", "COS", "COS − quadrature", "time"],
    data.rows.map((row) => [row.case, row.N, fixed(row.reference, 10), fixed(row.cos, 10), sci(row.error), millis(row.ms)]),
    [1, 2, 3, 4, 5]);
  const speed = data.speed;
  makeTable(host, [`one daily Bermudan put, ${speed.n_steps} steps, N = ${speed.N}`, "time", "price"], [
    ["Python loop (_Cos.run, SciPy FFT)", millis(speed.python_ms), fixed(speed.python_price, 10)],
    ["compiled (bermudan_pass, own FFT, no GIL)", millis(speed.compiled_ms), fixed(speed.compiled_price, 10)],
  ], [1, 2]);
}

// ---- wiring -----------------------------------------------------------------------------------------

async function refreshAll() {
  const caseInput = readCase();
  showDerived(caseInput);
  await Promise.all([
    section("overview", async () => { const overview = await renderOverview(caseInput); renderConventions(caseInput, overview); }),
    section("cos", () => renderDensity(caseInput)),
    section("recursion", () => renderRecursion(caseInput)),
    section("dividends", () => renderDividends(caseInput)),
    section("frequency", () => renderFrequency(caseInput)),
    section("chain", () => renderChain(caseInput)),
    section("ivs", () => renderImpliedVols(caseInput)),
  ]);
}

function debounce(func, delay) {
  let timer = null;
  return (...args) => { clearTimeout(timer); timer = setTimeout(() => func(...args), delay); };
}

const refreshSoon = debounce(refreshAll, 450);
form.addEventListener("input", refreshSoon);
form.addEventListener("submit", (event) => event.preventDefault());
byId("terms").addEventListener("input", debounce(() => section("cos", () => renderDensity(readCase())), 120));
for (const name of ["chain-lo", "chain-hi"]) byId(name).addEventListener("input", debounce(() => section("chain", () => renderChain(readCase())), 400));
for (const name of ["iv-skew", "iv-curv"]) byId(name).addEventListener("input", debounce(() => section("ivs", () => renderImpliedVols(readCase())), 500));
byId("iv-pick").addEventListener("change", drawIvColumn);
byId("fw-run").addEventListener("click", runForward);
byId("fw-pick").addEventListener("change", drawIntervals);

if (window.renderMathInElement) {
  window.renderMathInElement(document.body, {
    delimiters: [{ left: "$$", right: "$$", display: true }, { left: "\\(", right: "\\)", display: false }],
    throwOnError: false,
  });
}
refreshAll();
section("validation", renderValidation);
