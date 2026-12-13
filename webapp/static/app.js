"use strict";

const $ = (sel) => document.querySelector(sel);

const usd = new Intl.NumberFormat("en-US", {
  style: "currency",
  currency: "USD",
  maximumFractionDigits: 0,
});
const usdCompact = (v) => `$${Math.round(v / 1000).toLocaleString("en-US")}k`;

const ORDER = [
  "OverallQual", "GrLivArea", "TotalBsmtSF", "LotArea",
  "GarageCars", "GarageArea", "FullBath", "HalfBath",
  "BedroomAbvGr", "TotRmsAbvGrd", "YearBuilt", "YearRemodAdd", "Fireplaces",
  "Neighborhood", "BldgType", "CentralAir", "KitchenQual", "ExterQual", "GarageType",
];

const WIDE = new Set(["Neighborhood"]);

let meta = null;
let numeric = new Set();
let form = null;
let activePreset = null;

let controller = null;
let timer = null;
let lastValues = null;

init();

async function init() {
  buildSkeleton();
  try {
    const response = await fetch("/api/meta");
    meta = await response.json();
  } catch {
    showBanner("Could not reach the server. Is webapp/app.py running?");
    return;
  }
  if (!meta.ok) {
    showBanner(meta.error || "Metadata unavailable.");
    return;
  }

  numeric = new Set(meta.numeric);
  buildForm();
  buildPresets();
  renderAccuracy();
  buildSkeletonDone();
  request();
}

/* -------------------------------------------------------------- skeleton */

function buildSkeleton() {
  $("#property-form").innerHTML =
    '<p class="form-sub" style="grid-column:1/-1">Loading fields…</p>';
}

function buildSkeletonDone() {}

function showBanner(message) {
  const el = $("#error-banner");
  el.textContent = message;
  el.hidden = false;
}

/* ------------------------------------------------------------------ form */

function fieldOrder(spec) {
  const keys = Object.keys(spec);
  const known = ORDER.filter((k) => keys.includes(k));
  const rest = keys.filter((k) => !ORDER.includes(k));
  return [...known, ...rest];
}

function buildForm() {
  form = $("#property-form");
  form.innerHTML = fieldOrder(meta.fields)
    .map((name) => {
      const spec = meta.fields[name];
      const id = `f-${name}`;
      const wide = WIDE.has(name) ? " wide" : "";
      const unit = spec.unit ? `<span class="unit">${spec.unit}</span>` : "";

      let control;
      if (spec.type === "select") {
        control = `<select id="${id}" data-field="${name}">${spec.options
          .map(
            (opt) =>
              `<option value="${opt.value}" ${
                String(opt.value) === String(spec.default) ? "selected" : ""
              }>${opt.label}</option>`
          )
          .join("")}</select>`;
      } else {
        control = `<input id="${id}" data-field="${name}" type="number"
          value="${spec.default}" ${spec.min != null ? `min="${spec.min}"` : ""}
          ${spec.max != null ? `max="${spec.max}"` : ""}
          step="${spec.step || 1}" inputmode="numeric">`;
      }

      return `<div class="field${wide}">
        <label for="${id}">${spec.label}${unit}</label>
        ${control}
      </div>`;
    })
    .join("");

  form.addEventListener("input", onEdit);
  form.addEventListener("change", onEdit);
}

function buildPresets() {
  const wrap = $("#presets");
  wrap.innerHTML = Object.keys(meta.presets)
    .map((name) => `<button type="button" class="preset" data-preset="${name}">${name}</button>`)
    .join("");
  wrap.addEventListener("click", (event) => {
    const button = event.target.closest(".preset");
    if (!button) return;
    const preset = meta.presets[button.dataset.preset];
    applyValues(preset);
    activePreset = button.dataset.preset;
    wrap.querySelectorAll(".preset").forEach((b) =>
      b.classList.toggle("active", b === button)
    );
    request();
  });
}

function applyValues(values) {
  for (const [name, value] of Object.entries(values)) {
    const input = form.querySelector(`[data-field="${name}"]`);
    if (!input) continue;
    input.value = value;
  }
}

function readValues() {
  const values = {};
  form.querySelectorAll("[data-field]").forEach((input) => {
    const name = input.dataset.field;
    const spec = meta.fields[name];
    if (spec.type === "select") {
      values[name] = numeric.has(name) ? Number(input.value) : input.value;
    } else {
      const parsed = Number(input.value);
      values[name] = Number.isFinite(parsed) ? parsed : spec.default;
    }
  });
  return values;
}

/* -------------------------------------------------------------- requests */

function onEdit() {
  clearTimeout(timer);
  timer = setTimeout(request, 160);
}

async function request() {
  const values = readValues();
  if (JSON.stringify(values) === JSON.stringify(lastValues)) return;

  if (controller) controller.abort();
  controller = new AbortController();

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(values),
      signal: controller.signal,
    });
    const payload = await response.json();
    if (!payload.ok) {
      showResultError(payload.error || "Prediction failed.");
      return;
    }
    lastValues = values;
    renderResult(payload, values);
  } catch (err) {
    if (err.name === "AbortError") return;
    showResultError("Could not reach the server.");
  }
}

/* ---------------------------------------------------------------- render */

function renderResult(data, values) {
  const price = $("#price");
  price.textContent = usd.format(data.price);
  price.classList.remove("flash");
  void price.offsetWidth;
  price.classList.add("flash");

  $("#range").textContent = `${usd.format(data.low)} – ${usd.format(data.high)} typical range`;
  $("#ppsf").textContent = data.price_per_sqft
    ? `$${data.price_per_sqft.toFixed(0)} / sq ft`
    : "—";
  $("#area").textContent = `${Number(values.GrLivArea).toLocaleString("en-US")} sq ft`;

  $("#result-error").hidden = true;
}

function showResultError(message) {
  const el = $("#result-error");
  el.textContent = message;
  el.hidden = false;
}

function renderAccuracy() {
  const metrics = meta.metrics || {};
  const xgb = metrics.XGBoost;
  if (!xgb) return;

  $("#hero-stats").innerHTML = `
    <div class="hero-stat"><strong>${xgb.R2.toFixed(3)}</strong><span>test R²</span></div>
    <div class="hero-stat"><strong>${usdCompact(xgb.MAE)}</strong><span>avg. error</span></div>
    <div class="hero-stat"><strong>${meta.dataset.rows.toLocaleString("en-US")}</strong><span>real sales</span></div>`;

  $("#acc-r2").textContent = xgb.R2.toFixed(3);
  $("#acc-mae").textContent = usdCompact(xgb.MAE);
  $("#acc-rmse").textContent = usdCompact(xgb.RMSE);

  const labels = {
    XGBoost: "XGBoost",
    "Linear regression": "Linear regression",
    "Random forest": "Random forest",
    "Mean baseline": "Mean baseline",
  };

  $("#accuracy-rows").innerHTML = ["XGBoost", "Linear regression", "Random forest", "Mean baseline"]
    .filter((key) => metrics[key])
    .map((key) => {
      const m = metrics[key];
      return `<tr class="${key === "XGBoost" ? "best" : ""}">
        <td>${labels[key]}</td>
        <td class="num">${usd.format(m.MAE)}</td>
        <td class="num">${usd.format(m.RMSE)}</td>
        <td class="num">${m.R2.toFixed(3)}</td>
      </tr>`;
    })
    .join("");

  $("#accuracy-sub").textContent =
    `Every number below comes from ${meta.test_rows.toLocaleString("en-US")} homes the ` +
    `model never saw during training (${meta.dataset.source}).`;
}
