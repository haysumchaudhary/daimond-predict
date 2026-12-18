/* Diamond AI Quant Terminal — Frontend State & API Controller */
(() => {
  // Same-origin by default (works on Vercel, on uvicorn at :8000, or any host serving API + UI together).
  // Only fall back to the local API when the UI is opened as a file:// page or served by a separate
  // local static server (e.g. `python -m http.server 3000`).
  const IS_LOCAL_HOST = ["localhost", "127.0.0.1", "[::1]", ""].includes(window.location.hostname);
  const API_URL =
    window.location.protocol === "file:" ||
    (IS_LOCAL_HOST && window.location.port && window.location.port !== "8000")
      ? "http://localhost:8000"
      : "";

  const $ = (id) => document.getElementById(id);
  const usd = (n) => (n == null ? "--" : "$" + Math.round(Number(n)).toLocaleString("en-US"));

  const state = {
    cut: "Ideal",
    color: "G",
    clarity: "VS2",
    origin: "natural",
    horizon: 24,
    scenario: "base",
    mktMode: "macro",
    mktZoom: 108,
    geomStats: null,
    lastValuation: null,
    lastForecast: null,
    marketData: null,
    diagData: null,
    portfolioData: null,
    watchlist: [],
    d3d: null,
  };

  const OPTIONS = {
    cut: ["Fair", "Good", "Very Good", "Premium", "Ideal"],
    color: ["D", "E", "F", "G", "H", "I", "J"],
    clarity: ["IF", "VVS1", "VVS2", "VS1", "VS2", "SI1", "SI2", "I1"],
  };

  const PRESETS = {
    bench1ct: { carat: 1.0, cut: "Ideal", color: "G", clarity: "VS2", origin: "natural", cert: "GIA", asking: 4700 },
    lux2ct: { carat: 2.02, cut: "Ideal", color: "F", clarity: "VS1", origin: "natural", cert: "GIA", asking: 21500 },
    lgd2ct: { carat: 2.05, cut: "Ideal", color: "E", clarity: "VS1", origin: "lab_grown", cert: "IGI", asking: 2100 },
    rare3ct: { carat: 3.2, cut: "Premium", color: "G", clarity: "VVS2", origin: "natural", cert: "GIA", asking: 48000 },
  };

  async function api(path, opts = {}) {
    const res = await fetch(`${API_URL}${path}`, opts);
    if (!res.ok) {
      let msg = `Request failed (${res.status})`;
      try {
        const j = await res.json();
        if (j.detail) msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
      } catch (_) {}
      throw new Error(msg);
    }
    return res.json();
  }

  /* ==================== THEME & NAVIGATION ==================== */
  function initTheme() {
    $("theme-toggle").addEventListener("click", () => {
      const root = document.documentElement;
      const next = root.getAttribute("data-theme") === "light" ? "dark" : "light";
      root.setAttribute("data-theme", next);
      repaintVisibleCharts();
    });
  }

  function repaintVisibleCharts() {
    document.querySelectorAll(".tab-panel.active canvas").forEach((cv) => {
      if (typeof cv._repaint === "function") cv._repaint();
    });
  }

  function switchTab(tabName) {
    document.querySelectorAll(".nav-tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabName}`));
    if (tabName === "forecast") loadForecast();
    if (tabName === "market") loadMarketOverview();
    if (tabName === "diagnostics") loadDiagnostics();
    setTimeout(repaintVisibleCharts, 40);
  }

  function initNavigation() {
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
    window.addEventListener("resize", () => setTimeout(repaintVisibleCharts, 80));
  }

  /* ==================== PILLS & INPUT BINDINGS ==================== */
  function renderPills(containerId, values, key) {
    const el = $(containerId);
    el.innerHTML = values
      .map((v) => `<button type="button" class="pill ${v === state[key] ? "active" : ""}" data-v="${v}">${v}</button>`)
      .join("");
    el.querySelectorAll(".pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        state[key] = btn.dataset.v;
        el.querySelectorAll(".pill").forEach((b) => b.classList.toggle("active", b.dataset.v === state[key]));
        if (key === "cut" && $("use-geometry").checked) autoFitGeometry();
        sync3D();
      });
    });
  }

  function autoFitGeometry() {
    const carat = Math.max(0.2, parseFloat($("carat").value) || 1.0);
    const stats = (state.geomStats && state.geomStats[state.cut]) || { depth: 61.8, table: 56.0 };
    const diam = 6.42 * Math.pow(carat, 1 / 3);
    const z = diam * (stats.depth / 100);
    $("depth").value = stats.depth.toFixed(1);
    $("table").value = stats.table.toFixed(1);
    $("dim-x").value = diam.toFixed(2);
    $("dim-y").value = diam.toFixed(2);
    $("dim-z").value = z.toFixed(2);
    sync3D();
  }

  function sync3D() {
    const carat = parseFloat($("carat").value) || 1.0;
    const depth = parseFloat($("depth").value) || 61.8;
    const table = parseFloat($("table").value) || 56.0;
    const x = parseFloat($("dim-x").value) || 6.42;
    const y = parseFloat($("dim-y").value) || 6.42;
    const lw = x / Math.max(y, 0.1);
    $("d3d-metrics").textContent = `Depth ${depth.toFixed(1)}% • Table ${table.toFixed(1)}% • L/W ${lw.toFixed(3)}`;
    if (state.d3d) {
      state.d3d.setSpec({ carat, depth, table, lw, color: state.color, cut: state.cut });
    }
  }

  function getDiamondPayload() {
    const body = {
      carat: parseFloat($("carat").value),
      cut: state.cut,
      color: state.color,
      clarity: state.clarity,
      origin: state.origin,
      cert: $("cert").value,
    };
    const ask = parseFloat($("asking-price").value);
    if (!Number.isNaN(ask) && ask > 0) body.asking_price = ask;

    if ($("use-geometry").checked) {
      body.depth = parseFloat($("depth").value);
      body.table = parseFloat($("table").value);
      body.x = parseFloat($("dim-x").value);
      body.y = parseFloat($("dim-y").value);
      body.z = parseFloat($("dim-z").value);
    }
    return body;
  }

  function initInputs() {
    renderPills("cut-pills", OPTIONS.cut, "cut");
    renderPills("color-pills", OPTIONS.color, "color");
    renderPills("clarity-pills", OPTIONS.clarity, "clarity");

    $("carat-slider").addEventListener("input", (e) => {
      const v = parseFloat(e.target.value);
      $("carat").value = v.toFixed(2);
      $("carat-readout").textContent = `${v.toFixed(2)} ct`;
      autoFitGeometry();
    });

    $("carat").addEventListener("input", (e) => {
      const v = parseFloat(e.target.value) || 1.0;
      $("carat-slider").value = Math.min(5, Math.max(0.2, v));
      $("carat-readout").textContent = `${v.toFixed(2)} ct`;
      autoFitGeometry();
    });

    ["depth", "table", "dim-x", "dim-y", "dim-z"].forEach((id) => {
      $(id).addEventListener("input", sync3D);
    });

    $("use-geometry").addEventListener("change", (e) => {
      $("geom-inputs").style.opacity = e.target.checked ? "1" : "0.45";
      $("mode-badge").textContent = e.target.checked ? "4C + Geometry" : "4C Core Only";
    });

    $("btn-autofit").addEventListener("click", autoFitGeometry);

    $("origin-seg").querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.origin = btn.dataset.val;
        $("origin-seg").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        $("cert").value = state.origin === "lab_grown" ? "IGI" : "GIA";
        runValuation();
      });
    });

    document.querySelectorAll(".preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = PRESETS[btn.dataset.preset];
        if (!p) return;
        $("carat").value = p.carat.toFixed(2);
        $("carat-slider").value = Math.min(5, p.carat);
        $("carat-readout").textContent = `${p.carat.toFixed(2)} ct`;
        state.cut = p.cut;
        state.color = p.color;
        state.clarity = p.clarity;
        state.origin = p.origin;
        $("cert").value = p.cert;
        $("asking-price").value = p.asking;
        renderPills("cut-pills", OPTIONS.cut, "cut");
        renderPills("color-pills", OPTIONS.color, "color");
        renderPills("clarity-pills", OPTIONS.clarity, "clarity");
        $("origin-seg").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.val === p.origin));
        autoFitGeometry();
        runValuation();
      });
    });

    $("val-form").addEventListener("submit", (e) => {
      e.preventDefault();
      runValuation();
    });

    $("btn-send-forecast").addEventListener("click", () => switchTab("forecast"));
    $("btn-pin-stone").addEventListener("click", pinCurrentStone);
    $("btn-clear-pins").addEventListener("click", () => { state.watchlist = []; renderWatchlist(); });
    $("btn-watchlist-to-batch").addEventListener("click", sendWatchlistToPortfolio);
  }

  /* ==================== TAB 01: VALUATION ==================== */
  async function runValuation() {
    const errEl = $("val-error");
    errEl.classList.add("hidden");
    $("btn-predict").disabled = true;
    $("btn-predict").textContent = "Computing…";
    try {
      const payload = getDiamondPayload();
      const data = await api("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      state.lastValuation = { input: payload, result: data };
      renderValuation(data, payload);
    } catch (err) {
      errEl.textContent = `Valuation Error: ${err.message}`;
      errEl.classList.remove("hidden");
    } finally {
      $("btn-predict").disabled = false;
      $("btn-predict").textContent = "Run AI Valuation";
    }
  }

  function renderValuation(r, input) {
    $("out-estimate").textContent = usd(r.estimate);
    $("out-range-text").textContent = `80% Conformal Fair Range: ${usd(r.range_low)} to ${usd(r.range_high)} (${r.prediction_mode === "full_geometry" ? "Full Geometry Ensemble" : "4C Core Ensemble"})`;
    $("out-ppc").textContent = `${usd(r.price_per_carat)}/ct`;
    $("out-prop-score").textContent = `${r.proportion_score} (${r.proportion_tier})`;
    $("out-hist-est").textContent = usd(r.historical_estimate);
    $("mode-badge").textContent = r.prediction_mode === "full_geometry" ? "4C + Geometry" : "4C Core Only";

    const vBadge = $("out-verdict");
    const titles = { good_deal: "GOOD DEAL", fair: "FAIR PRICE", overpriced: "OVERPRICED" };
    vBadge.className = "verdict-badge " + (r.verdict || "");
    vBadge.textContent = r.verdict ? titles[r.verdict] : `${input.origin === "lab_grown" ? "LAB-GROWN" : "NATURAL"} ESTIMATE`;

    if (r.verdict) {
      const diffAbs = Math.abs(r.difference_pct);
      const dir = r.difference_pct < 0 ? "below" : "above";
      const savText = r.savings_usd >= 0
        ? `Potential savings of <strong>${usd(r.savings_usd)}</strong> vs. 2026 fair value.`
        : `Asking price carries a <strong>${usd(Math.abs(r.savings_usd))}</strong> premium above 2026 fair value.`;
      $("out-verdict-note").innerHTML = `Seller asking ${usd(r.asking_price)} is <strong>${diffAbs}% ${dir}</strong> our calibrated estimate. ${savText}`;
    } else {
      $("out-verdict-note").textContent = `Calibrated to ${r.calibration.latest_month} market (IDEX Natural ${r.calibration.natural_idex_index} • LGD 1ct ${usd(r.calibration.lab_grown_1ct_usd)} • Cert ${r.calibration.cert}).`;
    }

    $("out-low-conf").classList.toggle("hidden", !r.low_confidence);

    // Range Gauge Positioning
    const lo = Math.min(r.range_low, r.asking_price ?? Infinity) * 0.86;
    const hi = Math.max(r.range_high, r.asking_price ?? 0) * 1.14;
    const pct = (v) => `${Math.max(6, Math.min(94, ((v - lo) / Math.max(hi - lo, 1)) * 100)).toFixed(1)}%`;
    const leftPct = ((r.range_low - lo) / Math.max(hi - lo, 1)) * 100;
    const rightPct = ((r.range_high - lo) / Math.max(hi - lo, 1)) * 100;
    $("gauge-band").style.left = `${leftPct.toFixed(1)}%`;
    $("gauge-band").style.width = `${Math.max(4, rightPct - leftPct).toFixed(1)}%`;
    $("pin-est").style.left = pct(r.estimate);
    $("g-lo").textContent = `Good Deal < ${usd(r.range_low)}`;
    $("g-mid").textContent = `Fair: ${usd(r.estimate)}`;
    $("g-hi").textContent = `Overpriced > ${usd(r.range_high)}`;

    if (r.asking_price) {
      $("pin-ask").classList.remove("hidden");
      $("pin-ask").style.left = pct(r.asking_price);
      $("pin-ask").querySelector("span").textContent = `ASK ${usd(r.asking_price)}`;
    } else {
      $("pin-ask").classList.add("hidden");
    }

    // Waterfall Chart
    if (r.explanation) {
      $("attr-ref").textContent = `vs. ${r.explanation.reference_spec}`;
      DiamondCharts.drawWaterfall($("waterfall-canvas"), r.explanation.attributions, r.estimate);
      renderSensitivityMatrix(r.explanation);
    }

    // Comps Table
    renderComps(r.recent_comps || []);
  }

  function renderSensitivityMatrix(exp) {
    const clarities = exp.sensitivity_clarities || [];
    const rows = exp.sensitivity_matrix || [];
    let html = `<table class="matrix-table"><thead><tr><th>Col \\ Cla</th>${clarities.map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>`;
    rows.forEach((row) => {
      html += `<tr><th>${row.color}</th>`;
      row.cells.forEach((cell) => {
        html += `<td><button type="button" class="m-cell ${cell.is_current ? "current" : ""}" data-col="${cell.color}" data-cla="${cell.clarity}">${usd(cell.price)}</button></td>`;
      });
      html += `</tr>`;
    });
    html += `</tbody></table>`;
    $("sensitivity-matrix").innerHTML = html;

    $("sensitivity-matrix").querySelectorAll(".m-cell").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.color = btn.dataset.col;
        state.clarity = btn.dataset.cla;
        renderPills("color-pills", OPTIONS.color, "color");
        renderPills("clarity-pills", OPTIONS.clarity, "clarity");
        sync3D();
        runValuation();
      });
    });
  }

  function renderComps(comps) {
    const tbody = $("comps-table").querySelector("tbody");
    tbody.innerHTML = comps
      .map(
        (c) => `<tr>
        <td class="mono">${c.date}</td>
        <td><span class="tag ${c.origin === "natural" ? "nat" : "lgd"}">${c.origin === "natural" ? "Natural" : "Lab-Grown"}</span></td>
        <td class="mono">${c.cert}</td>
        <td class="mono">${c.carat.toFixed(2)}</td>
        <td>${c.cut}</td>
        <td class="mono">${c.color}</td>
        <td class="mono">${c.clarity}</td>
        <td class="mono">${usd(c.fair_market_usd)}</td>
        <td class="mono">${usd(c.asking_price_usd)}</td>
        <td class="mono">${usd(c.price_per_carat)}</td>
        <td class="mono">${c.similarity_pct}%</td>
      </tr>`
      )
      .join("");
  }

  function pinCurrentStone() {
    if (!state.lastValuation) return;
    const { input, result } = state.lastValuation;
    state.watchlist.unshift({ input, result });
    state.watchlist = state.watchlist.slice(0, 10);
    renderWatchlist();
  }

  function renderWatchlist() {
    $("pin-count").textContent = state.watchlist.length;
    const empty = state.watchlist.length === 0;
    $("watchlist-empty").classList.toggle("hidden", !empty);
    $("watchlist-wrap").classList.toggle("hidden", empty);
    if (empty) return;
    $("watchlist-table").querySelector("tbody").innerHTML = state.watchlist
      .map((w, idx) => {
        const i = w.input, r = w.result;
        return `<tr>
          <td><strong>${i.carat.toFixed(2)} ct</strong> ${i.cut} ${i.color} ${i.clarity}</td>
          <td><span class="tag ${i.origin === "natural" ? "nat" : "lgd"}">${i.origin === "natural" ? "Natural" : "LGD"}</span></td>
          <td class="mono">${i.cert}</td>
          <td class="mono">${usd(r.estimate)}</td>
          <td class="mono">${i.asking_price ? usd(i.asking_price) : "--"}</td>
          <td>${r.verdict ? `<span class="tag ${r.verdict}">${r.verdict.replace("_", " ")}</span>` : "--"}</td>
          <td class="mono">${usd(r.price_per_carat)}</td>
          <td><button type="button" class="btn-ghost" data-load-pin="${idx}">Load</button></td>
        </tr>`;
      })
      .join("");

    $("watchlist-table").querySelectorAll("[data-load-pin]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const w = state.watchlist[Number(btn.dataset.loadPin)];
        if (!w) return;
        const i = w.input;
        $("carat").value = i.carat.toFixed(2);
        $("carat-slider").value = Math.min(5, i.carat);
        $("carat-readout").textContent = `${i.carat.toFixed(2)} ct`;
        state.cut = i.cut; state.color = i.color; state.clarity = i.clarity; state.origin = i.origin;
        $("cert").value = i.cert;
        $("asking-price").value = i.asking_price || "";
        renderPills("cut-pills", OPTIONS.cut, "cut");
        renderPills("color-pills", OPTIONS.color, "color");
        renderPills("clarity-pills", OPTIONS.clarity, "clarity");
        $("origin-seg").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.val === i.origin));
        sync3D();
        runValuation();
      });
    });
  }

  function sendWatchlistToPortfolio() {
    if (!state.watchlist.length) return;
    const lines = ["carat,cut,color,clarity,origin,cert,asking_price"];
    state.watchlist.forEach(({ input }) => {
      lines.push(`${input.carat},${input.cut},${input.color},${input.clarity},${input.origin},${input.cert},${input.asking_price || ""}`);
    });
    $("port-textarea").value = lines.join("\n");
    switchTab("portfolio");
    runPortfolioBatch();
  }

  /* ==================== TAB 02: FUTURE FORECASTER ==================== */
  function initForecastControls() {
    $("horizon-seg").querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.horizon = Number(btn.dataset.h);
        $("horizon-seg").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        loadForecast();
      });
    });

    $("scenario-cards").querySelectorAll(".scen-card").forEach((card) => {
      card.addEventListener("click", () => {
        state.scenario = card.dataset.scen;
        $("scenario-cards").querySelectorAll(".scen-card").forEach((c) => c.classList.toggle("active", c === card));
        loadForecast();
      });
    });

    [["sl-supply", "lbl-supply"], ["sl-lgd", "lbl-lgd"], ["sl-demand", "lbl-demand"]].forEach(([slId, lblId]) => {
      $(slId).addEventListener("input", () => {
        $(lblId).textContent = $(slId).value;
        state.scenario = "custom";
        $("scenario-cards").querySelectorAll(".scen-card").forEach((c) => c.classList.toggle("active", c.dataset.scen === "custom"));
      });
      $(slId).addEventListener("change", loadForecast);
    });

    $("fc-compare-origin").addEventListener("change", renderForecastChartOnly);
    $("fc-show-submodels").addEventListener("change", renderForecastChartOnly);
  }

  function renderForecastChartOnly() {
    if (!state.lastForecast) return;
    DiamondCharts.drawFanChart($("forecast-canvas"), state.lastForecast, {
      showComp: $("fc-compare-origin").checked,
      showSubmodels: $("fc-show-submodels").checked,
    });
  }

  async function loadForecast() {
    const base = getDiamondPayload();
    $("fc-spec-banner").textContent = `${base.carat.toFixed(2)} ct ${base.cut} ${base.color} ${base.clarity} • ${
      base.origin === "natural" ? "Natural" : "Lab-Grown"
    } (${base.cert})`;

    const req = {
      ...base,
      horizon_months: state.horizon,
      scenario: state.scenario,
      supply_cut_delta: Number($("sl-supply").value),
      lgd_pressure_delta: Number($("sl-lgd").value),
      demand_growth_delta: Number($("sl-demand").value),
    };

    try {
      const res = await api("/forecast/stone", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(req),
      });
      state.lastForecast = res;
      renderForecast(res);
    } catch (err) {
      console.error("Forecast load failed:", err);
    }
  }

  function renderForecast(data) {
    renderForecastChartOnly();

    const sig = data.forecast.timing_signal;
    $("fc-signal-title").textContent = sig.title;
    $("fc-signal-note").textContent = sig.note;
    $("fc-end-chg").textContent = `${sig.projected_end_change_pct >= 0 ? "+" : ""}${sig.projected_end_change_pct}%`;
    $("fc-best-entry").textContent = sig.seasonal_best_entry;

    $("milestones-table").querySelector("tbody").innerHTML = (data.forecast.milestones || [])
      .map(
        (m) => `<tr>
        <td class="mono"><strong>${m.horizon}</strong></td>
        <td class="mono">${m.date}</td>
        <td class="mono">${usd(m.bear_p10_usd)}</td>
        <td class="mono"><strong>${usd(m.expected_usd)}</strong></td>
        <td class="mono">${usd(m.bull_p90_usd)}</td>
        <td class="mono" style="color:${m.change_pct >= 0 ? "var(--accent)" : "var(--bad)"}">${m.change_pct >= 0 ? "+" : ""}${m.change_pct}%</td>
      </tr>`
      )
      .join("");

    const bt = data.backtest;
    $("bt-mape").textContent = `${bt.backtest_mape_pct}%`;
    $("bt-dir").textContent = `${bt.directional_accuracy_pct}%`;
    $("bt-rmse").textContent = bt.backtest_rmse;

    const w = data.forecast.model_weights || {};
    $("fc-weights").innerHTML = Object.entries(w)
      .map(([k, v]) => `<div>• ${k}: <strong>${Math.round(v * 100)}%</strong></div>`)
      .join("");
  }

  /* ==================== TAB 03: RECENT DATA & DRIFT ==================== */
  function initMarketControls() {
    $("mkt-mode-seg").querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.mktMode = btn.dataset.mode;
        $("mkt-mode-seg").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderMarketChart();
      });
    });

    $("mkt-zoom-seg").querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.mktZoom = Number(btn.dataset.zoom);
        $("mkt-zoom-seg").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderMarketChart();
      });
    });

    $("btn-load-sample-csv").addEventListener("click", () => {
      $("csv-textarea").value = [
        "carat,cut,color,clarity,origin,asking_price",
        "1.01,Ideal,G,VS2,natural,3450",
        "1.05,Ideal,F,VS1,natural,5850",
        "1.28,Premium,H,SI1,natural,7900",
        "1.52,Ideal,G,VVS2,natural,11400",
        "2.04,Ideal,E,VS1,natural,27500",
        "0.72,Very Good,F,SI1,natural,1680",
        "1.12,Ideal,E,VVS2,lab_grown,720",
        "2.08,Ideal,F,VS1,lab_grown,1950",
        "2.55,Premium,G,VS2,lab_grown,3600",
        "1.80,Good,I,SI2,natural,11900",
      ].join("\n");
      runCsvAnalysis();
    });

    $("csv-file-input").addEventListener("change", async (e) => {
      const f = e.target.files[0];
      if (!f) return;
      $("csv-textarea").value = await f.text();
      runCsvAnalysis();
    });

    $("btn-run-csv").addEventListener("click", runCsvAnalysis);
  }

  async function loadMarketOverview() {
    if (!state.marketData) {
      state.marketData = await api("/market/overview");
    }
    const d = state.marketData;
    const s = d.snapshot;
    $("mk-idex").textContent = s.natural_idex_index.toFixed(1);
    $("mk-idex-yoy").textContent = `YoY ${s.yoy_pct >= 0 ? "+" : ""}${s.yoy_pct}% • MoM ${s.mom_pct >= 0 ? "+" : ""}${s.mom_pct}%`;
    $("mk-dd").textContent = `${s.drawdown_from_peak_pct}%`;
    $("mk-peak").textContent = `Peak ${s.peak_index} (${s.peak_date})`;
    $("mk-lgd").textContent = usd(s.lab_grown_1ct_usd);
    $("mk-lgd-yoy").textContent = `YoY ${s.lgd_yoy_pct}% • Share ${s.lgd_market_share_pct}%`;
    $("mk-rsi").textContent = s.rsi_14m;
    $("mk-vol").textContent = `6M Vol: ${s.annualized_vol_6m_pct}%`;
    $("mk-psi").textContent = d.drift_vs_training.psi_carat;
    $("mk-drift-sev").textContent = d.drift_vs_training.drift_severity;
    $("mk-regime").textContent = s.regime.phase;
    $("mk-regime-sig").textContent = s.regime.signal;

    renderMarketChart();
    renderSeasonal(d.seasonality);
    renderDriftBox(d.drift_vs_training, d.tier_drawdown_from_2022_peak_pct);
  }

  function renderMarketChart() {
    if (!state.marketData) return;
    const all = state.marketData.monthly_series || [];
    const slice = all.slice(-state.mktZoom);
    const defsMap = {
      macro: [
        { key: "natural_idex_index", label: "IDEX Natural Polished", color: "#38bdf8" },
        { key: "rough_zimnisky_index", label: "Zimnisky Rough Index", color: "#10b981" },
        { key: "china_luxury_demand_idx", label: "China Demand Index", color: "#eab308" },
      ],
      tiers: [
        { key: "tier_05ct_index", label: "0.5 ct Tier", color: "#f43f5e" },
        { key: "tier_10ct_index", label: "1.0 ct Tier", color: "#eab308" },
        { key: "tier_15ct_index", label: "1.5 ct Tier", color: "#38bdf8" },
        { key: "tier_20ct_index", label: "2.0 ct Tier", color: "#a855f7" },
        { key: "tier_30ct_plus_index", label: "3.0+ ct Rare Tier", color: "#10b981" },
      ],
      drivers: [
        { key: "lgd_market_share_pct", label: "LGD US Share %", color: "#eab308" },
        { key: "rough_supply_tightness", label: "Rough Supply Tightness", color: "#38bdf8" },
        { key: "natural_idex_index", label: "IDEX Natural Index", color: "#10b981" },
      ],
    };
    DiamondCharts.drawMultiLine($("market-chart-canvas"), slice, defsMap[state.mktMode]);
  }

  function renderSeasonal(seas) {
    const hm = seas.heatmap || [];
    const months = seas.month_names || [];
    let html = `<table class="hm-table"><thead><tr><th>Year</th>${months.map((m) => `<th>${m}</th>`).join("")}</tr></thead><tbody>`;
    hm.forEach((row) => {
      html += `<tr><th>${row.year}</th>`;
      row.months.forEach((val) => {
        if (val === null) { html += `<td>--</td>`; return; }
        const intensity = Math.min(0.65, Math.abs(val) * 0.14 + 0.08);
        const bg = val >= 0 ? `rgba(16,185,129,${intensity})` : `rgba(244,63,94,${intensity})`;
        html += `<td style="background:${bg}">${val >= 0 ? "+" : ""}${val.toFixed(1)}</td>`;
      });
      html += `</tr>`;
    });
    html += `</tbody></table>`;
    $("seasonal-heatmap").innerHTML = html;

    const avgItems = (seas.avg_by_month || []).map((m) => ({ label: m.month, value: m.avg_mom_pct }));
    DiamondCharts.drawBarChart($("seasonal-bar-canvas"), avgItems, { valueFmt: (v) => `${v >= 0 ? "+" : ""}${v}%` });
  }

  function renderDriftBox(dr, tierDd) {
    $("ks-badge").textContent = `KS=${dr.ks_statistic} (p=${dr.ks_p_value})`;
    $("drift-cards").innerHTML = `
      <div class="mini-kpi"><span class="mk-lbl">BASELINE VS RECENT CARAT</span><span class="mk-val mono">${dr.baseline_mean_carat} → ${dr.recent_mean_carat} ct (${dr.carat_shift_pct >= 0 ? "+" : ""}${dr.carat_shift_pct}%)</span></div>
      <div class="mini-kpi"><span class="mk-lbl">IDEAL CUT MIX SHIFT</span><span class="mk-val mono">${dr.baseline_ideal_share_pct}% → ${dr.recent_ideal_share_pct}%</span></div>
      <div class="mini-kpi"><span class="mk-lbl">POPULATION STABILITY (PSI)</span><span class="mk-val mono">${dr.psi_carat} (${dr.drift_severity})</span></div>
      <div class="mini-kpi"><span class="mk-lbl">RECENT LISTINGS ANALYZED</span><span class="mk-val mono">${dr.n_recent_rows.toLocaleString()} stones</span></div>
    `;
    const tierItems = Object.entries(tierDd || {}).map(([k, v]) => ({ label: k, value: v }));
    DiamondCharts.drawBarChart($("tier-dd-canvas"), tierItems, { valueFmt: (v) => `${v}%` });
  }

  async function runCsvAnalysis() {
    const csvText = $("csv-textarea").value.trim();
    if (!csvText) return;
    try {
      const res = await api("/market/analyze-csv-text", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ csv_text: csvText }),
      });
      $("csv-analysis-out").classList.remove("hidden");
      const s = res.summary;
      $("csv-kpis").innerHTML = `
        <div class="card kpi-card"><span class="kpi-lbl">VALID ROWS</span><span class="kpi-num mono">${res.rows_analyzed}/${res.rows_parsed}</span></div>
        <div class="card kpi-card"><span class="kpi-lbl">MEDIAN 2026 FAIR</span><span class="kpi-num mono">${usd(s.median_market_fair_usd)}</span></div>
        <div class="card kpi-card"><span class="kpi-lbl">UPLOAD DRIFT PSI</span><span class="kpi-num mono">${res.drift_vs_training.psi_carat}</span><span class="kpi-sub">${res.drift_vs_training.drift_severity}</span></div>
        <div class="card kpi-card"><span class="kpi-lbl">DEAL AUDIT</span><span class="kpi-num mono">${s.deal_breakdown.good_deal}G / ${s.deal_breakdown.fair}F / ${s.deal_breakdown.overpriced}O</span></div>
      `;
      DiamondCharts.drawScatter($("csv-scatter-canvas"), res.scatter_points);

      const combined = [
        ...(res.top_bargains || []).map((r) => ({ ...r, badge: "good_deal", lbl: "BARGAIN" })),
        ...(res.top_overpriced || []).map((r) => ({ ...r, badge: "overpriced", lbl: "OVERPRICED" })),
      ];
      $("csv-outliers-table").querySelector("tbody").innerHTML = combined
        .map(
          (r) => `<tr>
          <td><span class="tag ${r.badge}">${r.lbl}</span></td>
          <td>${r.carat}ct ${r.cut} ${r.color} ${r.clarity}</td>
          <td>${r.origin === "natural" ? "Natural" : "LGD"}</td>
          <td class="mono">${usd(r.market_fair_usd)}</td>
          <td class="mono">${usd(r.asking_price_usd)}</td>
          <td class="mono" style="color:${r.diff_pct <= 0 ? "var(--accent)" : "var(--bad)"}">${r.diff_pct >= 0 ? "+" : ""}${r.diff_pct}%</td>
        </tr>`
        )
        .join("");
    } catch (err) {
      alert(`CSV Analysis failed: ${err.message}`);
    }
  }

  /* ==================== TAB 04: PORTFOLIO & BATCH ==================== */
  function initPortfolioControls() {
    const samplePort = [
      "carat,cut,color,clarity,origin,cert,asking_price",
      "1.00,Ideal,G,VS2,natural,GIA,4200",
      "1.50,Ideal,F,VS1,natural,GIA,12900",
      "2.05,Premium,G,VS2,natural,GIA,24500",
      "0.75,Very Good,H,SI1,natural,GIA,1850",
      "1.25,Ideal,E,VVS2,lab_grown,IGI,920",
      "2.15,Ideal,F,VS1,lab_grown,IGI,2450",
      "3.10,Ideal,G,VS1,natural,GIA,43000",
      "0.90,Good,I,SI2,natural,Uncertified,3200",
    ].join("\n");

    $("port-textarea").value = samplePort;
    $("btn-load-sample-port").addEventListener("click", () => {
      $("port-textarea").value = samplePort;
      runPortfolioBatch();
    });
    $("btn-run-portfolio").addEventListener("click", runPortfolioBatch);
    $("btn-export-port").addEventListener("click", exportPortfolioCsv);
  }

  function parsePortfolioCsv(text) {
    const lines = text.trim().split(/\r?\n/).filter((l) => l.trim());
    if (lines.length < 2) throw new Error("Enter a header row and at least 1 diamond row.");
    const headers = lines[0].split(",").map((h) => h.trim().toLowerCase());
    return lines.slice(1, 61).map((line) => {
      const cols = line.split(",").map((c) => c.trim());
      const obj = {};
      headers.forEach((h, idx) => { obj[h] = cols[idx]; });
      const item = {
        carat: parseFloat(obj.carat),
        cut: obj.cut || "Ideal",
        color: (obj.color || "G").toUpperCase(),
        clarity: (obj.clarity || "VS2").toUpperCase(),
        origin: (obj.origin || "natural").toLowerCase().includes("lab") ? "lab_grown" : "natural",
        cert: obj.cert || "GIA",
      };
      const ask = parseFloat(obj.asking_price || obj.price);
      if (!Number.isNaN(ask) && ask > 0) item.asking_price = ask;
      return item;
    });
  }

  async function runPortfolioBatch() {
    try {
      const items = parsePortfolioCsv($("port-textarea").value);
      const res = await api("/portfolio/batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          items,
          horizon_months: Number($("port-horizon").value),
          scenario: $("port-scenario").value,
        }),
      });
      state.portfolioData = res;
      $("port-results").classList.remove("hidden");

      const s = res.summary;
      const spread = s.total_asking_usd ? s.total_fair_usd - s.total_asking_usd : null;
      $("port-kpis").innerHTML = `
        <div class="card kpi-card"><span class="kpi-lbl">2026 PORTFOLIO FAIR VALUE</span><span class="kpi-num mono">${usd(s.total_fair_usd)}</span><span class="kpi-sub">${res.count} stones audited</span></div>
        <div class="card kpi-card"><span class="kpi-lbl">TOTAL ASKING VS FAIR</span><span class="kpi-num mono">${usd(s.total_asking_usd)}</span><span class="kpi-sub">${spread != null ? (spread >= 0 ? `Net Discount ${usd(spread)}` : `Net Overpay ${usd(-spread)}`) : "No asking prices"}</span></div>
        <div class="card kpi-card"><span class="kpi-lbl">PROJECTED +${res.horizon_months}M VALUE</span><span class="kpi-num mono">${usd(s.total_projected_usd)}</span><span class="kpi-sub" style="color:${s.portfolio_projected_chg_pct >= 0 ? "var(--accent)" : "var(--bad)"}">${s.portfolio_projected_chg_pct >= 0 ? "+" : ""}${s.portfolio_projected_chg_pct}% expected</span></div>
        <div class="card kpi-card"><span class="kpi-lbl">DEAL BREAKDOWN</span><span class="kpi-num mono">${s.verdict_counts.good_deal} Deals • ${s.verdict_counts.fair} Fair</span><span class="kpi-sub">${s.verdict_counts.overpriced} Overpriced</span></div>
      `;

      $("port-table").querySelector("tbody").innerHTML = res.items
        .map(
          (r) => `<tr>
          <td class="mono">${r.index}</td>
          <td class="mono">${r.carat.toFixed(2)}</td>
          <td>${r.cut} / ${r.color} / ${r.clarity}</td>
          <td><span class="tag ${r.origin === "natural" ? "nat" : "lgd"}">${r.origin === "natural" ? "Natural" : "LGD"}</span></td>
          <td class="mono">${r.cert}</td>
          <td class="mono"><strong>${usd(r.fair_usd)}</strong></td>
          <td class="mono small muted">${usd(r.range_low)}–${usd(r.range_high)}</td>
          <td class="mono">${usd(r.asking_usd)}</td>
          <td>${r.verdict ? `<span class="tag ${r.verdict}">${r.verdict.replace("_", " ")}</span>` : "--"}</td>
          <td class="mono">${usd(r.projected_usd)}</td>
          <td class="mono" style="color:${r.projected_chg_pct >= 0 ? "var(--accent)" : "var(--bad)"}">${r.projected_chg_pct >= 0 ? "+" : ""}${r.projected_chg_pct}%</td>
        </tr>`
        )
        .join("");
    } catch (err) {
      alert(`Batch valuation error: ${err.message}`);
    }
  }

  function exportPortfolioCsv() {
    if (!state.portfolioData) { alert("Run batch evaluation first."); return; }
    const cols = ["index", "carat", "cut", "color", "clarity", "origin", "cert", "fair_usd", "range_low", "range_high", "asking_usd", "verdict", "projected_usd", "projected_chg_pct"];
    const lines = [cols.join(","), ...state.portfolioData.items.map((r) => cols.map((c) => r[c] ?? "").join(","))];
    const blob = new Blob([lines.join("\n")], { type: "text/csv" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "diamond_ai_portfolio_report.csv";
    a.click();
  }

  /* ==================== TAB 05: MODEL DIAGNOSTICS ==================== */
  async function loadDiagnostics() {
    if (!state.diagData) {
      state.diagData = await api("/model/diagnostics");
    }
    const m = state.diagData.metrics;
    $("diag-kpis").innerHTML = `
      <div class="card kpi-card"><span class="kpi-lbl">FULL GEOMETRY R² / MAE</span><span class="kpi-num mono">${m.test_r2} / ${usd(m.test_mean_error_usd)}</span><span class="kpi-sub">Median Err ${m.median_error_pct}% (vs ${m.test_4c_median_error_pct}% 4C-only)</span></div>
      <div class="card kpi-card"><span class="kpi-lbl">CONFORMAL 80% COVERAGE</span><span class="kpi-num mono">${(m.range_actually_covers * 100).toFixed(1)}%</span><span class="kpi-sub">Scale ${m.conformal_scale_full} • Target 80.0%</span></div>
      <div class="card kpi-card"><span class="kpi-lbl">CLEAN CORPUS SPLIT</span><span class="kpi-num mono">${m.n_train.toLocaleString()} / ${m.n_test.toLocaleString()}</span><span class="kpi-sub">Dropped ${m.n_dropped} corrupted/duplicate rows</span></div>
      <div class="card kpi-card"><span class="kpi-lbl">TRAINING BENCHMARK TIME</span><span class="kpi-num mono">${m.training_seconds}s</span><span class="kpi-sub">HGB + ExtraTrees Log-Blend</span></div>
    `;

    const cvItems = Object.entries(m.cv || {}).map(([label, v]) => ({
      label: label.replace("HistGradientBoosting", "HistGradBoost").replace(" (Log-Space)", "").replace(" (HGB + ExtraTrees)", ""),
      value: v.mean_error_usd,
    }));
    DiamondCharts.drawBarChart($("cv-chart-canvas"), cvItems, {
      horizontal: true,
      valueFmt: (v) => usd(v),
      colorFn: (d) => (d.label.includes("Full Geometry") && d.label.includes("Ensemble") ? "#10b981" : d.label.includes("Baseline") ? "#64748b" : "#38bdf8"),
    });

    const impItems = (m.feature_importances || []).slice(0, 9).map((f) => ({ label: f.feature, value: +(f.importance * 100).toFixed(1) }));
    DiamondCharts.drawBarChart($("imp-chart-canvas"), impItems, {
      horizontal: true,
      valueFmt: (v) => `${v}%`,
      colorFn: () => "#eab308",
    });

    const resItems = (m.residual_histogram || []).map((b) => {
      const mRange = b.bin.match(/(-?\d+)% to (-?\d+)%/);
      const mid = mRange ? Math.round((Number(mRange[1]) + Number(mRange[2])) / 2) : b.bin;
      return { label: typeof mid === "number" ? `${mid >= 0 ? "+" : ""}${mid}%` : b.bin, value: b.count };
    });
    DiamondCharts.drawBarChart($("resid-chart-canvas"), resItems, {
      colorFn: (d) => (d.label.includes("-5%") || d.label.includes("0%..") ? "#10b981" : "#38bdf8"),
    });

    $("cut-fairness-table").querySelector("tbody").innerHTML = Object.entries(m.per_group || {})
      .map(([k, v]) => `<tr><td>${k}</td><td class="mono">${v.n}</td><td class="mono">${usd(v.mean_error_usd)}</td><td class="mono">${v.median_error_pct}%</td></tr>`)
      .join("");

    $("tier-acc-table").querySelector("tbody").innerHTML = Object.entries(m.per_carat_tier || {})
      .map(([k, v]) => `<tr><td>${k}</td><td class="mono">${v.n}</td><td class="mono">${usd(v.mean_error_usd)}</td><td class="mono">${v.median_error_pct}%</td></tr>`)
      .join("");

    $("errors-table").querySelector("tbody").innerHTML = (state.diagData.errors_top50 || []).slice(0, 15)
      .map(
        (e) => `<tr>
        <td class="mono">${e.carat}</td><td>${e.cut}</td><td class="mono">${e.color}</td><td class="mono">${e.clarity}</td>
        <td class="mono">${e.depth}</td><td class="mono">${e.table}</td>
        <td class="mono">${e.x}×${e.y}×${e.z}</td>
        <td class="mono">${usd(e.actual)}</td><td class="mono">${usd(e.predicted)}</td>
        <td class="mono" style="color:var(--bad)">${e.error_pct}%</td>
      </tr>`
      )
      .join("");
  }

  /* ==================== BOOTSTRAP ==================== */
  async function boot() {
    initTheme();
    initNavigation();
    initInputs();
    initForecastControls();
    initMarketControls();
    initPortfolioControls();

    state.d3d = new window.Diamond3D("diamond-3d-canvas");
    sync3D();

    try {
      const meta = await api("/metadata");
      state.geomStats = meta.geom_stats;
      $("api-status").className = "api-pill online";
      $("api-status").innerHTML = `<span class="dot"></span>API ONLINE`;
      $("tick-idex").textContent = meta.market_snapshot.natural_idex_index.toFixed(1);
      $("tick-rough").textContent = meta.market_snapshot.rough_zimnisky_index.toFixed(1);
      $("tick-lgd").textContent = usd(meta.market_snapshot.lab_grown_1ct_usd);
      $("tick-model").textContent = `${meta.test_r2} / ${meta.typical_error_pct}%`;
      autoFitGeometry();
      await runValuation();
    } catch (err) {
      $("api-status").className = "api-pill offline";
      $("api-status").innerHTML = `<span class="dot"></span>API OFFLINE`;
      $("val-error").textContent = "Cannot connect to the Diamond AI API. If running locally, start it with: uvicorn app.main:app --reload (from the project root) and refresh.";
      $("val-error").classList.remove("hidden");
    }
  }

  document.addEventListener("DOMContentLoaded", boot);
})();
