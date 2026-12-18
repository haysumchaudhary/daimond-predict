/* High-DPI Interactive Canvas Charting Toolkit for Diamond AI */
(() => {
  function themeColors() {
    const isLight = document.documentElement.getAttribute("data-theme") === "light";
    return {
      text: isLight ? "#334155" : "#94a3b8",
      strong: isLight ? "#0f172a" : "#f1f5f9",
      grid: isLight ? "rgba(15,23,42,0.08)" : "rgba(148,163,184,0.12)",
      bgTip: isLight ? "rgba(255,255,255,0.96)" : "rgba(13,19,29,0.96)",
      borderTip: isLight ? "#cbd5e1" : "#334155",
    };
  }

  function prepCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    if (!canvas.dataset.baseH) canvas.dataset.baseH = String(canvas.getAttribute("height") || 240);
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(260, rect.width || Number(canvas.getAttribute("width")) || 520);
    const cssH = Math.max(140, Number(canvas.dataset.baseH));
    canvas.style.height = `${cssH}px`;
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w: cssW, h: cssH };
  }

  function fmtMoney(v) {
    if (Math.abs(v) >= 1000) return "$" + Math.round(v).toLocaleString("en-US");
    return "$" + Math.round(v);
  }

  function drawTooltip(ctx, x, y, w, lines, c) {
    ctx.font = "600 11px ui-monospace, Consolas, monospace";
    const padX = 10, padY = 7, lh = 16;
    const maxW = Math.max(...lines.map((l) => ctx.measureText(l).width));
    const boxW = maxW + padX * 2;
    const boxH = lines.length * lh + padY * 2 - 2;
    let bx = x + 12;
    if (bx + boxW > w - 8) bx = x - boxW - 12;
    const by = Math.max(8, y - boxH / 2);

    ctx.fillStyle = c.bgTip;
    ctx.strokeStyle = c.borderTip;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(bx, by, boxW, boxH, 6);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = c.strong;
    lines.forEach((line, idx) => {
      ctx.fillText(line, bx + padX, by + padY + 11 + idx * lh);
    });
  }

  /* 1. FEATURE ATTRIBUTION WATERFALL CHART */
  function drawWaterfall(canvas, attributions, finalPrice) {
    const paint = () => {
      const { ctx, w, h } = prepCanvas(canvas);
      const c = themeColors();
      ctx.clearRect(0, 0, w, h);
      if (!attributions || !attributions.length) return;

      const items = [...attributions, { factor: "2026 Fair Est.", delta_usd: finalPrice, kind: "total" }];
      let running = 0;
      const bars = items.map((it) => {
        if (it.kind === "base" || it.kind === "total") {
          const b = { label: it.factor, start: 0, end: it.delta_usd, val: it.delta_usd, kind: it.kind };
          if (it.kind === "base") running = it.delta_usd;
          return b;
        }
        const s = running;
        running += it.delta_usd;
        return { label: it.factor, start: s, end: running, val: it.delta_usd, kind: it.delta_usd >= 0 ? "pos" : "neg" };
      });

      const vals = bars.flatMap((b) => [b.start, b.end, 0]);
      const maxV = Math.max(...vals) * 1.12;
      const minV = Math.min(0, ...vals);
      const pad = { l: 58, r: 14, t: 24, b: 48 };
      const cw = w - pad.l - pad.r;
      const ch = h - pad.t - pad.b;
      const yOf = (v) => pad.t + ch - ((v - minV) / Math.max(maxV - minV, 1)) * ch;

      // Grid
      ctx.font = "11px ui-monospace, monospace";
      for (let i = 0; i <= 4; i++) {
        const v = minV + ((maxV - minV) * i) / 4;
        const y = yOf(v);
        ctx.strokeStyle = c.grid;
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
        ctx.fillStyle = c.text;
        ctx.textAlign = "right";
        ctx.fillText(fmtMoney(v), pad.l - 6, y + 4);
      }

      const step = cw / bars.length;
      const bw = Math.min(54, step * 0.62);
      bars.forEach((b, i) => {
        const cx = pad.l + step * i + step / 2;
        const y1 = yOf(Math.max(b.start, b.end));
        const y2 = yOf(Math.min(b.start, b.end));
        const barH = Math.max(3, y2 - y1);

        ctx.fillStyle =
          b.kind === "base" ? "#64748b" :
          b.kind === "total" ? "#38bdf8" :
          b.kind === "pos" ? "#10b981" : "#f43f5e";
        ctx.beginPath();
        ctx.roundRect(cx - bw / 2, y1, bw, barH, 4);
        ctx.fill();

        // Value label
        ctx.fillStyle = c.strong;
        ctx.textAlign = "center";
        ctx.font = "600 10px ui-monospace, monospace";
        const lbl = b.kind === "base" || b.kind === "total" ? fmtMoney(b.val) : (b.val >= 0 ? "+" : "") + fmtMoney(b.val);
        ctx.fillText(lbl, cx, y1 - 5);

        // X label wrapped
        ctx.fillStyle = c.text;
        ctx.font = "10px system-ui, sans-serif";
        const short = b.label.replace("Base Carat ", "").replace(" & Proportions", "");
        ctx.fillText(short.slice(0, 14), cx, h - pad.b + 16);
      });
    };
    paint();
    canvas._repaint = paint;
  }

  /* 2. INTERACTIVE FUTURE FAN CHART */
  function drawFanChart(canvas, payload, opts = {}) {
    const { showComp = true, showSubmodels = false } = opts;
    let hoverIdx = null;

    const paint = () => {
      const { ctx, w, h } = prepCanvas(canvas);
      const c = themeColors();
      ctx.clearRect(0, 0, w, h);
      if (!payload || !payload.forecast) return;

      const hist = payload.forecast.history || [];
      const fc = payload.forecast.forecast || [];
      const compSeries = showComp && payload.comparison ? payload.comparison.p50_series : null;
      const allPts = [
        ...hist.map((p) => ({ date: p.date, kind: "hist", price: p.price })),
        ...fc.map((p, idx) => ({ ...p, kind: "fc", comp: compSeries ? compSeries[idx] : null })),
      ];
      if (!allPts.length) return;

      const vals = [];
      hist.forEach((p) => vals.push(p.price));
      fc.forEach((p) => {
        vals.push(p.p10, p.p90);
        if (showSubmodels) vals.push(p.holt_winters, p.ridge_ar);
      });

      const minV = Math.min(...vals) * 0.90;
      const maxV = Math.max(...vals) * 1.07;
      const pad = { l: 68, r: compSeries ? 68 : 20, t: 22, b: 36 };
      const cw = w - pad.l - pad.r;
      const ch = h - pad.t - pad.b;
      const xOf = (i) => pad.l + (i / Math.max(allPts.length - 1, 1)) * cw;
      const yOf = (v) => pad.t + ch - ((v - minV) / Math.max(maxV - minV, 1)) * ch;

      // Secondary right axis for opposite-origin comparison curve
      let yCompOf = yOf;
      let compMin = 0, compMax = 1;
      if (compSeries && compSeries.length) {
        const compVals = [payload.comparison.current_price_usd, ...compSeries];
        compMin = Math.min(...compVals) * 0.90;
        compMax = Math.max(...compVals) * 1.07;
        yCompOf = (v) => pad.t + ch - ((v - compMin) / Math.max(compMax - compMin, 1)) * ch;
      }

      // Grid & Left Y-Axis
      ctx.font = "11px ui-monospace, monospace";
      for (let i = 0; i <= 5; i++) {
        const v = minV + ((maxV - minV) * i) / 5;
        const y = yOf(v);
        ctx.strokeStyle = c.grid;
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
        ctx.fillStyle = c.text;
        ctx.textAlign = "right";
        ctx.fillText(fmtMoney(v), pad.l - 8, y + 4);

        if (compSeries && compSeries.length) {
          const cv = compMin + ((compMax - compMin) * i) / 5;
          ctx.fillStyle = "#eab308";
          ctx.textAlign = "left";
          ctx.fillText(fmtMoney(cv), w - pad.r + 8, y + 4);
        }
      }

      // Vertical split line between History and Forecast
      const splitIdx = hist.length - 1;
      const splitX = xOf(splitIdx);
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = "rgba(56,189,248,0.45)";
      ctx.beginPath(); ctx.moveTo(splitX, pad.t); ctx.lineTo(splitX, h - pad.b); ctx.stroke();
      ctx.restore();
      ctx.fillStyle = "#38bdf8";
      ctx.textAlign = "left";
      ctx.font = "700 10px ui-monospace, monospace";
      ctx.fillText("FORECAST START →", splitX + 6, pad.t + 12);

      // Shaded P10-P90 Band & P25-P75 Band
      const anchorPt = hist[hist.length - 1];
      const drawBand = (loKey, hiKey, fill) => {
        ctx.beginPath();
        ctx.moveTo(splitX, yOf(anchorPt.price));
        fc.forEach((p, i) => ctx.lineTo(xOf(splitIdx + 1 + i), yOf(p[hiKey])));
        for (let i = fc.length - 1; i >= 0; i--) ctx.lineTo(xOf(splitIdx + 1 + i), yOf(fc[i][loKey]));
        ctx.lineTo(splitX, yOf(anchorPt.price));
        ctx.closePath();
        ctx.fillStyle = fill;
        ctx.fill();
      };
      drawBand("p10", "p90", "rgba(56,189,248,0.14)");
      drawBand("p25", "p75", "rgba(56,189,248,0.24)");

      // Historical Line
      ctx.beginPath();
      hist.forEach((p, i) => (i === 0 ? ctx.moveTo(xOf(i), yOf(p.price)) : ctx.lineTo(xOf(i), yOf(p.price))));
      ctx.strokeStyle = "#94a3b8";
      ctx.lineWidth = 2.2;
      ctx.stroke();

      // Submodels (optional)
      if (showSubmodels) {
        const trace = (key, color) => {
          ctx.beginPath();
          ctx.moveTo(splitX, yOf(anchorPt.price));
          fc.forEach((p, i) => ctx.lineTo(xOf(splitIdx + 1 + i), yOf(p[key])));
          ctx.strokeStyle = color;
          ctx.lineWidth = 1.4;
          ctx.setLineDash([3, 3]);
          ctx.stroke();
          ctx.setLineDash([]);
        };
        trace("holt_winters", "#10b981");
        trace("ridge_ar", "#f43f5e");
      }

      // Opposite origin comparison line (plotted on right axis)
      if (compSeries) {
        ctx.beginPath();
        const startC = payload.comparison.current_price_usd;
        ctx.moveTo(splitX, yCompOf(startC));
        compSeries.forEach((v, i) => ctx.lineTo(xOf(splitIdx + 1 + i), yCompOf(v)));
        ctx.strokeStyle = "#eab308";
        ctx.lineWidth = 2;
        ctx.setLineDash([5, 3]);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Primary P50 Forecast Line
      ctx.beginPath();
      ctx.moveTo(splitX, yOf(anchorPt.price));
      fc.forEach((p, i) => ctx.lineTo(xOf(splitIdx + 1 + i), yOf(p.p50)));
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2.8;
      ctx.stroke();

      // X-axis date ticks
      ctx.fillStyle = c.text;
      ctx.textAlign = "center";
      ctx.font = "10px ui-monospace, monospace";
      const tickStep = Math.max(1, Math.floor(allPts.length / 8));
      for (let i = 0; i < allPts.length; i += tickStep) {
        ctx.fillText(allPts[i].date, xOf(i), h - 12);
      }

      // Hover Crosshair
      if (hoverIdx !== null && allPts[hoverIdx]) {
        const pt = allPts[hoverIdx];
        const hx = xOf(hoverIdx);
        const hy = yOf(pt.kind === "hist" ? pt.price : pt.p50);
        ctx.strokeStyle = "rgba(255,255,255,0.3)";
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(hx, pad.t); ctx.lineTo(hx, h - pad.b); ctx.stroke();
        ctx.fillStyle = "#38bdf8";
        ctx.beginPath(); ctx.arc(hx, hy, 4.5, 0, Math.PI * 2); ctx.fill();

        const lines = pt.kind === "hist"
          ? [`${pt.date} (Historical)`, `Implied: ${fmtMoney(pt.price)}`]
          : [
              `${pt.date} (+${pt.month_ahead}M)`,
              `P50 Expected: ${fmtMoney(pt.p50)}`,
              `P10–P90: ${fmtMoney(pt.p10)} – ${fmtMoney(pt.p90)}`,
              ...(pt.comp ? [`${payload.comparison.origin === "lab_grown" ? "Lab-Grown" : "Natural"}: ${fmtMoney(pt.comp)}`] : []),
            ];
        drawTooltip(ctx, hx, hy, w, lines, c);
      }
      canvas._xOf = xOf;
      canvas._count = allPts.length;
    };

    paint();
    canvas._repaint = paint;
    canvas.onmousemove = (e) => {
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const n = canvas._count || 1;
      const rightPad = (opts.showComp && payload?.comparison) ? 68 : 20;
      const idx = Math.max(0, Math.min(n - 1, Math.round(((mx - 68) / Math.max(rect.width - (68 + rightPad), 1)) * (n - 1))));
      if (idx !== hoverIdx) { hoverIdx = idx; paint(); }
    };
    canvas.onmouseleave = () => { hoverIdx = null; paint(); };
  }

  /* 3. MULTI-SERIES MARKET EXPLORER CHART */
  function drawMultiLine(canvas, rows, seriesDefs) {
    let hoverIdx = null;
    const paint = () => {
      const { ctx, w, h } = prepCanvas(canvas);
      const c = themeColors();
      ctx.clearRect(0, 0, w, h);
      if (!rows || !rows.length) return;

      const vals = [];
      seriesDefs.forEach((s) => rows.forEach((r) => vals.push(Number(r[s.key]))));
      const minV = Math.min(...vals) * 0.94;
      const maxV = Math.max(...vals) * 1.05;
      const pad = { l: 58, r: 18, t: 28, b: 34 };
      const cw = w - pad.l - pad.r;
      const ch = h - pad.t - pad.b;
      const xOf = (i) => pad.l + (i / Math.max(rows.length - 1, 1)) * cw;
      const yOf = (v) => pad.t + ch - ((v - minV) / Math.max(maxV - minV, 1)) * ch;

      ctx.font = "11px ui-monospace, monospace";
      for (let i = 0; i <= 5; i++) {
        const v = minV + ((maxV - minV) * i) / 5;
        const y = yOf(v);
        ctx.strokeStyle = c.grid;
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
        ctx.fillStyle = c.text;
        ctx.textAlign = "right";
        ctx.fillText(v >= 500 ? fmtMoney(v) : v.toFixed(1), pad.l - 6, y + 4);
      }

      // Legend at top left
      let lx = pad.l;
      seriesDefs.forEach((s) => {
        ctx.fillStyle = s.color;
        ctx.fillRect(lx, 8, 12, 4);
        ctx.fillStyle = c.strong;
        ctx.textAlign = "left";
        ctx.font = "600 11px system-ui, sans-serif";
        ctx.fillText(s.label, lx + 17, 13);
        lx += ctx.measureText(s.label).width + 36;

        ctx.beginPath();
        rows.forEach((r, i) => (i === 0 ? ctx.moveTo(xOf(i), yOf(r[s.key])) : ctx.lineTo(xOf(i), yOf(r[s.key]))));
        ctx.strokeStyle = s.color;
        ctx.lineWidth = 2.3;
        ctx.stroke();
      });

      ctx.fillStyle = c.text;
      ctx.textAlign = "center";
      ctx.font = "10px ui-monospace, monospace";
      const step = Math.max(1, Math.floor(rows.length / 8));
      for (let i = 0; i < rows.length; i += step) ctx.fillText(rows[i].date, xOf(i), h - 10);

      if (hoverIdx !== null && rows[hoverIdx]) {
        const r = rows[hoverIdx];
        const hx = xOf(hoverIdx);
        ctx.strokeStyle = "rgba(255,255,255,0.28)";
        ctx.beginPath(); ctx.moveTo(hx, pad.t); ctx.lineTo(hx, h - pad.b); ctx.stroke();
        const lines = [r.date, ...seriesDefs.map((s) => `${s.label}: ${Number(r[s.key]).toFixed(1)}`)];
        drawTooltip(ctx, hx, h / 2, w, lines, c);
      }
      canvas._count = rows.length;
    };

    paint();
    canvas._repaint = paint;
    canvas.onmousemove = (e) => {
      const rect = canvas.getBoundingClientRect();
      const n = canvas._count || 1;
      const idx = Math.max(0, Math.min(n - 1, Math.round(((e.clientX - rect.left - 58) / Math.max(rect.width - 76, 1)) * (n - 1))));
      if (idx !== hoverIdx) { hoverIdx = idx; paint(); }
    };
    canvas.onmouseleave = () => { hoverIdx = null; paint(); };
  }

  /* 4. GENERIC BAR CHART */
  function drawBarChart(canvas, items, opts = {}) {
    const { horizontal = false, colorFn = null, valueFmt = (v) => String(v) } = opts;
    const paint = () => {
      const { ctx, w, h } = prepCanvas(canvas);
      const c = themeColors();
      ctx.clearRect(0, 0, w, h);
      if (!items || !items.length) return;

      const vals = items.map((d) => d.value);
      const maxV = Math.max(0, ...vals) * 1.15 || 1;
      const minV = Math.min(0, ...vals) * 1.15;

      if (horizontal) {
        const pad = { l: 215, r: 62, t: 10, b: 14 };
        const cw = Math.max(60, w - pad.l - pad.r);
        const ch = h - pad.t - pad.b;
        const rowH = ch / items.length;
        const bh = Math.max(8, rowH * 0.62);
        items.forEach((d, i) => {
          const y = pad.t + i * rowH + (rowH - bh) / 2;
          const bw = (Math.abs(d.value) / maxV) * cw;
          ctx.fillStyle = colorFn ? colorFn(d, i) : "#38bdf8";
          ctx.beginPath(); ctx.roundRect(pad.l, y, Math.max(3, bw), bh, 4); ctx.fill();

          ctx.fillStyle = c.text;
          ctx.textAlign = "right";
          ctx.font = "11px system-ui, sans-serif";
          ctx.fillText(d.label.slice(0, 32), pad.l - 8, y + bh / 2 + 4);

          ctx.fillStyle = c.strong;
          ctx.textAlign = "left";
          ctx.font = "600 10px ui-monospace, monospace";
          ctx.fillText(valueFmt(d.value), pad.l + bw + 6, y + bh / 2 + 4);
        });
        return;
      }

      const pad = { l: 46, r: 12, t: 20, b: 36 };
      const cw = w - pad.l - pad.r;
      const ch = h - pad.t - pad.b;
      const yOf = (v) => pad.t + ch - ((v - minV) / Math.max(maxV - minV, 1e-6)) * ch;
      const yZero = yOf(0);

      ctx.strokeStyle = c.grid;
      ctx.beginPath(); ctx.moveTo(pad.l, yZero); ctx.lineTo(w - pad.r, yZero); ctx.stroke();

      const step = cw / items.length;
      const bw = Math.max(8, step * 0.62);
      items.forEach((d, i) => {
        const cx = pad.l + step * i + step / 2;
        const yV = yOf(d.value);
        const top = Math.min(yV, yZero);
        const bh = Math.max(2, Math.abs(yV - yZero));
        ctx.fillStyle = colorFn ? colorFn(d, i) : d.value >= 0 ? "#10b981" : "#f43f5e";
        ctx.beginPath(); ctx.roundRect(cx - bw / 2, top, bw, bh, 3); ctx.fill();

        ctx.fillStyle = c.text;
        ctx.textAlign = "center";
        ctx.font = "10px ui-monospace, monospace";
        ctx.fillText(d.label.slice(0, 9), cx, h - 12);
      });
    };
    paint();
    canvas._repaint = paint;
  }

  /* 5. SCATTER PLOT FOR UPLOADED CSV */
  function drawScatter(canvas, points) {
    const paint = () => {
      const { ctx, w, h } = prepCanvas(canvas);
      const c = themeColors();
      ctx.clearRect(0, 0, w, h);
      if (!points || !points.length) return;

      const xs = points.map((p) => p.carat);
      const ys = points.map((p) => p.asking_price_usd || p.market_fair_usd);
      const maxX = Math.max(...xs) * 1.08;
      const minX = Math.min(...xs) * 0.9;
      const maxY = Math.max(...ys) * 1.08;
      const pad = { l: 58, r: 16, t: 16, b: 32 };
      const cw = w - pad.l - pad.r;
      const ch = h - pad.t - pad.b;
      const xOf = (x) => pad.l + ((x - minX) / Math.max(maxX - minX, 0.1)) * cw;
      const yOf = (y) => pad.t + ch - (y / Math.max(maxY, 1)) * ch;

      ctx.font = "10px ui-monospace, monospace";
      for (let i = 0; i <= 4; i++) {
        const yv = (maxY * i) / 4;
        const y = yOf(yv);
        ctx.strokeStyle = c.grid;
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
        ctx.fillStyle = c.text; ctx.textAlign = "right";
        ctx.fillText(fmtMoney(yv), pad.l - 6, y + 4);
      }

      points.forEach((p) => {
        const x = xOf(p.carat);
        const y = yOf(p.asking_price_usd || p.market_fair_usd);
        ctx.fillStyle =
          p.verdict === "good_deal" ? "#10b981" :
          p.verdict === "overpriced" ? "#f43f5e" :
          p.origin === "lab_grown" ? "#eab308" : "#38bdf8";
        ctx.beginPath();
        ctx.arc(x, y, 4.2, 0, Math.PI * 2);
        ctx.fill();
      });

      ctx.fillStyle = c.text;
      ctx.textAlign = "center";
      ctx.fillText("Carat Weight (Green=Deal, Red=Overpriced, Cyan=Fair Natural, Gold=LGD)", pad.l + cw / 2, h - 8);
    };
    paint();
    canvas._repaint = paint;
  }

  window.DiamondCharts = { drawWaterfall, drawFanChart, drawMultiLine, drawBarChart, drawScatter };
})();
