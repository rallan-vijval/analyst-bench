/* AnalystBench website: charts, tables and page behaviour.
   Data: window.SITE_DATA and window.ITEMS_DATA, written by scripts/06-build_site_data.py.
   Charts are drawn with d3 (v7.9.0, assets/vendor) and redrawn when the page width changes. */

(function () {
  "use strict";
  const D = window.SITE_DATA;
  const ITEMS = window.ITEMS_DATA || [];
  if (!D) { console.error("SITE_DATA missing: run scripts/06-build_site_data.py"); return; }

  // ------------------------------------------------------------------ basics
  const SUITES = D.suites;
  const SUITE = Object.fromEntries(SUITES.map((s) => [s.key, s]));
  const MODELS = D.models; // in overall rank order
  const M = Object.fromEntries(MODELS.map((m) => [m.name, m]));
  const JUDGES = D.judges;
  const ALL_DEV = Object.fromEntries([...MODELS, ...JUDGES].map((m) => [m.name, m]));
  const ORDER = MODELS.map((m) => m.name);
  const INK = "#ece6dc", INK2 = "#cfc8bc", MUTED = "#a39c90", FAINT = "#756f66", LINE = "#3a3833", BG = "#1c1b19";
  const POS = "#7cc4a4", NEG = "#e58b74";

  const f1 = d3.format(".1f"), f0 = d3.format(".0f"), f2 = d3.format(".2f"), comma = d3.format(",");
  const pct = (x) => (x == null || isNaN(x) ? "–" : f1(100 * x));
  const pts = (x) => {
    if (x == null || isNaN(x)) return "–";
    const v = Math.round(1000 * x) / 10; // points, one decimal
    return (v > 0 ? "+" : v < 0 ? "−" : "") + f1(Math.abs(v));
  };
  const money = (x) => "$" + (x >= 0.1 ? d3.format(",.2f")(x) : d3.format(".3f")(x));
  const secs = (x) => (x >= 10 ? f0(x) : f1(x)) + " s";
  const byKey = (arr, k) => Object.fromEntries(arr.map((r) => [r[k], r]));
  const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };

  // ------------------------------------------------------------------ developer symbols
  // Each developer gets an original shape and letters (no company logos).
  function symbolSVG(name, size = 18) {
    const m = ALL_DEV[name];
    if (!m) return "";
    const s = size, c = s / 2, r = s / 2 - 1.4, sw = size >= 20 ? 1.7 : 1.5;
    let shape;
    switch (m.shape) {
      case "square": shape = `<rect x="1" y="1" width="${s - 2}" height="${s - 2}" rx="${s * 0.18}"/>`; break;
      case "circle": shape = `<circle cx="${c}" cy="${c}" r="${r}"/>`; break;
      case "diamond": shape = `<path d="M${c} 0.8 L${s - 0.8} ${c} L${c} ${s - 0.8} L0.8 ${c}Z"/>`; break;
      case "triangle": shape = `<path d="M${c} 0.9 L${s - 0.6} ${s - 1.2} L0.6 ${s - 1.2}Z"/>`; break;
      case "hexagon": { const p = d3.range(6).map((i) => [c + r * Math.cos(Math.PI / 3 * i), c + r * Math.sin(Math.PI / 3 * i)]); shape = `<path d="M${p.join("L")}Z"/>`; break; }
      case "octagon": { const p = d3.range(8).map((i) => [c + r * Math.cos(Math.PI / 4 * i + Math.PI / 8), c + r * Math.sin(Math.PI / 4 * i + Math.PI / 8)]); shape = `<path d="M${p.join("L")}Z"/>`; break; }
      case "pill": shape = `<rect x="0.8" y="${s * 0.16}" width="${s - 1.6}" height="${s * 0.68}" rx="${s * 0.34}"/>`; break;
      case "ring": shape = `<circle cx="${c}" cy="${c}" r="${r}"/><circle cx="${c}" cy="${c}" r="${r - 2.6}" stroke-dasharray="1.5 2"/>`; break;
      default: shape = `<circle cx="${c}" cy="${c}" r="${r}"/>`;
    }
    const fs = m.mark.length > 1 ? s * 0.45 : s * 0.56;
    const dy = m.shape === "triangle" ? s * 0.14 : 0;
    return `<svg class="sym" width="${s}" height="${s}" viewBox="0 0 ${s} ${s}" aria-hidden="true"><g fill="none" stroke="currentColor" stroke-width="${sw}">${shape}</g><text x="${c}" y="${c + dy}" text-anchor="middle" dominant-baseline="central" font-size="${fs}">${m.mark}</text></svg>`;
  }
  const modelLabel = (name, size = 22) => `<span>${symbolSVG(name, size)}${name}</span>`;

  // symbols inside d3 charts
  function addSymbol(g, name, x, y, size = 16) {
    const fo = g.append("g").attr("transform", `translate(${x - size / 2},${y - size / 2})`).attr("color", INK);
    fo.html(symbolSVG(name, size).replace(/^<svg[^>]*>/, "").replace(/<\/svg>$/, ""));
    fo.selectAll("text").attr("font-family", "Anonymous Pro, monospace").attr("font-weight", 700).attr("fill", "currentColor");
    return fo;
  }

  // ------------------------------------------------------------------ tooltip
  const tip = el("div", "tip"); document.body.appendChild(tip);
  function showTip(evt, html) { tip.innerHTML = html; tip.style.opacity = 1; moveTip(evt); }
  function moveTip(evt) {
    const w = tip.offsetWidth, h = tip.offsetHeight;
    let x = evt.clientX + 14, y = evt.clientY + 14;
    if (x + w > window.innerWidth - 10) x = evt.clientX - w - 14;
    if (y + h > window.innerHeight - 10) y = evt.clientY - h - 14;
    tip.style.left = x + "px"; tip.style.top = y + "px";
  }
  function hideTip() { tip.style.opacity = 0; }
  function hover(sel, html) { sel.on("mouseenter", (e, d) => showTip(e, html(d))).on("mousemove", moveTip).on("mouseleave", hideTip); }

  // ------------------------------------------------------------------ chart frame helpers
  const narrow = (node) => node.clientWidth < 640;
  function frame(node, height, margin, minWidth = 300) {
    node.innerHTML = "";
    const width = Math.max(minWidth, node.clientWidth);
    const svg = d3.select(node).append("svg").attr("width", width).attr("height", height);
    const iw = width - margin.l - margin.r, ih = height - margin.t - margin.b;
    const g = svg.append("g").attr("transform", `translate(${margin.l},${margin.t})`);
    return { svg, g, width, iw, ih };
  }
  function xAxis(g, x, ih, title, fmt, ticks = 6) {
    g.append("g").attr("class", "grid").attr("transform", `translate(0,${ih})`).call(d3.axisBottom(x).ticks(ticks).tickSize(-ih).tickFormat(""))
      .call((a) => a.select(".domain").remove());
    g.append("g").attr("class", "axis").attr("transform", `translate(0,${ih})`).call(d3.axisBottom(x).ticks(ticks).tickFormat(fmt).tickSizeOuter(0))
      .call((a) => a.select(".domain").attr("stroke", LINE));
    if (title) g.append("text").attr("class", "axis-title").attr("x", (x.range()[0] + x.range()[1]) / 2).attr("y", ih + 40).attr("text-anchor", "middle").text(title);
  }
  const lbl = (g, x, y, text, cls = "lbl", anchor = "start") => g.append("text").attr("class", cls).attr("x", x).attr("y", y).attr("dy", "0.35em").attr("text-anchor", anchor).text(text);

  // ------------------------------------------------------------------ 1. dot + interval (leaderboard, suites, wording)
  function dotInterval(node, rows, opt = {}) {
    const nw = narrow(node);
    const rowH = opt.rowH || 34, lw = nw ? 150 : opt.labelWidth || 220, rw = nw ? 52 : opt.rightWidth || (opt.zero ? 200 : 168);
    const m = { t: opt.rightTitles && !nw ? 30 : 8, r: rw, b: 50, l: lw };
    const { g, iw, ih } = frame(node, m.t + m.b + rows.length * rowH, m);
    const dom = opt.domain || [Math.min(...rows.map((r) => r.lo)) - 0.02, 1];
    const x = d3.scaleLinear().domain(dom).range([0, iw]).clamp(true);
    const y = d3.scaleBand().domain(rows.map((r) => r.name)).range([0, rows.length * rowH]).padding(0.2);
    xAxis(g, x, ih, opt.xTitle || "Score (%)", opt.xFmt || ((v) => f0(100 * v)), opt.ticks || 6);
    if (opt.zero) g.append("line").attr("x1", x(0)).attr("x2", x(0)).attr("y1", 0).attr("y2", ih).attr("stroke", MUTED).attr("stroke-dasharray", "3 3");
    // group separators
    if (opt.groups) {
      rows.forEach((r, i) => {
        if (i > 0 && rows[i - 1].group !== r.group) g.append("line").attr("x1", -lw + 4).attr("x2", iw + rw - 4).attr("y1", y(r.name) - y.step() * y.padding() / 2).attr("y2", y(r.name) - y.step() * y.padding() / 2).attr("stroke", "#6a655c").attr("stroke-dasharray", "2 3");
      });
    }
    const row = g.selectAll(".row").data(rows).join("g").attr("transform", (d) => `translate(0,${y(d.name) + y.bandwidth() / 2})`);
    row.append("rect").attr("x", -lw).attr("y", -y.step() / 2).attr("width", iw + lw + rw).attr("height", y.step()).attr("fill", "transparent");
    row.each(function (d) { addSymbol(d3.select(this), d.name, -lw + 11, 0, 21); });
    row.append("text").attr("class", "lbl").attr("x", -lw + 30).attr("dy", "0.35em").attr("font-size", nw ? 12.5 : null).text((d) => d.name);
    row.append("line").attr("x1", (d) => x(d.lo)).attr("x2", (d) => x(d.hi)).attr("stroke", (d) => d.color || opt.color || INK).attr("stroke-width", 2.2).attr("stroke-linecap", "round").attr("opacity", 0.55);
    row.append("circle").attr("cx", (d) => x(d.value)).attr("r", 5.2).attr("fill", (d) => d.color || opt.color || INK).attr("stroke", BG).attr("stroke-width", 1.5);
    row.append("text").attr("class", "val").attr("x", iw + 16).attr("dy", "0.35em").text((d) => (opt.valueFmt || pct)(d.value));
    const sep = opt.zero ? " to " : "–";
    if (!nw) row.append("text").attr("class", "val val-muted").attr("x", iw + 66).attr("dy", "0.35em").text((d) => d.note != null ? d.note : `${(opt.valueFmt || pct)(d.lo)}${sep}${(opt.valueFmt || pct)(d.hi)}`);
    if (opt.rightTitles && !nw) {
      g.append("text").attr("class", "axis-title").attr("x", iw + 16).attr("y", -14).text(opt.rightTitles[0]);
      g.append("text").attr("class", "axis-title").attr("x", iw + 66).attr("y", -14).text(opt.rightTitles[1]);
    }
    if (opt.judgeMarks) {
      // the score under each judge alone: solid tick for the first judge, open for the second
      const [ja, jb] = opt.judgeMarks.names;
      row.each(function (d) {
        const jm = opt.judgeMarks.byModel[d.name];
        if (!jm) return;
        const r = d3.select(this);
        r.append("line").attr("x1", x(jm.a)).attr("x2", x(jm.b)).attr("stroke", opt.color).attr("stroke-opacity", 0.25).attr("stroke-width", 6).attr("stroke-linecap", "round");
        r.append("line").attr("x1", x(jm.a)).attr("x2", x(jm.a)).attr("y1", -9).attr("y2", 9).attr("stroke", opt.color).attr("stroke-width", 2);
        r.append("line").attr("x1", x(jm.b)).attr("x2", x(jm.b)).attr("y1", -9).attr("y2", 9).attr("stroke", INK2).attr("stroke-width", 2).attr("stroke-dasharray", "3 2");
      });
      const leg = g.append("g").attr("transform", "translate(0,-16)");
      leg.append("line").attr("y1", -6).attr("y2", 6).attr("stroke", opt.color).attr("stroke-width", 2);
      lbl(leg, 8, 0, `${ja} alone`, "axis-title");
      const off = (ja.length + 6) * 7.6 + 30;
      leg.append("line").attr("x1", off).attr("x2", off).attr("y1", -6).attr("y2", 6).attr("stroke", INK2).attr("stroke-width", 2).attr("stroke-dasharray", "3 2");
      lbl(leg, off + 8, 0, `${jb} alone`, "axis-title");
      const off2 = off + (jb.length + 6) * 7.6 + 30;
      leg.append("circle").attr("cx", off2).attr("r", 5).attr("fill", opt.color);
      lbl(leg, off2 + 9, 0, "headline (mean of both)", "axis-title");
    }
    hover(row, opt.tip || ((d) => `<b>${d.name}</b><br><span class="tmono">${pct(d.value)}% (95% interval ${pct(d.lo)} to ${pct(d.hi)})</span>`));
  }

  // ------------------------------------------------------------------ 2. heatmap of suites
  function heatmap(node) {
    const cols = [...SUITES.map((s) => s.key), "overall"];
    const sc = d3.group(D.suite_scores, (d) => d.model);
    const val = (m, s) => (sc.get(m) || []).find((d) => d.suite === s)?.score;
    const rowH = 36, lw = 220;
    const m = { t: 46, r: 4, b: 6, l: lw };
    const { g, iw } = frame(node, m.t + m.b + ORDER.length * rowH, m, 640);
    const x = d3.scaleBand().domain(cols).range([0, iw]).paddingInner(0.06);
    const y = d3.scaleBand().domain(ORDER).range([0, ORDER.length * rowH]).paddingInner(0.1);
    cols.forEach((c) => {
      const s = SUITE[c];
      const t = g.append("text").attr("class", "axis-title").attr("x", x(c) + x.bandwidth() / 2).attr("y", -18).attr("text-anchor", "middle").text(s ? s.short.toUpperCase() : "OVERALL");
      if (s) g.append("rect").attr("x", x(c) + x.bandwidth() / 2 - 14).attr("y", -10).attr("width", 28).attr("height", 3).attr("rx", 1.5).attr("fill", s.color);
      void t;
    });
    const op = d3.scaleLinear().domain([0.35, 1]).range([0.06, 0.88]).clamp(true);
    ORDER.forEach((name) => {
      const r = g.append("g").attr("transform", `translate(0,${y(name)})`);
      addSymbol(r, name, -lw + 11, y.bandwidth() / 2, 21);
      lbl(r, -lw + 30, y.bandwidth() / 2, name);
      cols.forEach((c) => {
        const v = val(name, c), color = SUITE[c] ? SUITE[c].color : INK;
        const cell = r.append("g").datum({ name, c, v });
        cell.append("rect").attr("x", x(c)).attr("width", x.bandwidth()).attr("height", y.bandwidth()).attr("rx", 5).attr("fill", color).attr("fill-opacity", op(v));
        cell.append("text").attr("class", "val").attr("x", x(c) + x.bandwidth() / 2).attr("y", y.bandwidth() / 2).attr("dy", "0.35em").attr("text-anchor", "middle")
          .style("fill", op(v) > 0.55 ? BG : INK).text(pct(v));
        hover(cell, (d) => `<b>${d.name}</b><br>${SUITE[d.c] ? SUITE[d.c].label : "Overall (mean of five suites)"}<br><span class="tmono">${pct(d.v)}%</span>`);
      });
    });
  }

  // ------------------------------------------------------------------ 3. tiers per suite
  function tierDots(node, suite) {
    const color = SUITE[suite].color;
    const ts = D.tier_scores.filter((d) => d.suite === suite);
    const ss = byKey(D.suite_scores.filter((d) => d.suite === suite), "model");
    const names = [...ORDER].sort((a, b) => ss[b].score - ss[a].score || ORDER.indexOf(a) - ORDER.indexOf(b));
    const rowH = 32, lw = narrow(node) ? 150 : 220;
    const m = { t: 30, r: 24, b: 46, l: lw };
    const { g, iw, ih } = frame(node, m.t + m.b + names.length * rowH, m);
    const minv = Math.min(...ts.map((d) => d.score));
    const x = d3.scaleLinear().domain([Math.min(0.3, Math.floor(minv * 10) / 10), 1]).range([0, iw]);
    const y = d3.scaleBand().domain(names).range([0, names.length * rowH]);
    xAxis(g, x, ih, "Score by tier (%)", (v) => f0(100 * v));
    const tiers = ["easy", "medium", "hard"];
    const shape = { easy: d3.symbolCircle, medium: d3.symbolSquare, hard: d3.symbolDiamond };
    const fill = { easy: "none", medium: color, hard: color };
    const opacity = { easy: 1, medium: 0.55, hard: 1 };
    // legend
    const leg = g.append("g").attr("transform", `translate(0,-18)`);
    tiers.forEach((t, i) => {
      const lg = leg.append("g").attr("transform", `translate(${i * 96},0)`);
      lg.append("path").attr("d", d3.symbol(shape[t], 70)).attr("fill", fill[t]).attr("fill-opacity", opacity[t]).attr("stroke", color).attr("stroke-width", 1.4);
      lbl(lg, 10, 0, t[0].toUpperCase() + t.slice(1), "axis-title");
    });
    names.forEach((name) => {
      const r = g.append("g").attr("transform", `translate(0,${y(name) + rowH / 2})`);
      addSymbol(r, name, -lw + 11, 0, 21);
      lbl(r, -lw + 30, 0, name);
      const vals = tiers.map((t) => ({ t, v: ts.find((d) => d.model === name && d.tier === t)?.score }));
      const ext = d3.extent(vals, (d) => d.v);
      r.append("line").attr("x1", x(ext[0])).attr("x2", x(ext[1])).attr("stroke", color).attr("stroke-opacity", 0.35).attr("stroke-width", 2);
      // stack identical values so all three markers stay visible
      const seen = {};
      vals.forEach((d) => {
        const k = f1(100 * d.v); const off = (seen[k] = (seen[k] || 0) + 1) - 1;
        const p = r.append("path").datum({ ...d, name }).attr("transform", `translate(${x(d.v)},${(off - 1) * 7 * (off > 0 ? 1 : 0) - (off > 0 ? 0 : 0)})`)
          .attr("d", d3.symbol(shape[d.t], 64)).attr("fill", fill[d.t]).attr("fill-opacity", opacity[d.t]).attr("stroke", color).attr("stroke-width", 1.4);
        if (off) p.attr("transform", `translate(${x(d.v) - off * 9},0)`);
        hover(p, (q) => `<b>${q.name}</b><br>${SUITE[suite].label}, ${q.t} tier<br><span class="tmono">${pct(q.v)}%</span>`);
      });
    });
  }

  // ------------------------------------------------------------------ 4. dumbbell (two values per model)
  function dumbbell(node, rows, opt) {
    const nw = narrow(node), rowH = 32, lw = nw ? 150 : 220;
    const m = { t: nw ? 46 : 30, r: nw ? 56 : 120, b: 50, l: lw };
    const { g, iw, ih } = frame(node, m.t + m.b + rows.length * rowH, m);
    const lo = Math.min(...rows.flatMap((r) => [r.a, r.b]));
    const x = d3.scaleLinear().domain(opt.domain || [Math.min(0.3, Math.floor(lo * 10) / 10), 1]).range([0, iw]);
    const y = d3.scaleBand().domain(rows.map((r) => r.name)).range([0, rows.length * rowH]);
    xAxis(g, x, ih, opt.xTitle || "Score (%)", (v) => f0(100 * v));
    const leg = g.append("g").attr("transform", "translate(0,-18)");
    leg.append("circle").attr("r", 5).attr("fill", opt.colorA);
    lbl(leg, 10, 0, opt.labelA, "axis-title");
    const off = nw ? 0 : opt.labelA.length * 7.4 + 34;
    leg.append("circle").attr("cx", off).attr("cy", nw ? 16 : 0).attr("r", 5).attr("fill", opt.colorB);
    lbl(leg, off + 10, nw ? 16 : 0, opt.labelB, "axis-title");
    if (nw) leg.attr("transform", "translate(0,-36)");
    g.append("text").attr("class", "axis-title").attr("x", iw + 16).attr("y", -6).text(nw ? "GAP" : opt.diffTitle || "GAP");
    rows.forEach((d) => {
      const r = g.append("g").attr("transform", `translate(0,${y(d.name) + rowH / 2})`).datum(d);
      r.append("rect").attr("x", -lw).attr("y", -rowH / 2).attr("width", iw + lw + 120).attr("height", rowH).attr("fill", "transparent");
      addSymbol(r, d.name, -lw + 11, 0, 21);
      lbl(r, -lw + 30, 0, d.name);
      r.append("line").attr("x1", x(d.a)).attr("x2", x(d.b)).attr("stroke", MUTED).attr("stroke-width", 2).attr("stroke-opacity", 0.5);
      r.append("circle").attr("cx", x(d.a)).attr("r", 5.2).attr("fill", opt.colorA).attr("stroke", BG).attr("stroke-width", 1.2);
      r.append("circle").attr("cx", x(d.b)).attr("r", 5.2).attr("fill", opt.colorB).attr("stroke", BG).attr("stroke-width", 1.2);
      r.append("text").attr("class", "val").attr("x", iw + 16).attr("dy", "0.35em").text(opt.diffFmt ? opt.diffFmt(d) : pts(d.b - d.a));
      hover(r, (q) => `<b>${q.name}</b><br><span class="tmono">${opt.labelA}: ${pct(q.a)}%<br>${opt.labelB}: ${pct(q.b)}%</span>`);
    });
  }

  // ------------------------------------------------------------------ scatter helpers
  const SCATTER_M = { t: 44, r: 40, b: 60, l: 60 };
  function scatterAxes(g, x, y, iw, ih, xTitle, yTitle, xAxisFn) {
    g.append("g").attr("class", "grid").call(d3.axisLeft(y).ticks(6).tickSize(-iw).tickFormat("")).call((a) => a.select(".domain").remove());
    g.append("g").attr("class", "grid").attr("transform", `translate(0,${ih})`).call(xAxisFn(d3.axisBottom(x)).tickSize(-ih).tickFormat("")).call((a) => a.select(".domain").remove());
    g.append("g").attr("class", "axis").call(d3.axisLeft(y).ticks(6).tickFormat((v) => f0(100 * v))).call((a) => a.select(".domain").remove());
    g.append("g").attr("class", "axis").attr("transform", `translate(0,${ih})`).call(xAxisFn(d3.axisBottom(x))).call((a) => a.select(".domain").attr("stroke", LINE));
    g.append("text").attr("class", "axis-title").attr("x", iw / 2).attr("y", ih + 46).attr("text-anchor", "middle").text(xTitle);
    g.append("text").attr("class", "axis-title").attr("x", -SCATTER_M.l + 4).attr("y", -26).text(yTitle);
  }
  // Labels beside points: to the right, or to the left near the right edge; labels
  // whose boxes overlap are pushed apart vertically, with a thin leader if moved.
  function placeLabels(g, items, iw, ih) {
    const cw = 7.1, gap = 21, rowH = 17;
    items.forEach((q) => {
      q.w = q.name.length * cw;
      q.left = q.px + gap + q.w > iw;
      q.x0 = q.left ? q.px - gap - q.w : q.px + gap; q.x1 = q.x0 + q.w; q.y = q.py;
    });
    for (let it = 0; it < 80; it++) {
      let moved = false;
      for (let i = 0; i < items.length; i++) for (let j = i + 1; j < items.length; j++) {
        const a = items[i], b = items[j];
        if (a.x1 < b.x0 - 4 || b.x1 < a.x0 - 4) continue;
        const dy = b.y - a.y;
        if (Math.abs(dy) >= rowH) continue;
        const push = (rowH - Math.abs(dy)) / 2 + 0.5, s = dy >= 0 ? 1 : -1;
        a.y -= s * push; b.y += s * push; moved = true;
      }
      items.forEach((q) => (q.y = Math.max(-8, Math.min(ih - 4, q.y))));
      if (!moved) break;
    }
    items.forEach((q) => {
      if (Math.abs(q.y - q.py) > 6) g.append("line").attr("x1", q.left ? q.px - 16 : q.px + 16).attr("y1", q.py).attr("x2", q.left ? q.x1 + 3 : q.x0 - 3).attr("y2", q.y).attr("stroke", FAINT).attr("stroke-width", 0.8);
      lbl(g, q.left ? q.x1 : q.x0, q.y, q.name, "lbl", q.left ? "end" : "start").attr("font-size", 13);
    });
  }

  // ------------------------------------------------------------------ 5. cost against score
  function costScatter(node) {
    const h = 520, m = SCATTER_M;
    const { g, iw, ih } = frame(node, h, m);
    const x = d3.scaleLog().domain([d3.min(MODELS, (d) => d.cost_per_pass) / 1.6, d3.max(MODELS, (d) => d.cost_per_pass) * 1.6]).range([0, iw]);
    const y = d3.scaleLinear().domain([Math.min(...MODELS.map((d) => d.lo)) - 0.01, 1]).range([ih, 0]);
    const tv = [0.01, 0.03, 0.1, 0.3, 1, 3, 10].filter((v) => v >= x.domain()[0] && v <= x.domain()[1]);
    scatterAxes(g, x, y, iw, ih, "Cost to answer all 116 items once (US$, log scale)", "Overall score (%)",
      (a) => a.tickValues(tv).tickFormat((v) => "$" + (v < 0.1 ? v : v.toFixed(v < 1 ? 1 : 0))));
    // cheapest model at each level of score or better (the frontier)
    const sorted = [...MODELS].sort((a, b) => a.cost_per_pass - b.cost_per_pass);
    const front = []; let best = -1;
    sorted.forEach((d) => { if (d.overall > best) { front.push(d); best = d.overall; } });
    g.append("path").attr("d", d3.line().curve(d3.curveStepAfter).x((d) => x(d.cost_per_pass)).y((d) => y(d.overall))(front))
      .attr("fill", "none").attr("stroke", MUTED).attr("stroke-opacity", 0.6).attr("stroke-dasharray", "4 4").attr("stroke-width", 1.2);
    const p = g.selectAll(".pt").data(MODELS).join("g").attr("transform", (d) => `translate(${x(d.cost_per_pass)},${y(d.overall)})`);
    p.append("line").attr("y1", (d) => y(d.lo) - y(d.overall)).attr("y2", (d) => y(d.hi) - y(d.overall)).attr("stroke", INK).attr("stroke-opacity", 0.35).attr("stroke-width", 2);
    p.append("circle").attr("r", 15).attr("fill", BG).attr("stroke", (d) => (front.includes(d) ? INK : LINE)).attr("stroke-width", 1.2);
    p.each(function (d) { addSymbol(d3.select(this), d.name, 0, 0, 19); });
    placeLabels(g, MODELS.map((d) => ({ name: d.name, px: x(d.cost_per_pass), py: y(d.overall) })), iw, ih);
    hover(p, (d) => `<b>${d.name}</b><br><span class="tmono">Overall ${pct(d.overall)}% (${pct(d.lo)}–${pct(d.hi)})<br>${money(d.cost_per_pass)} per pass of the benchmark<br>median reply ${secs(d.median_latency)}</span>`);
  }

  // ------------------------------------------------------------------ 6. rank intervals
  function rankIntervals(node) {
    const rowH = 34, lw = narrow(node) ? 150 : 220;
    const m = { t: 30, r: 24, b: 46, l: lw };
    const n = MODELS.length;
    const { g, iw, ih } = frame(node, m.t + m.b + n * rowH, m);
    const x = d3.scaleLinear().domain([0.5, n + 0.5]).range([0, iw]);
    const y = d3.scaleBand().domain(ORDER).range([0, n * rowH]);
    g.append("g").attr("class", "grid").attr("transform", `translate(0,${ih})`).call(d3.axisBottom(x).tickValues(d3.range(1, n + 1)).tickSize(-ih).tickFormat("")).call((a) => a.select(".domain").remove());
    g.append("g").attr("class", "axis").attr("transform", `translate(0,${ih})`).call(d3.axisBottom(x).tickValues(d3.range(1, n + 1)).tickFormat(d3.format("d"))).call((a) => a.select(".domain").attr("stroke", LINE));
    g.append("text").attr("class", "axis-title").attr("x", iw).attr("y", ih + 38).attr("text-anchor", "end").text("Rank (1 = best)");
    ["top", "middle", "bottom"].forEach((grp, i) => {
      const xs = g.append("g").attr("transform", `translate(${i * 150},-18)`);
      xs.append("rect").attr("x", -2).attr("y", -6).attr("width", 18).attr("height", 12).attr("rx", 3)
        .attr("fill", grp === "top" ? INK : "none").attr("stroke", grp === "bottom" ? FAINT : INK2).attr("stroke-dasharray", grp === "bottom" ? "2 2" : null);
      lbl(xs, 22, 0, grp + " group", "axis-title");
    });
    MODELS.forEach((d) => {
      const r = g.append("g").attr("transform", `translate(0,${y(d.name) + rowH / 2})`).datum(d);
      r.append("rect").attr("x", -lw).attr("y", -rowH / 2).attr("width", iw + lw).attr("height", rowH).attr("fill", "transparent");
      addSymbol(r, d.name, -lw + 11, 0, 21);
      lbl(r, -lw + 30, 0, d.name);
      r.append("rect").attr("x", x(d.rank_lo - 0.38)).attr("y", -8).attr("width", x(d.rank_hi + 0.38) - x(d.rank_lo - 0.38)).attr("height", 16).attr("rx", 8)
        .attr("fill", d.group === "top" ? INK : "none").attr("fill-opacity", d.group === "top" ? 0.16 : 0)
        .attr("stroke", d.group === "bottom" ? FAINT : INK2).attr("stroke-dasharray", d.group === "bottom" ? "3 3" : null);
      r.append("circle").attr("cx", x(d.rank)).attr("r", 4.6).attr("fill", INK);
      hover(r, (q) => `<b>${q.name}</b><br><span class="tmono">observed rank ${q.rank}<br>95% rank interval ${q.rank_lo} to ${q.rank_hi}</span>`);
    });
  }

  // ------------------------------------------------------------------ 7. pairwise difference grid
  function pairGrid(node) {
    const n = ORDER.length, lw = 200;
    const size = Math.max(34, Math.min(48, Math.floor((node.clientWidth - lw - 20) / n)));
    const m = { t: 120, r: 10, b: 10, l: lw };
    const { g } = frame(node, m.t + m.b + n * size, m, lw + n * size + 20);
    const pw = {};
    D.pairwise.forEach((p) => { pw[p.model_1 + "|" + p.model_2] = p; pw[p.model_2 + "|" + p.model_1] = { ...p, diff: -p.diff, lo: -p.hi, hi: -p.lo }; });
    const col = d3.scaleDiverging([-0.12, 0, 0.12], (t) => d3.interpolateRgb(NEG, "#2b2a26")(1 - Math.min(1, t * 2)));
    const colorFor = (v) => (v >= 0 ? d3.interpolateRgb("#2b2a26", POS)(Math.min(1, v / 0.12)) : d3.interpolateRgb("#2b2a26", NEG)(Math.min(1, -v / 0.12)));
    void col;
    ORDER.forEach((a, i) => {
      addSymbol(g, a, -lw + 11, i * size + size / 2, 20);
      lbl(g, -lw + 30, i * size + size / 2, a).attr("font-size", 13.5);
      const t = g.append("g").attr("transform", `translate(${i * size + size / 2},-8) rotate(-45)`);
      addSymbol(t, a, 7, 0, 17).attr("transform", "translate(-1,-8.5)");
      lbl(t, 21, 0, a).attr("font-size", 12.5);
      ORDER.forEach((b, j) => {
        if (a === b) {
          g.append("rect").attr("x", j * size + 1).attr("y", i * size + 1).attr("width", size - 2).attr("height", size - 2).attr("rx", 4).attr("fill", "none").attr("stroke", LINE).attr("stroke-dasharray", "2 3");
          return;
        }
        const p = pw[a + "|" + b];
        const c = g.append("g").datum({ a, b, p });
        c.append("rect").attr("x", j * size + 1).attr("y", i * size + 1).attr("width", size - 2).attr("height", size - 2).attr("rx", 4).attr("fill", colorFor(p.diff))
          .attr("stroke", p.significant_holm ? INK : "none").attr("stroke-width", 2);
        c.append("text").attr("class", "val").attr("x", j * size + size / 2).attr("y", i * size + size / 2).attr("dy", "0.35em").attr("text-anchor", "middle").attr("font-size", size < 40 ? 10 : 11.5)
          .style("fill", Math.abs(p.diff) > 0.07 ? BG : INK).text(pts(p.diff).replace("+", ""));
        hover(c, (q) => `<b>${q.a}</b> minus <b>${q.b}</b><br><span class="tmono">${pts(q.p.diff)} points (95% interval ${pts(q.p.lo)} to ${pts(q.p.hi)})<br>Holm-adjusted p = ${q.p.p_holm < 0.001 ? "< 0.001" : f2(q.p.p_holm)}${q.p.significant_holm ? "<br>significant after correction" : ""}</span>`);
      });
    });
  }

  // ------------------------------------------------------------------ 8. observed gap against detectable gap
  function mdeScatter(node) {
    const h = 420, m = SCATTER_M;
    const { g, iw, ih } = frame(node, h, m);
    const rows = D.pairwise.map((p) => ({ ...p, mde: 2.8 * p.se, gap: Math.abs(p.diff) }));
    const mx = Math.max(...rows.map((r) => Math.max(r.mde, r.gap))) * 1.08;
    const x = d3.scaleLinear().domain([0, mx]).range([0, iw]);
    const y = d3.scaleLinear().domain([0, mx]).range([ih, 0]);
    scatterAxes(g, x, y, iw, ih, "Smallest gap this pair could reliably detect (points)", "Observed gap (points)", (a) => a.ticks(6).tickFormat((v) => f0(100 * v)));
    g.append("line").attr("x1", x(0)).attr("y1", y(0)).attr("x2", x(mx)).attr("y2", y(mx)).attr("stroke", MUTED).attr("stroke-dasharray", "4 4");
    lbl(g, x(mx * 0.62), y(mx * 0.62) - 14, "gap = detectable gap", "axis-title", "end").attr("transform", `rotate(${-Math.atan2(ih, iw) * 180 / Math.PI},${x(mx * 0.62)},${y(mx * 0.62) - 14})`);
    const p = g.selectAll(".pt").data(rows).join("circle").attr("cx", (d) => x(d.mde)).attr("cy", (d) => y(d.gap)).attr("r", (d) => (d.significant_holm ? 6 : 4.2))
      .attr("fill", (d) => (d.significant_holm ? INK : "none")).attr("stroke", (d) => (d.significant_holm ? BG : INK2)).attr("stroke-opacity", (d) => (d.significant_holm ? 1 : 0.6));
    hover(p, (d) => `<b>${d.model_1}</b> vs <b>${d.model_2}</b><br><span class="tmono">gap ${f1(100 * d.gap)} points<br>detectable gap ${f1(100 * d.mde)} points<br>${d.significant_holm ? "significant after Holm correction" : "not significant after Holm correction"}</span>`);
  }

  // ------------------------------------------------------------------ 9. share of variance from repeats
  function repeatBars(node) {
    const rows = ORDER.map((n) => D.repeat_noise.find((d) => d.model === n)).filter(Boolean);
    const rowH = 30, lw = narrow(node) ? 150 : 220, m = { t: 8, r: 40, b: 46, l: lw };
    const { g, iw, ih } = frame(node, m.t + m.b + rows.length * rowH, m);
    const x = d3.scaleLinear().domain([0, 1]).range([0, iw]);
    const y = d3.scaleBand().domain(rows.map((r) => r.model)).range([0, rows.length * rowH]).padding(0.3);
    xAxis(g, x, ih, "Share of item-level variation that comes from repeating the same question (%)", (v) => f0(100 * v), 5);
    rows.forEach((d) => {
      const r = g.append("g").attr("transform", `translate(0,${y(d.model)})`).datum(d);
      addSymbol(r, d.model, -lw + 11, y.bandwidth() / 2, 21);
      lbl(r, -lw + 30, y.bandwidth() / 2, d.model);
      r.append("rect").attr("width", x(d.repeat_share_of_item_variance)).attr("height", y.bandwidth()).attr("rx", 3).attr("fill", INK2).attr("fill-opacity", 0.75);
      r.append("text").attr("class", "val").attr("x", x(d.repeat_share_of_item_variance) + 8).attr("y", y.bandwidth() / 2).attr("dy", "0.35em").text(f0(100 * d.repeat_share_of_item_variance));
      hover(r, (q) => `<b>${q.model}</b><br><span class="tmono">within-item variance ${d3.format(".3f")(q.within_item_var)}<br>between-item variance ${d3.format(".3f")(q.between_item_var)}</span>`);
    });
  }

  // ------------------------------------------------------------------ 10. judge against judge
  function judgeScatter(node) {
    const [j1, j2] = JUDGES.map((j) => j.name);
    const rows = D.judge_scores;
    const h = 480, m = SCATTER_M;
    const { g, iw, ih } = frame(node, h, m);
    const lo = Math.min(...rows.flatMap((r) => [r[j1 + "_score"], r[j2 + "_score"]]));
    const dom = [Math.floor(lo * 10) / 10 - 0.02, 1.0];
    const x = d3.scaleLinear().domain(dom).range([0, iw]).clamp(true), y = d3.scaleLinear().domain(dom).range([ih, 0]).clamp(true);
    scatterAxes(g, x, y, iw, ih, `Pass rate graded by ${j1} (%)`, `Pass rate graded by ${j2} (%)`, (a) => a.ticks(6).tickFormat((v) => f0(100 * v)));
    g.append("line").attr("x1", x(dom[0])).attr("y1", y(dom[0])).attr("x2", x(dom[1])).attr("y2", y(dom[1])).attr("stroke", MUTED).attr("stroke-dasharray", "4 4");
    const ja = dom[0] + 0.55 * (dom[1] - dom[0]);
    lbl(g, x(ja), y(ja) - 10, "judges agree", "axis-title").attr("transform", `rotate(${-Math.atan2(ih, iw) * 180 / Math.PI},${x(ja)},${y(ja) - 10})`);
    const p = g.selectAll(".pt").data(rows).join("g").attr("transform", (d) => `translate(${x(d[j1 + "_score"])},${y(d[j2 + "_score"])})`);
    p.append("line").attr("x1", (d) => x(d[j1 + "_score"] - 1.96 * d[j1 + "_se"]) - x(d[j1 + "_score"])).attr("x2", (d) => x(d[j1 + "_score"] + 1.96 * d[j1 + "_se"]) - x(d[j1 + "_score"])).attr("stroke", SUITE.explain.color).attr("stroke-opacity", 0.4).attr("stroke-width", 2);
    p.append("line").attr("y1", (d) => y(d[j2 + "_score"] - 1.96 * d[j2 + "_se"]) - y(d[j2 + "_score"])).attr("y2", (d) => y(Math.min(1.05, d[j2 + "_score"] + 1.96 * d[j2 + "_se"])) - y(d[j2 + "_score"])).attr("stroke", SUITE.explain.color).attr("stroke-opacity", 0.4).attr("stroke-width", 2);
    p.append("circle").attr("r", 14).attr("fill", BG).attr("stroke", SUITE.explain.color);
    p.each(function (d) { addSymbol(d3.select(this), d.model, 0, 0, 18); });
    placeLabels(g, rows.map((d) => ({ name: d.model, px: x(d[j1 + "_score"]), py: y(d[j2 + "_score"]) })), iw, ih);
    hover(p, (d) => `<b>${d.model}</b><br><span class="tmono">${j1}: ${pct(d[j1 + "_score"])}%<br>${j2}: ${pct(d[j2 + "_score"])}%<br>gap ${pts(d.judge_gap)} points (SE ${f1(100 * d.judge_gap_se)})</span>`);
  }

  // ------------------------------------------------------------------ 11. rank under each judge
  function judgeSlope(node) {
    const [j1, j2] = JUDGES.map((j) => j.name);
    const jr = d3.group(D.judge_overall, (d) => d.judge);
    const cols = [{ key: j1, title: `Graded by ${j1}` }, { key: "headline", title: "Headline (both judges)" }, { key: j2, title: `Graded by ${j2}` }];
    const rankOf = (col, name) => (col === "headline" ? M[name].rank : jr.get(col).find((d) => d.model === name).rank);
    const n = ORDER.length, rowH = 32;
    const m = { t: 40, r: 10, b: 10, l: 10 };
    const { g, iw } = frame(node, m.t + m.b + n * rowH, m);
    const x = d3.scalePoint().domain(cols.map((c) => c.key)).range([150, iw - 150]);
    const y = (r) => (r - 0.5) * rowH;
    cols.forEach((c) => g.append("text").attr("class", "axis-title").attr("x", x(c.key)).attr("y", -18).attr("text-anchor", "middle").text(c.title.toUpperCase()));
    ORDER.forEach((name) => {
      const ranks = cols.map((c) => rankOf(c.key, name));
      const moved = ranks[0] !== ranks[2];
      const gg = g.append("g").datum({ name, ranks });
      gg.append("path").attr("d", d3.line()(cols.map((c, i) => [x(c.key), y(ranks[i])]))).attr("fill", "none").attr("stroke", moved ? SUITE.explain.color : FAINT).attr("stroke-width", moved ? 2 : 1.2);
      cols.forEach((c, i) => {
        gg.append("circle").attr("cx", x(c.key)).attr("cy", y(ranks[i])).attr("r", 11).attr("fill", BG).attr("stroke", moved ? SUITE.explain.color : LINE);
        gg.append("text").attr("class", "val").attr("x", x(c.key)).attr("y", y(ranks[i])).attr("dy", "0.35em").attr("text-anchor", "middle").attr("font-size", 11.5).text(ranks[i]);
      });
      lbl(gg, x(cols[0].key) - 20, y(ranks[0]), name, "lbl", "end").attr("font-size", 13);
      lbl(gg, x(cols[2].key) + 20, y(ranks[2]), name, "lbl", "start").attr("font-size", 13);
      hover(gg, (d) => `<b>${d.name}</b><br><span class="tmono">rank ${d.ranks[0]} with ${j1}<br>rank ${d.ranks[1]} with both<br>rank ${d.ranks[2]} with ${j2}</span>`);
    });
  }

  // ------------------------------------------------------------------ 12. explain criteria
  function explainCriteria(node) {
    const crit = ["size_direction", "no_causal", "uncertainty", "plain_language"];
    const title = { size_direction: "SIZE AND DIRECTION", no_causal: "NO CAUSAL CLAIM", uncertainty: "UNCERTAINTY", plain_language: "PLAIN LANGUAGE" };
    const [j1, j2] = JUDGES.map((j) => j.name);
    const rows = D.explain_criteria;
    const ss = byKey(D.suite_scores.filter((d) => d.suite === "explain"), "model");
    const names = [...ORDER].sort((a, b) => ss[b].score - ss[a].score || ORDER.indexOf(a) - ORDER.indexOf(b));
    const rowH = 36, lw = narrow(node) ? 150 : 220;
    const m = { t: 34, r: 4, b: 6, l: lw };
    const { g, iw } = frame(node, m.t + m.b + names.length * rowH, m, 560);
    const x = d3.scaleBand().domain(crit).range([0, iw]).paddingInner(0.06);
    const y = d3.scaleBand().domain(names).range([0, names.length * rowH]).paddingInner(0.1);
    crit.forEach((c) => g.append("text").attr("class", "axis-title").attr("x", x(c) + x.bandwidth() / 2).attr("y", -14).attr("text-anchor", "middle").text(title[c]));
    const op = d3.scaleLinear().domain([0, 0.5]).range([0.04, 0.9]).clamp(true);
    names.forEach((name) => {
      const r = g.append("g").attr("transform", `translate(0,${y(name)})`);
      addSymbol(r, name, -lw + 11, y.bandwidth() / 2, 21);
      lbl(r, -lw + 30, y.bandwidth() / 2, name);
      crit.forEach((c) => {
        const d = rows.find((q) => q.model === name && q.criterion === c);
        const cell = r.append("g").datum(d);
        cell.append("rect").attr("x", x(c)).attr("width", x.bandwidth()).attr("height", y.bandwidth()).attr("rx", 5).attr("fill", SUITE.explain.color).attr("fill-opacity", op(d.fail_rate));
        cell.append("text").attr("class", "val").attr("x", x(c) + x.bandwidth() / 2).attr("y", y.bandwidth() / 2).attr("dy", "0.35em").attr("text-anchor", "middle")
          .style("fill", op(d.fail_rate) > 0.55 ? BG : INK).text(f1(100 * d.fail_rate));
        hover(cell, (q) => `<b>${q.model}</b><br>${title[q.criterion].toLowerCase()}: failed in ${f1(100 * q.fail_rate)}% of replies<br><span class="tmono">${j1}: ${f1(100 * q[j1 + "_fail_rate"])}%<br>${j2}: ${f1(100 * q[j2 + "_fail_rate"])}%</span>`);
      });
    });
  }

  // ------------------------------------------------------------------ tables
  function table(node, head, rows, numCols = []) {
    node.innerHTML = "";
    const wrap = el("div", "table-wrap");
    const t = el("table");
    t.innerHTML = `<thead><tr>${head.map((h, i) => `<th class="${numCols.includes(i) ? "num" : ""}">${h}</th>`).join("")}</tr></thead>` +
      `<tbody>${rows.map((r) => `<tr>${r.map((c, i) => `<td class="${typeof c === "object" && c && c.cls ? c.cls : numCols.includes(i) ? "num" : ""}">${typeof c === "object" && c ? c.html : c}</td>`).join("")}</tr>`).join("")}</tbody>`;
    wrap.appendChild(t); node.appendChild(wrap);
  }
  const model = (name) => ({ cls: "model", html: modelLabel(name) });
  const badge = (m) => `<span class="badge ${m.group}">${m.rank}</span>`;

  function leaderboardTable(node) {
    const ss = d3.group(D.suite_scores, (d) => d.model);
    const sv = (n, s) => ss.get(n).find((d) => d.suite === s).score;
    const head = ["Rank", "Model", "Overall (95% interval)", "Rank interval", ...SUITES.map((s) => `<span class="th-suite" style="--accent:${s.color}">${{ table: "Tables", probability: "Prob.", format: "Format", flaw: "Flaw", explain: "Explain" }[s.key]}</span>`), "Cost per pass"];
    const rows = MODELS.map((m) => [badge(m), model(m.name), `${pct(m.overall)} <span class="dim">(${pct(m.lo)}–${pct(m.hi)})</span>`, `${m.rank_lo}–${m.rank_hi}`, ...SUITES.map((s) => pct(sv(m.name, s.key))), money(m.cost_per_pass)]);
    table(node, head, rows, [2, 3, 4, 5, 6, 7, 8, 9]);
    node.querySelector("table").classList.add("compact");
  }
  function tierTable(node, suite) {
    const ts = D.tier_scores.filter((d) => d.suite === suite);
    const ss = byKey(D.suite_scores.filter((d) => d.suite === suite), "model");
    const names = [...ORDER].sort((a, b) => ss[b].score - ss[a].score || ORDER.indexOf(a) - ORDER.indexOf(b));
    const tv = (n, t) => ts.find((d) => d.model === n && d.tier === t);
    const s = SUITE[suite];
    const rows = names.map((n) => [model(n), pct(tv(n, "easy").score), pct(tv(n, "medium").score), pct(tv(n, "hard").score), pct(ss[n].score), `${pct(ss[n].lo)}–${pct(ss[n].hi)}`, { cls: "dim", html: ss[n].ci_method === "rule of three" ? "rule of three" : "normal" }]);
    table(node, ["Model", `Easy (${s.items.easy})`, `Medium (${s.items.medium})`, `Hard (${s.items.hard})`, "Suite", "95% interval", "Interval"], rows, [1, 2, 3, 4, 5]);
  }
  function costTable(node) {
    const rows = [...MODELS].sort((a, b) => a.cost_per_pass - b.cost_per_pass).map((m) => [model(m.name), m.developer, m.provider, money(m.cost_per_pass), money(m.total_cost), secs(m.median_latency), secs(m.p90_latency), comma(Math.round(m.mean_output_tokens)), m.timeouts]);
    table(node, ["Model", "Developer", "Served by", "Cost per pass", "Total spend", "Median reply", "90th pct reply", "Mean output tokens", "Timeouts"], rows, [3, 4, 5, 6, 7, 8]);
  }
  const critName = { size_direction: "Size and direction", no_causal: "No causal claim", uncertainty: "Uncertainty", plain_language: "Plain language", all_four: "All four (pass)", pass: "All four (pass)" };
  const kfmt = (k) => (k == null || isNaN(k) ? "–" : (k < 0 ? "−" : "") + f2(Math.abs(k)));
  const rate = (x) => (x == null || isNaN(x) ? "–" : f0(100 * x));
  function judgeHumanTable(node) {
    const rows = D.judge_vs_human.map((r) => [{ cls: "model", html: modelLabel(r.judge) }, { cls: "nowrap", html: critName[r.criterion] }, f0(100 * r.agreement), kfmt(r.kappa), rate(r.human_pass_rate), rate(r.judge_pass_rate), rate(r.sensitivity), rate(r.specificity), r.n_human_fail]);
    table(node, ["Judge", "Criterion", "Agree (%)", "Kappa", "Author pass (%)", "Judge pass (%)", "Sens. (%)", "Spec. (%)", "Author fails"], rows, [2, 3, 4, 5, 6, 7, 8]);
    node.querySelector("table").classList.add("compact");
  }
  function judgeJudgeTable(node) {
    const [j1, j2] = JUDGES.map((j) => j.name);
    const rows = D.judge_vs_judge.map((r) => [critName[r.criterion], comma(r.n), f1(100 * r.agreement), kfmt(r.kappa), f1(100 * r[j1 + "_pass_rate"]), f1(100 * r[j2 + "_pass_rate"])]);
    table(node, ["Criterion", "Replies", "Agreement (%)", "Kappa", `${j1} passes (%)`, `${j2} passes (%)`], rows, [1, 2, 3, 4, 5]);
  }
  function judgeSelfTable(node) {
    const rows = D.judge_self.map((r) => [{ cls: "model", html: modelLabel(r.judge) }, critName[r.criterion], r.n, f1(100 * r.agreement_run1_run2), kfmt(r.kappa)]);
    table(node, ["Judge", "Criterion", "Replies", "Same verdict twice (%)", "Kappa"], rows, [2, 3, 4]);
  }
  function modelsTable(node) {
    const rows = [...MODELS].sort((a, b) => a.developer.localeCompare(b.developer) || a.name.localeCompare(b.name)).map((m) => [model(m.name), "Writer", m.developer, `<code>${m.slug}</code>`, m.provider, m.price_tier, { cls: "center", html: `$${f2(m.price_in)} / $${f2(m.price_out)}` }]);
    JUDGES.forEach((j) => rows.push([{ cls: "model", html: modelLabel(j.name) }, "Judge", j.developer, `<code>${j.slug}</code>`, j.provider, j.price_tier || "–", { cls: "center", html: j.price_in == null ? "–" : `$${f2(j.price_in)} / $${f2(j.price_out)}` }]));
    table(node, ["Model", "Role", "Developer", "OpenRouter slug", "Served by", "Price tier", "US$ per million tokens (in / out)"], rows, []);
    node.querySelector("table").classList.add("compact", "models-table");
  }

  // ------------------------------------------------------------------ cards and examples
  function cards(node) {
    const c = D.cards;
    const v = M[c.best_value.model], pricey = M[c.best_value.priciest_top];
    const gp = c.format_gap;
    node.classList.add("cards");
    node.innerHTML = `
      <div class="card"><div class="eyebrow">Top group</div>
        <div class="card-models">${c.top_group.map((n) => `<span>${symbolSVG(n, 26)}${n}</span>`).join("")}</div>
        <div class="card-note">Rank intervals all include first place: ${c.top_group.map((n) => `${M[n].rank_lo}–${M[n].rank_hi}`).join(", ")}.</div></div>
      <div class="card"><div class="eyebrow">Best value in the top group</div>
        <div class="card-title">${symbolSVG(v.name, 28)}${v.name}</div>
        <div class="card-note">${money(v.cost_per_pass)} to answer every item once, against ${money(pricey.cost_per_pass)} for ${pricey.name}.</div></div>
      <div class="card"><div class="eyebrow">Right answer, extra words</div>
        <div class="card-title">${symbolSVG(gp.model, 28)}${gp.model}</div>
        <div class="card-note">${SUITE[gp.suite].label}: ${pct(gp.lenient)}% correct, but only ${pct(gp.strict)}% as the bare answer the prompt asked for.</div></div>`;
  }

  function exampleCard(node, suite) {
    const e = D.examples[suite];
    if (!e) { node.innerHTML = "<p class='dim'>No example available.</p>"; return; }
    const replies = e.replies.map((r) => {
      let verdict = "";
      if (r.passed != null) verdict = r.passed >= 1 ? '<span class="verdict pass">passed</span>' : r.passed <= 0 ? '<span class="verdict fail">failed</span>' : '<span class="verdict fail">split judges</span>';
      if (r.timeout) verdict = '<span class="verdict fail">timed out</span>';
      return `<div class="ex-reply"><div class="who">${symbolSVG(r.model, 21)}${r.model}${verdict}</div><pre>${escapeHTML(r.reply || "(no reply before the 5-minute limit)")}</pre></div>`;
    }).join("");
    const howMany = suite === "explain" ? `` : `<div class="eyebrow" style="margin-top:14px">${e.n_failed} of ${e.n_models} models failed this item</div>`;
    node.innerHTML = `<div class="example">
      <div class="ex-block"><div class="eyebrow">Prompt · ${e.item_id}</div><pre>${escapeHTML(e.prompt)}</pre></div>
      <div><div class="ex-block answer"><div class="eyebrow">${suite === "explain" ? "Reference facts given to the judges" : "True answer"}</div><pre>${escapeHTML(e.answer)}</pre></div>
      <div class="ex-block" style="margin-top:14px"><div class="eyebrow">${e.replies.some((r) => r.passed != null && r.passed < 1) ? "Real replies that failed" : "A real reply"}</div>${replies}${howMany}</div></div></div>`;
  }
  function escapeHTML(s) { return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]); }

  // ------------------------------------------------------------------ item browser
  function itemBrowser(node) {
    let suite = "all", q = "";
    node.innerHTML = "";
    const tools = el("div", "browser-tools");
    const seg = segmented([{ key: "all", label: "All" }, ...SUITES.map((s) => ({ key: s.key, label: s.short, color: s.color }))], "all", (k) => { suite = k; draw(); });
    const input = el("input"); input.placeholder = "Search prompts and answers"; input.setAttribute("aria-label", "Search items");
    input.addEventListener("input", () => { q = input.value.toLowerCase(); draw(); });
    const count = el("span", "browser-count");
    tools.append(seg, input, count); node.appendChild(tools);
    const list = el("div"); node.appendChild(list);
    function draw() {
      const rows = ITEMS.filter((it) => (suite === "all" || it.suite === suite) && (!q || (it.prompt + " " + it.answer + " " + it.id).toLowerCase().includes(q)));
      count.textContent = `${rows.length} of ${ITEMS.length} items`;
      list.innerHTML = rows.map((it) => {
        const lines = it.prompt.split("\n").map((l) => l.trim()).filter(Boolean);
        const first = lines.find((l) => l.includes("?")) || lines.find((l) => /^(Return|Explain|Write|Give|List)/.test(l)) || lines[0];
        return `<details class="item-row"><summary><span class="iid"><span class="idot" style="background:${SUITE[it.suite].color}"></span>${it.id}</span><span class="iq">${escapeHTML(first.slice(0, 160))}</span><span class="itier">${it.tier}</span></summary>
          <div class="item-body"><div class="ex-block"><div class="eyebrow">Prompt (wording A)</div><pre>${escapeHTML(it.prompt)}</pre></div>
          <div class="ex-block answer"><div class="eyebrow">${it.answer_type === "judge" ? "Reference facts for the judges" : "True answer"}</div><pre>${escapeHTML(it.answer)}</pre></div></div></details>`;
      }).join("");
    }
    draw();
  }

  // ------------------------------------------------------------------ segmented control
  function segmented(options, initial, onChange) {
    const box = el("div", "seg");
    options.forEach((o) => {
      const b = el("button", null, (o.color ? `<span class="dot" style="background:${o.color}"></span>` : "") + o.label);
      b.type = "button"; b.setAttribute("aria-pressed", o.key === initial ? "true" : "false");
      b.addEventListener("click", () => { box.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", "false")); b.setAttribute("aria-pressed", "true"); onChange(o.key); });
      box.appendChild(b);
    });
    return box;
  }

  // ------------------------------------------------------------------ chart registry
  const suiteOptions = (keys) => keys.map((k) => (k === "overall" ? { key: "overall", label: "Overall" } : { key: k, label: SUITE[k].short, color: SUITE[k].color }));
  const CHARTS = {
    cards: (n) => cards(n),
    leaderboard: (n, sub) => {
      if (sub && sub !== "all") {
        const rows = D.hard_scores.filter((d) => d.subset === sub).map((d) => ({ name: d.model, value: d.score, lo: d.lo, hi: d.hi }))
          .sort((a, b) => b.value - a.value || ORDER.indexOf(a.name) - ORDER.indexOf(b.name));
        return dotInterval(n, rows, { rightTitles: ["SCORE", "95% INTERVAL"], domain: [Math.floor((Math.min(...rows.map((r) => r.lo)) - 0.02) * 20) / 20, 1],
          tip: (d) => `<b>${d.name}</b><br><span class="tmono">${pct(d.value)}% (95% interval ${pct(d.lo)} to ${pct(d.hi)})<br>${rows.length ? D.hard_scores.find((q) => q.model === d.name && q.subset === sub).n_items : ""} hard items</span>` });
      }
      return CHARTS.leaderboardAll(n);
    },
    leaderboardAll: (n) => dotInterval(n, MODELS.map((m) => ({ name: m.name, value: m.overall, lo: m.lo, hi: m.hi, group: m.group })), {
      groups: true, rightTitles: ["SCORE", "95% INTERVAL"], domain: [Math.floor((Math.min(...MODELS.map((m) => m.lo)) - 0.02) * 20) / 20, 1],
      tip: (d) => `<b>${d.name}</b><br><span class="tmono">${pct(d.value)}% (95% interval ${pct(d.lo)} to ${pct(d.hi)})<br>rank ${M[d.name].rank}, 95% rank interval ${M[d.name].rank_lo} to ${M[d.name].rank_hi}</span>` }),
    "leaderboard-table": (n) => leaderboardTable(n),
    heatmap: (n) => heatmap(n),
    "suite-score": (n, s) => {
      const rows = D.suite_scores.filter((d) => d.suite === s).map((d) => ({ name: d.model, value: d.score, lo: d.lo, hi: d.hi, method: d.ci_method }))
        .sort((a, b) => b.value - a.value || ORDER.indexOf(a.name) - ORDER.indexOf(b.name));
      let judgeMarks = null;
      if (s === "explain") {
        const [ja, jb] = JUDGES.map((j) => j.name);
        judgeMarks = { names: [ja, jb], byModel: Object.fromEntries(D.judge_scores.map((d) => [d.model, { a: d[ja + "_score"], b: d[jb + "_score"] }])) };
      }
      dotInterval(n, rows, { color: SUITE[s].color, judgeMarks, rightTitles: ["SCORE", "95% INTERVAL"], domain: [Math.min(0.3, Math.floor((Math.min(...rows.map((r) => r.lo)) - 0.02) * 10) / 10), 1],
        tip: (d) => `<b>${d.name}</b><br><span class="tmono">${pct(d.value)}% (95% interval ${pct(d.lo)} to ${pct(d.hi)})<br>interval: ${d.method}</span>` });
    },
    tiers: (n, s) => tierDots(n, s),
    "tier-table": (n, s) => tierTable(n, s),
    "strict-lenient": (n, s) => {
      const rows = D.strict_vs_lenient.filter((d) => d.suite === s).map((d) => ({ name: d.model, a: d.strict, b: d.lenient })).sort((a, b) => (b.b - b.a) - (a.b - a.a) || ORDER.indexOf(a.name) - ORDER.indexOf(b.name));
      dumbbell(n, rows, { labelA: "Strict: the bare answer only", labelB: "Lenient: answer found in the reply", colorA: INK2, colorB: SUITE[s].color, diffTitle: "GAP (POINTS)" });
    },
    "judge-dumbbell": (n) => {
      const [j1, j2] = JUDGES.map((j) => j.name);
      const rows = D.judge_scores.map((d) => ({ name: d.model, a: d[j2 + "_score"], b: d[j1 + "_score"] })).sort((a, b) => (b.b - b.a) - (a.b - a.a));
      dumbbell(n, rows, { labelA: `Graded by ${j2}`, labelB: `Graded by ${j1}`, colorA: INK2, colorB: SUITE.explain.color, diffTitle: "GAP (POINTS)" });
    },
    example: (n, s) => exampleCard(n, s),
    cost: (n) => costScatter(n),
    "cost-table": (n) => costTable(n),
    ranks: (n) => rankIntervals(n),
    pairs: (n) => pairGrid(n),
    mde: (n) => mdeScatter(n),
    passk: (n, s) => {
      const rows = D.consistency.filter((d) => d.suite === s).map((d) => ({ name: d.model, a: d.pass_hat_3, b: d.pass_at_3, mean: d.mean })).sort((a, b) => ORDER.indexOf(a.name) - ORDER.indexOf(b.name));
      dumbbell(n, rows, { labelA: "Passed all 3 repeats (pass^3)", labelB: "Passed at least 1 of 3 (pass@3)", colorA: INK2, colorB: SUITE[s].color, domain: [0, 1], diffTitle: "GAP (POINTS)" });
    },
    repeats: (n) => repeatBars(n),
    wording: (n, s) => {
      const rows = D.prompt_wording.filter((d) => d.suite === s).map((d) => ({ name: d.model, value: d.B_minus_A, lo: d.lo, hi: d.hi })).sort((a, b) => ORDER.indexOf(a.name) - ORDER.indexOf(b.name));
      const ext = Math.max(0.1, ...rows.map((r) => Math.max(Math.abs(r.lo), Math.abs(r.hi)))) * 1.05;
      dotInterval(n, rows, { domain: [-ext, ext], zero: true, color: s === "overall" ? INK : SUITE[s].color, valueFmt: pts, xFmt: (v) => (v > 0 ? "+" : v < 0 ? "−" : "") + f0(Math.abs(100 * v)), xTitle: "Wording B minus wording A (points)", rightTitles: ["B − A", "95% INTERVAL"],
        tip: (d) => `<b>${d.name}</b><br><span class="tmono">B − A: ${pts(d.value)} points<br>95% interval ${pts(d.lo)} to ${pts(d.hi)}</span>` });
    },
    "judge-scatter": (n) => judgeScatter(n),
    "explain-criteria": (n) => explainCriteria(n),
    "judge-slope": (n) => judgeSlope(n),
    "judge-human": (n) => judgeHumanTable(n),
    "judge-judge": (n) => judgeJudgeTable(n),
    "judge-self": (n) => judgeSelfTable(n),
    models: (n) => modelsTable(n),
    items: (n) => itemBrowser(n),
  };
  // charts with a switch: which options, and the default
  const SWITCHES = {
    leaderboard: { options: [{ key: "all", label: "All items" }, { key: "hard", label: "Hard items" }, { key: "hard_unsaturated", label: "Hard: Tables, Format, Explain" }], initial: "all" },
    passk: { options: suiteOptions(["table", "probability", "format", "flaw", "explain"]), initial: "explain" },
    wording: { options: suiteOptions(["overall", "table", "probability", "format", "flaw", "explain"]), initial: "overall" },
  };

  const drawn = [];
  function mount(node) {
    const kind = node.dataset.chart, fn = CHARTS[kind];
    if (!fn) { node.textContent = "Unknown chart: " + kind; return; }
    let arg = node.dataset.suite;
    const sw = SWITCHES[kind];
    if (sw) {
      arg = sw.initial;
      const head = node.closest(".figure")?.querySelector(".fig-head");
      const seg = segmented(sw.options, sw.initial, (k) => { arg = k; fn(node, arg); });
      if (head) head.appendChild(seg); else node.before(seg);
    }
    const entry = { node, draw: () => fn(node, arg) };
    drawn.push(entry);
    // draw hidden tab content the first time its tab opens
    if (node.offsetParent === null && !node.closest("details")) { entry.pending = true; return; }
    entry.draw();
  }
  function redrawVisible(force) {
    drawn.forEach((e) => {
      if (e.node.offsetParent === null) return;
      const w = e.node.clientWidth;
      if (force || e.pending || e.w !== w) { e.w = w; e.pending = false; if (!["items", "cards"].includes(e.node.dataset.chart) || force) e.draw(); }
    });
  }

  // ------------------------------------------------------------------ tabs, folds, sidebar
  function setupTabs() {
    document.querySelectorAll(".tabs").forEach((box) => {
      const panels = [...box.querySelectorAll(":scope > .tab-panel")];
      const bar = el("div", "tabbar"); bar.setAttribute("role", "tablist");
      panels.forEach((p, i) => {
        const s = SUITE[p.dataset.tab];
        const b = el("button", null, (s ? `<span class="dot" style="background:${s.color}"></span>` : "") + (p.dataset.label || p.dataset.tab));
        b.type = "button"; b.setAttribute("role", "tab"); b.setAttribute("aria-selected", i === 0 ? "true" : "false");
        if (s) b.style.setProperty("--accent", s.color);
        b.addEventListener("click", () => {
          bar.querySelectorAll("button").forEach((x) => x.setAttribute("aria-selected", "false")); b.setAttribute("aria-selected", "true");
          panels.forEach((q) => (q.hidden = q !== p));
          requestAnimationFrame(() => redrawVisible(false));
        });
        bar.appendChild(b);
        p.hidden = i !== 0;
        p.activate = () => b.click(); // used by figure and table links

      });
      box.prepend(bar);
    });
  }
  function setupFolds() {
    document.querySelectorAll(".fold-src").forEach((src) => {
      const d = el("details", "fold"); if (src.dataset.open === "true") d.open = true;
      const s = el("summary", null, src.dataset.summary || "More");
      const body = el("div", "fold-body");
      while (src.firstChild) body.appendChild(src.firstChild);
      d.append(s, body); src.replaceWith(d);
      d.addEventListener("toggle", () => requestAnimationFrame(() => redrawVisible(false)));
    });
  }
  function setupNav() {
    const links = [...document.querySelectorAll(".nav-link")];
    const targets = links.map((a) => document.getElementById(a.getAttribute("href").slice(1))).filter(Boolean);
    const onScroll = () => {
      let cur = targets[0];
      targets.forEach((t) => { if (t.getBoundingClientRect().top < 140) cur = t; });
      links.forEach((a) => a.classList.toggle("active", cur && a.getAttribute("href") === "#" + cur.id));
    };
    window.addEventListener("scroll", onScroll, { passive: true }); onScroll();
  }
  function fillNumbers() {
    // inline numbers in the text: <span data-num="key"></span>
    const meta = D.meta;
    const vals = {
      n_items: meta.n_items, n_models: meta.n_models, calls: comma(meta.calls_writer), spend: money(meta.spend_writer),
      pairs_sig: meta.pairs_significant, pairs_total: meta.pairs_total, mde: f1(100 * meta.power.mde_overall_median),
      sp_diff: pts(meta.same_provider.difference), sp_lo: pts(meta.same_provider.ci[0]), sp_hi: pts(meta.same_provider.ci[1]),
    };
    document.querySelectorAll("[data-num]").forEach((s) => { if (vals[s.dataset.num] != null) s.textContent = vals[s.dataset.num]; });
  }

  // ------------------------------------------------------------------ figure and table links
  // Turns "Figure 5", "Table 2", "Figures 1, 3 and 7 to 14" and "(Figure 5, Probability tab)"
  // in the text into links that open the right tab or fold and scroll to the figure or table.
  function linkRefs() {
    const page = document.querySelector(".page");
    if (!page) return;

    // 1. Find every caption label ("Figure 5." in bold) and the figure or table it belongs to.
    const targets = {}; // "figure 5" -> [{ el, panel }]
    page.querySelectorAll("strong").forEach((s) => {
      const m = /^(Figure|Table) (\d+b?)\.$/.exec(s.textContent.trim());
      if (!m) return;
      s.dataset.capLabel = "true";
      const el = s.closest(".figure") || s.closest("p");
      const panel = el.closest(".tab-panel");
      const key = (m[1] + " " + m[2]).toLowerCase();
      el.id = el.id || (m[1] === "Figure" ? "fig-" : "tbl-") + m[2] + (panel ? "-" + panel.dataset.tab : "");
      el.classList.add("xref-target");
      (targets[key] = targets[key] || []).push({ el, panel });
    });

    // 2. Pick the right copy: the named tab, else the link's own tab, else the open tab.
    function resolve(key, tabWord, from) {
      const list = targets[key];
      if (!list) return null;
      if (tabWord) {
        const w = tabWord.toLowerCase();
        const hit = list.find((t) => t.panel && ((t.panel.dataset.label || "").toLowerCase().startsWith(w) || t.panel.dataset.tab === w));
        if (hit) return hit;
      }
      const own = from.closest(".tab-panel");
      return (own && list.find((t) => t.panel === own)) || list.find((t) => t.panel && !t.panel.hidden) || list[0];
    }

    function go(t) {
      if (t.panel && t.panel.hidden && t.panel.activate) t.panel.activate();
      const fold = t.el.closest("details");
      if (fold && !fold.open) fold.open = true;
      requestAnimationFrame(() => requestAnimationFrame(() => {
        t.el.scrollIntoView({ behavior: "smooth", block: "start" });
        t.el.classList.remove("xref-flash"); void t.el.offsetWidth; t.el.classList.add("xref-flash");
        history.replaceState(null, "", "#" + t.el.id);
      }));
    }

    // 3. Walk the text and wrap each reference in a link.
    const re = /\b(Figures?|Tables?)(\s+)(\d+b?(?:(?:,\s+|\s+and\s+|\s+to\s+)\d+b?)*)(?:,\s+([A-Z][a-z]+)(?:\s+[a-z&]+)*\s+tab)?/g;
    const skip = "a, code, pre, svg, script, style, .chart, .fig-head, .tabbar, nav, [data-cap-label]";
    const walker = document.createTreeWalker(page, NodeFilter.SHOW_TEXT, {
      acceptNode: (n) => (!n.parentElement.closest(skip) && /Figure|Table/.test(n.nodeValue) ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT),
    });
    const nodes = [];
    while (walker.nextNode()) nodes.push(walker.currentNode);

    nodes.forEach((node) => {
      const text = node.nodeValue, frag = document.createDocumentFragment();
      let last = 0, m, any = false;
      re.lastIndex = 0;
      while ((m = re.exec(text))) {
        const kind = m[1].startsWith("Figure") ? "figure" : "table";
        const tabWord = m[4];
        frag.append(text.slice(last, m.index));
        // split "Figures 1, 3 and 7 to 14" into the word, then each number with its separator
        const parts = m[3].split(/(,\s+|\s+and\s+|\s+to\s+)/);
        const whole = m[0];
        parts.forEach((part, i) => {
          if (i % 2 === 1) { frag.append(part); return; }
          const label = i === 0 ? m[1] + m[2] + part : part;
          const t = resolve(kind + " " + part, tabWord, node.parentElement);
          const own = t && t.el.contains(node);
          if (t && !own) {
            const a = el("a", "xref", label);
            a.href = "#" + t.el.id;
            a.addEventListener("click", (e) => {
              e.preventDefault();
              const r = resolve(kind + " " + part, tabWord, a);
              a.href = "#" + r.el.id;
              go(r);
            });
            frag.append(a); any = true;
          } else frag.append(label);
        });
        frag.append(whole.slice(m[1].length + m[2].length + m[3].length));
        last = m.index + whole.length;
      }
      if (!any) return;
      frag.append(text.slice(last));
      node.replaceWith(frag);
    });
  }

  // ------------------------------------------------------------------ start
  // Table captions go above the table, figure captions below the figure.
  function captionsAboveTables() {
    document.querySelectorAll(".figure").forEach((f) => {
      const cap = f.querySelector(":scope > .caption");
      if (!cap || !/^\s*Table\s/.test(cap.textContent)) return;
      const head = f.querySelector(":scope > .fig-head");
      cap.classList.add("above");
      if (head) head.after(cap); else f.prepend(cap);
    });
  }

  function start() {
    captionsAboveTables();
    setupFolds();
    setupTabs();
    fillNumbers();
    linkRefs();
    document.querySelectorAll("[data-chart]").forEach(mount);
    setupNav();
    let t; window.addEventListener("resize", () => { clearTimeout(t); t = setTimeout(() => redrawVisible(false), 150); });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();
})();
