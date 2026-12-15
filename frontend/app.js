"use strict";

function operatorName(point, inAggregateKey = false) {
  const name = point.name
    .replace(/\s+\(\d+\s*[×x]\s*\d+\s*[×x]\s*\d+\)$/, "")
    .replace(/^Decode M=\d+ \(整模 Linear Core\)$/, inAggregateKey ? "Decode" : tr("Decode 整模汇总", "Decode model aggregate"))
    .replace("Prefill 整模 Linear Core", inAggregateKey ? "Prefill" : tr("Prefill 整模汇总", "Prefill model aggregate"));
  const mode = point.accumulation === "Standard" ? tr("常规累加", "Standard") : point.accumulation;
  return mode ? name + " · " + mode : name;
}

// The report builder records a model-wide measurement as M plus a projection count.
function aggregateShape(point) {
  return typeof point.shape === "string" && /^M\s*=\s*(\d+)\s*·\s*(\d+)\s+Linear$/i.exec(point.shape.trim());
}

function operatorShape(point) {
  const shape = typeof point.shape === "string" ? point.shape.trim() : "";
  const gemm = /^(\d+)\s*[×x]\s*(\d+)\s*[×x]\s*(\d+)(?:\s*\([×x]\s*(\d+)\))?$/.exec(shape);
  if (gemm) {
    const tuple = "(" + gemm.slice(1, 4).join(", ") + ")";
    return gemm[4] ? tuple + " × " + gemm[4] : tuple;
  }
  const aggregate = aggregateShape(point);
  if (aggregate) return "M=" + aggregate[1] + " · " + aggregate[2] + tr(" 个投影", " projections");
  const dims = [point.m, point.n, point.k];
  if (dims.every(d => Number.isSafeInteger(d) && d > 0)) return "(" + dims.join(", ") + ")";
  return shape || (Number.isFinite(point.m) ? "M=" + point.m : "");
}

function svgEl(tag, attrs = {}, text = null) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
  if (text !== null) el.textContent = text;
  return el;
}

function linearTicks(min, max, count = 6) {
  const span = max - min || 1;
  const approx = span / count;
  const mag = 10 ** Math.floor(Math.log10(approx));
  const step = [1, 2, 2.5, 5, 10].map(n => n * mag).find(n => n >= approx) || approx;
  const start = Math.ceil(min / step - 1e-9);
  const end = Math.floor(max / step + 1e-9);
  const out = [];
  for (let i = start; i <= end; i += 1) out.push(Number((i * step).toPrecision(10)));
  return out;
}

function mountApp(devices) {
  let data = devices[0].report;
  let precision = reportPrecisions(data)[0];
  let selectedId = null;
  let zoom = null;
  let drag = null;
  let positions = [];
  let plotBounds = null;
  let invertX = null;
  let invertY = null;

  const svg = document.querySelector("#roofline-plot");
  const resetBtn = document.querySelector("#reset-zoom");
  const operatorKey = document.querySelector("#operator-key");
  const aggregateKey = document.querySelector("#aggregate-key");
  const hardwareSelect = document.querySelector("#hardware-select");
  const precisionSwitch = document.querySelector("#precision-switch");
  const reading = {
    name: document.querySelector("#reading-name"),
    hint: document.querySelector("#reading-hint"),
    detail: document.querySelector("#reading-detail"),
    throughput: document.querySelector("#reading-throughput"),
    p50: document.querySelector("#reading-latency"),
    maximum: document.querySelector("#reading-throughput-max"),
    frequency: document.querySelector("#frequency-reference"),
    sustained: document.querySelector("#measured-reference"),
    theoretical: document.querySelector("#theoretical-reference"),
    axis: document.querySelector("#reading-axis"),
    coordinate: document.querySelector("#reading-coordinate")
  };

  function measuredCeiling() {
    return data.ceilings?.measured;
  }

  function officialCeiling() {
    return data.ceilings?.official;
  }

  // Only the compute peak changes with the SM clock. Keep the official memory slope.
  function frequencyRoof(official) {
    const clocks = data.ceilings?.frequency_scale;
    if (!clocks || !official?.roof_tflops) return null;
    const {sm_mhz, boost_mhz} = clocks;
    if (![sm_mhz, boost_mhz].every(x => Number.isFinite(x) && x > 0)) return null;
    const ratio = sm_mhz / boost_mhz;
    return {
      roof_tflops: official.roof_tflops * ratio,
      ridge_ai: official.ridge_ai == null ? null : official.ridge_ai * ratio,
      label: sm_mhz + tr(" MHz 折算上限", " MHz scaled ceiling")
    };
  }

  function theoreticalOnly() {
    return data.display?.theoretical_only !== false || !precisionRoof(measuredCeiling(), precision);
  }

  function units() {
    const config = precisionRoof(officialCeiling(), precision) ?? precisionRoof(measuredCeiling(), precision);
    const integer = /^INT\d+$/i.test(precision);
    return {throughput: config?.throughput_unit ?? (integer ? "TOPS" : "TFLOP/s"),
      intensity: config?.intensity_unit ?? (integer ? "OP/Byte" : "FLOP/Byte")};
  }

  function roofSlope(ceiling) {
    return ceiling?.bandwidth_gbs ? ceiling.bandwidth_gbs / 1000 : null;
  }

  function roofAt(ceiling, config, x) {
    if (!config) return null;
    const slope = roofSlope(ceiling);
    const limit = Math.min(config.roof_tflops ?? Infinity, slope == null ? Infinity : slope * x);
    return Number.isFinite(limit) ? limit : null;
  }

  function setSwitch(containerId, value) {
    for (const btn of document.querySelectorAll(`#${containerId} button`)) {
      btn.setAttribute("aria-pressed", String(btn.dataset.value === value));
    }
  }

  function visiblePoints() {
    return data.operators[precision];
  }

  function updateSummary() {
    const mc = measuredCeiling();
    const oc = officialCeiling();
    const mp = precisionRoof(mc, precision);
    const op = precisionRoof(oc, precision);
    const points = visiblePoints();
    const measured = points.filter(pt => pt.tflops > 0).length;
    const pending = points.length - measured;
    const title = typeof data.title === "string" ? data.title.trim() : "";
    const label = data.display?.title;
    setBilingualText(document.querySelector("#report-title"),
      label?.zh || title || "硬件性能分析", label?.en || title || "Hardware performance");
    document.querySelector("#report-subtitle").textContent =
      tr(measured + " 项实测", measured + " measured") + (pending ? tr(" · " + pending + " 项待测", " · " + pending + " pending") : "");
    document.querySelector("#report").dataset.precision = precision;
    document.querySelector("#summary-precision").textContent = precision;
    const officialOnly = theoreticalOnly();
    const officialKey = document.querySelector(".official-key");
    officialKey.hidden = !op;
    document.querySelector(".measured-key").hidden = officialOnly;
    const scaled = frequencyRoof(op);
    const frequencyKey = document.querySelector(".frequency-key");
    frequencyKey.hidden = !scaled;
    reading.frequency.hidden = !scaled;
    const unit = units();
    const boost = scaled ? data.ceilings.frequency_scale.boost_mhz + " MHz " : "";
    officialKey.textContent = boost + tr("理论上限", "Theoretical ceiling");
    if (scaled) officialKey.textContent += " · " + op.roof_tflops + " " + unit.throughput;
    const items = [
      [tr("理论算力", "Theoretical compute"), op?.roof_tflops != null ? op.roof_tflops + " " + unit.throughput : tr("未提供", "Unavailable")],
      [tr("理论带宽", "Theoretical bandwidth"), oc?.bandwidth_gbs ? oc.bandwidth_gbs + " GB/s" : tr("未提供", "Unavailable")],
    ];
    if (officialOnly && op?.ridge_ai) items.push([tr("理论拐点", "Theoretical ridge"), Number(op.ridge_ai.toPrecision(5)) + " " + unit.intensity]);
    if (scaled) {
      const peak = scaled.roof_tflops.toFixed(2) + " " + unit.throughput;
      frequencyKey.textContent = scaled.label + " · " + peak;
      reading.frequency.querySelector("dt").textContent = scaled.label;
      items.push([scaled.label, peak]);
      if (scaled.ridge_ai) items.push([tr("折算拐点", "Scaled ridge"), Number(scaled.ridge_ai.toPrecision(5)) + " " + unit.intensity]);
    }
    if (op?.peak_basis) items.push([tr("峰值推导", "Peak derivation"), op.peak_basis]);
    if (!officialOnly) {
      items.unshift(
        [tr("实测算力", "Sustained compute"), mp.roof_tflops == null ? tr("未提供", "Unavailable") : mp.roof_tflops + " " + unit.throughput],
        [tr("实测带宽", "Sustained bandwidth"), mc.bandwidth_gbs ? mc.bandwidth_gbs + " GB/s" : tr("未提供", "Unavailable")]);
      if (mp.ridge_ai) items.push([tr("实测拐点", "Measured ridge"), mp.ridge_ai + " " + unit.intensity]);
    }
    const strip = document.querySelector("#summary-strip");
    strip.replaceChildren(...items.map(([key, value]) => {
      const group = document.createElement("div");
      const term = document.createElement("dt");
      const reading = document.createElement("dd");
      term.textContent = key;
      reading.textContent = value;
      group.append(term, reading);
      return group;
    }));
    setSwitch("precision-switch", precision);
  }

  function showReference(row, ceiling, pt, config = precisionRoof(ceiling, precision)) {
    const value = row.querySelector(".ceiling-value");
    const attainment = row.querySelector(".attainment-value");
    const limit = roofAt(ceiling, config, pt.ai);
    attainment.parentElement.hidden = limit == null;
    if (limit == null) {
      value.textContent = tr("未提供", "Unavailable");
      attainment.textContent = "";
      return;
    }
    const percent = pt.tflops / limit * 100;
    const digits = limit < 5 ? 3 : (row === reading.frequency ? 2 : 1);
    value.textContent = limit.toFixed(digits) + " " + units().throughput;
    attainment.textContent = percent.toFixed(1) + "%";
  }

  function setReading(pt) {
    reading.hint.hidden = Boolean(pt);
    reading.detail.hidden = !pt;
    reading.name.textContent = pt ? [operatorName(pt), operatorShape(pt)].filter(Boolean).join(" ") : "";
    if (!pt) return;
    if (pt.shared) reading.name.textContent += tr(" · 共享测量", " · Shared GPU");
    if (pt.accumulation && pt.kernel) reading.name.textContent += " · " + pt.kernel;
    const label = reading.throughput.previousElementSibling;
    if (pt.statistic === "replay_p50") setBilingualText(label, "重放 P50 吞吐", "Replay P50");
    else setBilingualText(label, "平均吞吐", "Mean");
    const unit = units();
    const digits = pt.tflops < 5 ? 4 : 2;
    const rate = value => value == null ? "—" : value.toFixed(digits) + " " + unit.throughput;
    reading.throughput.textContent = rate(pt.tflops);
    reading.maximum.textContent = rate(pt.max_tflops);
    reading.p50.textContent = pt.p50_ms == null ? "—" : pt.p50_ms.toPrecision(6) + " ms";
    reading.axis.textContent = "AI";
    reading.coordinate.textContent = Number(pt.ai.toPrecision(6)) + " " + unit.intensity;
    reading.sustained.hidden = theoreticalOnly();
    if (!reading.sustained.hidden) showReference(reading.sustained, measuredCeiling(), pt);
    const oc = officialCeiling();
    const op = precisionRoof(oc, precision);
    if (!reading.frequency.hidden) showReference(reading.frequency, oc, pt, frequencyRoof(op));
    showReference(reading.theoretical, oc, pt, op);
  }

  function renderChart() {
    const mc = measuredCeiling();
    const oc = officialCeiling();
    const mp = precisionRoof(mc, precision);
    const op = precisionRoof(oc, precision);
    const scaled = frequencyRoof(op);
    const allPts = visiblePoints();
    const activePts = allPts.filter(p => Number.isFinite(p.tflops) && p.tflops > 0);

    const width = svg.clientWidth || 720;
    const height = svg.clientHeight || 400;
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);

    const pad = {left: width < 440 ? 45 : 58, right: 16, top: 26, bottom: 44};
    const bounds = {left: pad.left, right: width - pad.right, top: pad.top, bottom: height - pad.bottom};
    plotBounds = bounds;

    const officialOnly = theoreticalOnly();
    const knee = officialOnly ? op : mp;
    const ridgeX = knee?.ridge_ai ?? 0;
    const minSpanX = activePts.length ? ridgeX : ridgeX * 2.2;
    const fullX = 1.1 * Math.max(1, minSpanX, op?.ridge_ai ?? 0, ...activePts.map(pt => pt.ai));
    const fullY = 1.1 * Math.max(1, knee?.roof_tflops ?? 0, op?.roof_tflops ?? 0, scaled?.roof_tflops ?? 0,
      roofAt(oc, op, fullX) ?? 0, ...activePts.map(pt => pt.tflops));
    const [[xMin, xMax], [yMin, yMax]] = zoom ?? [[0, fullX], [0, fullY]];
    resetBtn.setAttribute("aria-disabled", String(!zoom));

    const xPerPixel = (xMax - xMin) / (bounds.right - bounds.left);
    const yPerPixel = (yMax - yMin) / (bounds.bottom - bounds.top);
    const mapX = value => bounds.left + (value - xMin) / xPerPixel;
    const mapY = value => bounds.bottom - (value - yMin) / yPerPixel;
    invertX = px => xMin + (px - bounds.left) * xPerPixel;
    invertY = py => yMin + (bounds.bottom - py) * yPerPixel;

    svg.replaceChildren();
    const defs = svgEl("defs");
    const clip = svgEl("clipPath", {id: "plot-clip"});
    clip.append(svgEl("rect", {x: bounds.left, y: bounds.top, width: bounds.right - bounds.left, height: bounds.bottom - bounds.top}));
    defs.append(clip);
    svg.append(defs);

    svg.append(svgEl("rect", {
      class: "plot-bg", x: bounds.left, y: bounds.top,
      width: bounds.right - bounds.left, height: bounds.bottom - bounds.top
    }));

    const grid = svgEl("g", {class: "grid"});
    const xTicks = linearTicks(xMin, xMax, width < 440 ? 4 : 6);
    const yTicks = linearTicks(yMin, yMax, 5);
    let lastTickX = -Infinity;
    for (const tx of xTicks) {
      const px = mapX(tx);
      if (px < bounds.left - 1 || px > bounds.right + 1 || px - lastTickX < 35) continue;
      lastTickX = px;
      grid.append(svgEl("line", {x1: px, x2: px, y1: bounds.top, y2: bounds.bottom}));
      grid.append(svgEl("text", {x: px, y: bounds.bottom + 16, "text-anchor": "middle"}, tx));
    }
    for (const ty of yTicks) {
      const py = mapY(ty);
      if (py < bounds.top - 1 || py > bounds.bottom + 1) continue;
      grid.append(svgEl("line", {x1: bounds.left, x2: bounds.right, y1: py, y2: py}));
      grid.append(svgEl("text", {x: bounds.left - 8, y: py + 4, "text-anchor": "end"}, ty));
    }
    svg.append(grid);

    svg.append(svgEl("text", {
      class: "axis-name", x: (bounds.left + bounds.right) / 2, y: height - 8, "text-anchor": "middle"
    }, tr("算术强度", "Arithmetic intensity") + " (" + units().intensity + ")"));

    svg.append(svgEl("text", {
      class: "axis-name", x: 16, y: (bounds.top + bounds.bottom) / 2,
      transform: `rotate(-90 16 ${(bounds.top + bounds.bottom) / 2})`, "text-anchor": "middle"
    }, tr("吞吐", "Throughput") + " (" + units().throughput + ")"));

    const area = svgEl("g", {"clip-path": "url(#plot-clip)"});

    const buildCurve = (ceiling, config) => {
      const ridge = config.ridge_ai;
      const xs = ridge > xMin && ridge < xMax ? [xMin, ridge, xMax] : [xMin, xMax];
      return xs.map((x, i) => {
        const y = roofAt(ceiling, config, x);
        return (i ? "L" : "M") + mapX(x).toFixed(2) + " " + mapY(y).toFixed(2);
      }).join(" ");
    };

    if (op) {
      area.append(svgEl("path", {
        class: "roof-line roof-official", d: buildCurve(oc, op)
      }));
    }
    if (scaled) area.append(svgEl("path", {
      class: "roof-line roof-frequency", d: buildCurve(oc, scaled)
    }));
    if (!officialOnly) area.append(svgEl("path", {
      class: "roof-line", d: buildCurve(mc, mp)
    }));

    if (ridgeX > 0 && ridgeX >= xMin && ridgeX <= xMax && knee.roof_tflops >= yMin && knee.roof_tflops <= yMax) {
      const kx = mapX(ridgeX);
      const ky = mapY(knee.roof_tflops);
      area.append(svgEl("line", {class: "knee-line", x1: kx, x2: kx, y1: ky, y2: bounds.bottom}));
      area.append(svgEl("circle", {class: "knee-dot", cx: kx, cy: ky, r: 3}));
      const kneeLeft = kx > bounds.right - 145;
      area.append(svgEl("text", {
        class: "knee-label",
        x: kneeLeft ? kx - 6 : kx + 6,
        y: bounds.bottom - 10,
        "text-anchor": kneeLeft ? "end" : "start"
      }, `${scaled && officialOnly ? tr("理论拐点", "Official ridge") : tr("拐点", "Ridge")} = ${ridgeX.toFixed(0)}`));
    }

    svg.append(area);
    const orderedPts = [...activePts].sort((a, b) => b.tflops - a.tflops);
    const marks = svgEl("g", {class: "marks"});
    positions = [];
    for (const pt of orderedPts) {
      const x = pt.ai;
      if (x < xMin || x > xMax || pt.tflops < yMin || pt.tflops > yMax) continue;
      const px = mapX(x), py = mapY(pt.tflops);
      const mark = svgEl("g", {class: "mark", "data-id": pt.id, transform: "translate(" + px + "," + py + ")"});
      mark.classList.toggle("selected", pt.id === selectedId);
      const symbol = aggregateShape(pt)
        ? svgEl("path", {class: "aggregate-symbol", d: "M0 -6.5 6.5 0 0 6.5 -6.5 0Z"})
        : svgEl("circle", {class: "dot", r: 5});
      mark.append(svgEl("circle", {class: "halo", r: 9}), symbol);
      marks.append(mark);
      positions.push({pt, px, py, el: mark});
    }
    svg.append(marks, svgEl("rect", {class: "zoom-box", visibility: "hidden"}));

    const visibleIds = new Set(positions.map(item => item.pt.id));
    const operators = [], aggregates = [];
    for (const pt of allPts) {
      const grouped = Boolean(aggregateShape(pt));
      const hasValue = pt.tflops > 0;
      const item = document.createElement(hasValue ? "button" : "div");
      item.className = "legend-item";
      const shape = operatorShape(pt);
      const label = document.createElement("span");
      const name = operatorName(pt, grouped);
      label.textContent = name;
      item.append(label);
      const outside = hasValue && !visibleIds.has(pt.id);
      const caption = shape ? [shape] : [];
      if (pt.shared) caption.push(tr("共享", "Shared"));
      if (outside) caption.push(tr("图外", "Outside view"));
      if (!hasValue) caption.push(tr("待测", "Pending"));
      if (caption.length) {
        const note = document.createElement("small");
        note.textContent = caption.join(" · ");
        item.append(note);
      }
      item.classList.toggle("pending", !hasValue);
      if (hasValue) {
        item.type = "button";
        item.dataset.id = pt.id;
        item.classList.toggle("selected", pt.id === selectedId);
        item.setAttribute("aria-pressed", String(pt.id === selectedId));
        item.addEventListener("pointerenter", () => previewPoint(pt));
        item.addEventListener("pointerleave", () => previewPoint(null));
        item.addEventListener("focus", () => previewPoint(pt));
        item.addEventListener("blur", () => previewPoint(null));
        item.addEventListener("click", () => selectPoint(pt.id === selectedId ? null : pt.id));
      }
      (grouped ? aggregates : operators).push(item);
    }
    for (const [key, items] of [[operatorKey, operators], [aggregateKey, aggregates]]) {
      key.hidden = items.length === 0;
      key.querySelector(".legend-items").replaceChildren(...items);
    }
    setReading(activePts.find(pt => pt.id === selectedId));
  }

  function previewPoint(pt) {
    for (const item of positions) item.el.classList.toggle("hovered", item.pt.id === pt?.id);
    for (const row of document.querySelectorAll("button.legend-item")) {
      row.classList.toggle("hovered", row.dataset.id === pt?.id);
    }
    setReading(pt ?? visiblePoints().find(p => p.id === selectedId));
  }

  function selectPoint(id) {
    selectedId = id;
    for (const item of positions) item.el.classList.toggle("selected", item.pt.id === id);
    for (const row of document.querySelectorAll("button.legend-item")) {
      row.classList.toggle("selected", row.dataset.id === id);
      row.setAttribute("aria-pressed", String(row.dataset.id === id));
    }
    previewPoint(null);
  }

  function refreshAll() {
    updateSummary();
    renderChart();
  }

  // Controls
  const ac = new AbortController();
  const sig = {signal: ac.signal};
  function setPrecisionOptions() {
    const available = reportPrecisions(data);
    if (!available.includes(precision)) precision = available[0];
    precisionSwitch.replaceChildren(...available.map(key => {
      const button = document.createElement("button");
      button.type = "button";
      button.dataset.value = key;
      button.textContent = key;
      return button;
    }));
  }
  hardwareSelect.replaceChildren(...devices.map(device => {
    const option = new Option("", device.id);
    if (device.name) option.textContent = device.name;
    else setBilingualText(option, "未指定硬件", "Unspecified hardware");
    return option;
  }));
  const singleDevice = devices.length === 1;
  hardwareSelect.disabled = singleDevice;
  setPrecisionOptions();
  hardwareSelect.addEventListener("change", () => {
    data = devices[hardwareSelect.selectedIndex].report;
    selectedId = zoom = drag = null;
    setPrecisionOptions();
    refreshAll();
  }, sig);
  document.addEventListener("report-language-change", refreshAll, sig);
  precisionSwitch.addEventListener("click", ev => {
    const btn = ev.target.closest("button[data-value]");
    if (!btn || btn.dataset.value === precision) return;
    precision = btn.dataset.value;
    setSwitch("precision-switch", precision);
    selectedId = null;
    zoom = null;
    refreshAll();
  }, sig);

  resetBtn.addEventListener("click", () => {
    if (!zoom) return;
    zoom = null;
    renderChart();
  }, sig);

  // Chart pointer events
  const localPt = ev => {
    const rect = svg.getBoundingClientRect();
    const vb = svg.viewBox.baseVal;
    return {x: ((ev.clientX - rect.left) / rect.width) * vb.width, y: ((ev.clientY - rect.top) / rect.height) * vb.height};
  };
  function hitsAt(p) {
    const hits = positions.map(item => ({pt: item.pt, distance: Math.hypot(item.px - p.x, item.py - p.y)}))
      .filter(hit => hit.distance <= 12).sort((a, b) => a.distance - b.distance);
    return hits.filter(hit => hit.distance <= hits[0].distance + 2).map(hit => hit.pt);
  }

  svg.addEventListener("pointerdown", ev => {
    if (ev.pointerType === "touch" || ev.button !== 0 || !plotBounds) return;
    const p = localPt(ev);
    if (p.x < plotBounds.left || p.x > plotBounds.right || p.y < plotBounds.top || p.y > plotBounds.bottom) return;
    drag = p;
    svg.setPointerCapture(ev.pointerId);
  }, sig);
  svg.addEventListener("pointermove", ev => {
    const p = localPt(ev);
    const box = svg.querySelector(".zoom-box");
    if (drag) {
      const x1 = Math.max(plotBounds.left, Math.min(drag.x, p.x));
      const y1 = Math.max(plotBounds.top, Math.min(drag.y, p.y));
      const x2 = Math.min(plotBounds.right, Math.max(drag.x, p.x));
      const y2 = Math.min(plotBounds.bottom, Math.max(drag.y, p.y));
      box.setAttribute("x", x1); box.setAttribute("y", y1);
      box.setAttribute("width", x2 - x1); box.setAttribute("height", y2 - y1);
      box.setAttribute("visibility", "visible");
      return;
    }
    const hits = hitsAt(p);
    previewPoint(hits.find(pt => pt.id === selectedId) ?? hits[0]);
  }, sig);
  svg.addEventListener("pointerup", ev => {
    const p = localPt(ev);
    const box = svg.querySelector(".zoom-box");
    if (drag) {
      const x1 = Math.max(plotBounds.left, Math.min(drag.x, p.x));
      const y1 = Math.max(plotBounds.top, Math.min(drag.y, p.y));
      const x2 = Math.min(plotBounds.right, Math.max(drag.x, p.x));
      const y2 = Math.min(plotBounds.bottom, Math.max(drag.y, p.y));
      drag = null;
      box.setAttribute("visibility", "hidden");
      if (x2 - x1 >= 14 && y2 - y1 >= 14) {
        zoom = [[invertX(x1), invertX(x2)], [invertY(y2), invertY(y1)]];
        renderChart();
        return;
      }
    }
    const hits = hitsAt(p);
    if (hits.length) {
      const previous = hits.findIndex(pt => pt.id === selectedId);
      selectPoint(hits.length === 1 && previous === 0 ? null : hits[(previous + 1) % hits.length].id);
    }
  }, sig);
  svg.addEventListener("pointercancel", () => {
    drag = null;
    svg.querySelector(".zoom-box")?.setAttribute("visibility", "hidden");
  }, sig);
  svg.addEventListener("pointerleave", () => previewPoint(null), sig);

  const ro = new ResizeObserver(renderChart);
  ro.observe(svg);
  refreshAll();
  return () => {
    ac.abort();
    ro.disconnect();
  };
}

let currentData = null;
let appCleanup = null;
let requestId = 0;
const fileInput = document.querySelector("#json-file-input");
const status = document.querySelector("#io-status");
const restore = document.querySelector("#reset-default");

async function loadReport(file) {
  const request = ++requestId;
  try {
    const data = await (file ? readRooflineFile(file) : readDefaultRoofline());
    if (request !== requestId) return;
    const devices = devicesInReport(data);
    appCleanup?.();
    appCleanup = mountApp(devices);
    currentData = data;
    document.querySelector("#download-template").disabled = false;
    restore.hidden = !file;
    status.dataset.error = "false";
    setBilingualText(status, file?.name ?? "默认报告", file?.name ?? "Default report");
  } catch (err) {
    if (request !== requestId) return;
    restore.hidden = false;
    status.dataset.error = "true";
    const zh = err instanceof SyntaxError ? "需要有效的 JSON 文件。" : err.message;
    const en = err instanceof SyntaxError ? "Expected a valid JSON file." : err.englishMessage ?? err.message;
    setBilingualText(status, "无法加载报告。 " + zh, "Could not load report. " + en);
  }
}

document.querySelector("#upload-json").addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  const [file] = fileInput.files;
  fileInput.value = "";
  if (file) loadReport(file);
});
document.querySelector("#download-template").addEventListener("click", () => {
  if (!currentData) return;
  const blob = new Blob([JSON.stringify(currentData, null, 2) + "\n"], {type: "application/json"});
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "roofline-data.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
restore.addEventListener("click", () => loadReport());

const legendGroups = document.querySelectorAll(".legend-group");
const wide = window.matchMedia("(min-width: 981px)");
function updateLegendLayout() {
  for (const group of legendGroups) group.open = wide.matches;
}
wide.addEventListener("change", updateLegendLayout);
updateLegendLayout();

const sectionLinks = [...document.querySelectorAll('.contents a[href^="#"]')];
function updateNavigation() {
  const atEnd = window.scrollY > 0 && Math.ceil(window.scrollY + innerHeight) >= document.documentElement.scrollHeight;
  const fits = document.documentElement.scrollHeight <= innerHeight;
  const chartActive = document.querySelector("#roofline").getBoundingClientRect().top <= 70 || atEnd ||
    (fits && location.hash === "#roofline");
  for (const link of sectionLinks) {
    if (link.hash === (chartActive ? "#roofline" : "#overview")) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  }
}
window.addEventListener("scroll", updateNavigation, {passive: true});
window.addEventListener("resize", updateNavigation);
window.addEventListener("hashchange", updateNavigation);
updateNavigation();
loadReport();
