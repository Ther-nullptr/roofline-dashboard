"use strict";

function operatorName(point, inAggregateKey = false) {
  return point.name
    .replace(/\s+\(\d+\s*[×x]\s*\d+\s*[×x]\s*\d+\)$/, "")
    .replace(/^Square \d+³$/, tr("方阵 GEMM", "Square GEMM"))
    .replace(/^Decode M=\d+ \(整模 Linear Core\)$/, inAggregateKey ? "Decode" : tr("Decode 整模汇总", "Decode model aggregate"))
    .replace("Prefill 整模 Linear Core", inAggregateKey ? "Prefill" : tr("Prefill 整模汇总", "Prefill model aggregate"));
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
  const query = new URLSearchParams(location.search);
  const initial = devices.find(device => device.id === query.get("device")) ?? devices[0];
  let data = initial.report;
  let precision = query.get("precision") ?? reportPrecisions(data)[0];
  let measurement = "comparison";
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
  const measurementPicker = document.querySelector("#measurement-picker");
  const measurementSelect = document.querySelector("#measurement-select");
  const reading = {
    name: document.querySelector("#reading-name"),
    hint: document.querySelector("#reading-hint"),
    detail: document.querySelector("#reading-detail"),
    measured: document.querySelector("#reading-measured"),
    theoretical: document.querySelector("#theoretical-reference"),
    axis: document.querySelector("#reading-axis"),
    coordinate: document.querySelector("#reading-coordinate"),
    metadata: document.querySelector("#reading-metadata")
  };

  function officialCeiling() {
    return data.ceilings.official;
  }

  function units() {
    const roof = precisionRoof(officialCeiling(), precision) ?? data.ceilings.measured.precisions[precision];
    return {throughput: roof.throughput_unit || "TFLOP/s", intensity: roof.intensity_unit || "FLOP/Byte"};
  }

  function selectedPoints() {
    const points = data.operators[precision] || [];
    if (data.additional_operators?.[precision]) {
      if (measurement === "comparison") return points;
      const all = [...points, ...data.additional_operators[precision]];
      if (measurement === "b1") {
        return all.filter(pt => pt.measurement === "main" && pt.batch === 1 &&
          (!pt.scale || pt.scale === "row_col"));
      }
      if (measurement === "scalar") {
        return all.filter(pt => pt.measurement === "calibration" ||
          (pt.scale === "tensor_scalar" && (pt.representative || pt.measurement === "aggregate")));
      }
      return all.filter(pt => pt.measurement === measurement);
    }
    if (!points.some(point => point.measurement)) return points;
    return points.filter(point => (point.measurement || "main") === measurement);
  }

  function pointDetails(point) {
    if (!point.measurement) return [];
    if (point.measurement === "aggregate" && !point.policy) return [tr("原模型路径 · CUDA Event 汇总", "Captured path · CUDA event sum")];
    const fields = [point.measurement === "calibration" ? tr("方阵校准", "Square calibration") : point.phase];
    if (point.batch) fields.push("B" + point.batch);
    if (point.scale) fields.push(({row_col: tr("逐行 × 逐列", "Row × column"), tensor_scalar: tr("双标量", "Two scalars")})[point.scale] || point.scale);
    if (point.output_dtype) fields.push(point.output_dtype);
    if (point.origin === "captured") fields.push(tr("实抓", "Captured"));
    if (point.origin === "real_data_extension") fields.push(tr("实抓数据重建", "Re-quantized capture"));
    const status = {
      stable_winner: tr("排名稳定", "Stable winner"),
      tied: tr("持平", "Tied"),
      only_available: tr("唯一可用", "Only available"),
      ranking_unstable: tr("相对排名不稳", "Ranking unstable"),
      diagnostic_only: tr("补充诊断", "Diagnostic measurement")
    }[point.reported_status];
    if (status) fields.push(status);
    if (point.reported_status?.startsWith("replay_") && point.reported_status.endsWith("failed")) {
      fields.push(tr("回放验证失败", "Replay validation failed"));
    }
    if (point.absolute_latency_variation) fields.push(tr("绝对时延波动", "Absolute latency varied"));
    return fields.filter(Boolean);
  }

  function roofSlope(ceiling) {
    return ceiling.bandwidth_gbs / 1000;
  }

  function roofAt(ceiling, config, x) {
    return Math.min(config.roof_tflops, roofSlope(ceiling) * x);
  }

  function setSwitch(containerId, value) {
    for (const btn of document.querySelectorAll(`#${containerId} button`)) {
      btn.setAttribute("aria-pressed", String(btn.dataset.value === value));
    }
  }

  function updateSummary() {
    const oc = officialCeiling();
    const op = precisionRoof(oc, precision);
    const points = selectedPoints();
    const unit = units();
    const measured = points.filter(pt => pt.tflops > 0).length;
    const pending = points.length - measured;
    const title = typeof data.title === "string" && data.title !== legacyThorTitle ? data.title.trim() : "";
    setBilingualText(document.querySelector("#report-title"), title || "硬件性能分析", title || "Hardware performance");
    document.querySelector("#report-subtitle").textContent =
      tr(measured + " 个点", measured + " points") + (pending ? tr(" · " + pending + " 项待测", " · " + pending + " pending") : "");
    document.querySelector("#report").dataset.precision = precision;
    document.querySelector("#summary-precision").textContent = precision;
    const key = document.querySelector(".official-key");
    key.hidden = !oc?.bandwidth_gbs;
    const bandwidth = oc?.bandwidth_gbs ? oc.bandwidth_gbs + " GB/s" : tr("未提供", "Unavailable");
    const compute = op?.roof_tflops ? op.roof_tflops + " " + unit.throughput : tr("未单列", "Not specified");
    key.textContent = op?.roof_tflops
      ? tr("理论上限 · ", "Theoretical ceiling · ") + compute + " · " + bandwidth
      : tr("仅理论带宽 · ", "Bandwidth bound only · ") + bandwidth + tr(" · 算力峰值未单列", " · Compute peak unspecified");
    const items = [
      [tr("理论算力", "Theoretical compute"), compute],
      [tr("理论带宽", "Theoretical bandwidth"), bandwidth],
      [tr("理论拐点", "Theoretical ridge"), op?.ridge_ai ? Number(op.ridge_ai.toFixed(2)) + " " + unit.intensity : "—"]
    ];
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

  function showReference(row, ceiling, pt) {
    const config = precisionRoof(ceiling, precision);
    const value = row.querySelector(".ceiling-value");
    const attainment = row.querySelector(".attainment-value");
    attainment.parentElement.hidden = !config?.roof_tflops;
    if (!config?.roof_tflops) {
      value.textContent = tr("未提供", "Unavailable");
      attainment.textContent = "";
      return;
    }
    const limit = roofAt(ceiling, config, pt.ai);
    const percent = pt.tflops / limit * 100;
    value.textContent = limit.toFixed(limit < 5 ? 3 : 1) + " " + units().throughput;
    attainment.textContent = percent.toFixed(1) + "%";
  }

  function setReading(pt) {
    reading.hint.hidden = Boolean(pt);
    reading.detail.hidden = !pt;
    reading.name.textContent = pt ? [operatorName(pt), operatorShape(pt)].filter(Boolean).join(" ") : "";
    if (!pt) return;
    const unit = units();
    reading.measured.textContent = pt.tflops.toFixed(pt.tflops < 5 ? 3 : 1) + " " + unit.throughput;
    reading.axis.textContent = "AI";
    reading.coordinate.textContent = Number(pt.ai.toFixed(3)) + " " + unit.intensity;
    const metadata = pointDetails(pt);
    if (pt.measurement === "aggregate" && !pt.policy && pt.scale) {
      metadata.push(pt.scale === "row_col" ? tr("逐 token × 通道", "Token × channel") : tr("双标量", "Two scalars"));
    }
    if (pt.representative && pt.name === "Prefill-Gate") {
      metadata.push(tr("Gate 单投影，Up 独立执行", "Gate only, Up runs separately"));
    }
    if (pt.measurement === "aggregate") {
      metadata.push(tr("每步 225 个投影，非端到端时延", "225 projections per step, excludes non-Linear work"));
      metadata.push(precision === "BF16" ? "BF16 Linear" : tr("预打包整数 GEMM 至 BF16 写回", "Prepacked integer GEMM to BF16"));
      const plan = {
        per_signature_best: tr("逐投影 P50 第一名组合", "First-ranked projection set"),
        per_signature_runner_up: tr("逐投影 P50 第二名组合", "Runner-up projection set"),
        original: tr("原始实现", "Original implementation")
      }[pt.policy];
      if (plan) metadata.push(plan);
      if (Array.isArray(pt.step_ms)) metadata.push(pt.step_ms.filter(Number.isFinite).map(ms => ms.toFixed(3) + " ms").join(" / "));
    }
    if (pt.layout) metadata.push(pt.layout);
    const cache = {
      cold_sweep_64MiB: tr("64 MiB 缓存驱逐", "64 MiB cache sweep"),
      warm_common_anchor: tr("公共热态锚点", "Common warm-up anchor"),
      model_step: tr("真实前向 · Linear 计时求和", "Live forward · Sum of Linear timings"),
      "Resident calibration inputs": tr("校准输入常驻", "Resident calibration inputs")
    }[pt.cache];
    if (cache || pt.cache) metadata.push(cache || pt.cache);
    if (pt.backend) metadata.push(pt.backend);
    const config = pt.config;
    if (config) {
      if (Array.isArray(config.tile)) metadata.push("Tile " + config.tile.join("×"));
      if (Number.isInteger(config.algorithm)) metadata.push("Algo " + config.algorithm + " / Tile ID " + config.tile_id + " / Stages ID " + config.stages_id);
      if (config.stages) metadata.push("Stages " + config.stages);
      if (config.warps) metadata.push("Warps " + config.warps);
      if (pt.lookup_id) {
        if (Array.isArray(config.warp)) metadata.push("Warp Tile " + config.warp.join("×"));
        if (config.family) metadata.push(config.family.toUpperCase());
        if (config.lanes) metadata.push(tr("每输出线程数 ", "Threads per output ") + config.lanes);
        if (config.vector) metadata.push(tr("向量宽度 ", "Vector width ") + config.vector);
        if (config.persistent_sms) metadata.push("Persistent SMs " + config.persistent_sms);
        if (Number.isInteger(config.sms)) metadata.push("Available SMs " + config.sms);
      }
      if (config.group) metadata.push("Group " + config.group);
      if (Number.isInteger(config.swizzle)) metadata.push("Swizzle " + config.swizzle);
      if (config.scheduler) metadata.push(config.scheduler);
      if (config.split > 1) metadata.push("Split-K " + config.split);
      if (config.path === "evt_bf16") metadata.push(tr("融合缩放写回", "Fused scale and store"));
      if (config.path === "multi_kernel_epilogue") metadata.push(tr("含独立反量化", "Includes separate dequantization"));
    }
    if (pt.compared_plans) metadata.push(tr(pt.compared_plans + " 组同场比较", pt.compared_plans + " finalists"));
    if (Number.isFinite(pt.max_throughput)) metadata.push(tr("最大 ", "Max ") + pt.max_throughput.toFixed(3) + " " + unit.throughput);
    if (Number.isFinite(pt.p50_ms)) metadata.push("P50 " + pt.p50_ms.toFixed(6) + " ms");
    if (pt.baseline_p50_ms > 0 && Number.isFinite(pt.p50_ms)) {
      const before = pt.baseline_p50_ms;
      const saved = 100 * (before - pt.p50_ms) / before;
      const label = pt.policy ? tr("同场原实现", "Original in same run") : tr("同场原配置", "Previous config in same run");
      metadata.push(label + " " + before.toFixed(5) + " ms");
      if (saved >= 0.05) metadata.push(tr("P50 缩短 ", "P50 reduction ") + saved.toFixed(1) + "%");
    }
    if (pt.samples) metadata.push(tr(pt.samples + " 个样本", pt.samples + (pt.samples === 1 ? " sample" : " samples")));
    if (pt.replay_samples) metadata.push(tr("独立回放 " + pt.replay_samples + " 轮", pt.replay_samples + " independent replay rounds"));
    reading.metadata.hidden = !metadata.length;
    reading.metadata.textContent = metadata.join(" · ");
    showReference(reading.theoretical, officialCeiling(), pt);
  }

  function renderChart() {
    const oc = officialCeiling();
    const op = precisionRoof(oc, precision);
    const allPts = selectedPoints();
    const unit = units();
    const activePts = allPts.filter(p => Number.isFinite(p.tflops) && p.tflops > 0);

    const width = svg.clientWidth || 720;
    const height = svg.clientHeight || 400;
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);

    const pad = {left: width < 440 ? 45 : 58, right: 16, top: 26, bottom: 44};
    const bounds = {left: pad.left, right: width - pad.right, top: pad.top, bottom: height - pad.bottom};
    plotBounds = bounds;

    const ridgeX = op?.roof_tflops ? op.roof_tflops / roofSlope(oc) : null;
    const fullX = 1.1 * Math.max(1, ridgeX ?? 0, ...activePts.map(pt => pt.ai));
    const fullY = 1.1 * Math.max(1, op?.roof_tflops ?? 0, ...activePts.map(pt => pt.tflops));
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
    }, tr("算术强度（" + unit.intensity + "）", "Arithmetic intensity (" + unit.intensity + ")")));

    svg.append(svgEl("text", {
      class: "axis-name", x: 16, y: (bounds.top + bounds.bottom) / 2,
      transform: `rotate(-90 16 ${(bounds.top + bounds.bottom) / 2})`, "text-anchor": "middle"
    }, tr("吞吐（" + unit.throughput + "）", "Throughput (" + unit.throughput + ")")));

    const area = svgEl("g", {"clip-path": "url(#plot-clip)"});

    const buildCurve = (ceiling, config) => {
      const ridge = config.roof_tflops / roofSlope(ceiling);
      const xs = ridge > xMin && ridge < xMax ? [xMin, ridge, xMax] : [xMin, xMax];
      return xs.map((x, i) => {
        const y = roofAt(ceiling, config, x);
        return (i ? "L" : "M") + mapX(x).toFixed(2) + " " + mapY(y).toFixed(2);
      }).join(" ");
    };

    if (op?.roof_tflops) {
      area.append(svgEl("path", {
        class: "roof-line roof-official", d: buildCurve(oc, op)
      }));
    } else if (oc?.bandwidth_gbs) {
      // No validated compute peak. Show the sloped bandwidth bound only.
      const slope = roofSlope(oc);
      area.append(svgEl("path", {class: "roof-line roof-official",
        d: "M" + mapX(xMin) + " " + mapY(xMin * slope) + " L" + mapX(xMax) + " " + mapY(xMax * slope)}));
    }

    if (ridgeX !== null && ridgeX >= xMin && ridgeX <= xMax && op.roof_tflops >= yMin && op.roof_tflops <= yMax) {
      const kx = mapX(ridgeX);
      const ky = mapY(op.roof_tflops);
      area.append(svgEl("line", {class: "knee-line", x1: kx, x2: kx, y1: ky, y2: bounds.bottom}));
      area.append(svgEl("circle", {class: "knee-dot", cx: kx, cy: ky, r: 3}));
      const kneeLeft = kx > bounds.right - 145;
      area.append(svgEl("text", {
        class: "knee-label",
        x: kneeLeft ? kx - 6 : kx + 6,
        y: bounds.bottom - 10,
        "text-anchor": kneeLeft ? "end" : "start"
      }, `${tr("拐点", "Ridge")} = ${ridgeX.toFixed(0)}`));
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
    // Flag overlapping readings without displacing any measured coordinate.
    if (allPts.length <= 9) {
      const clusters = [];
      for (const {px, py} of positions) {
        const near = clusters.find(c => Math.hypot(c.x - px, c.y - py) < 10);
        if (near) near.count += 1;
        else clusters.push({x: px, y: py, count: 1});
      }
      for (const {x, y, count} of clusters) {
        if (count === 1) continue;
        const left = x > bounds.right - 38;
        marks.append(svgEl("text", {class: "knee-label", "pointer-events": "none",
          x: x + (left ? -10 : 10), y: y < bounds.top + 18 ? y + 18 : y - 9,
          "text-anchor": left ? "end" : "start"}, "×" + count));
      }
    }
    svg.append(marks, svgEl("rect", {class: "zoom-box", visibility: "hidden"}));

    const pending = allPts.filter(pt => !(pt.tflops > 0));
    const visibleIds = new Set(positions.map(item => item.pt.id));
    const operators = [], aggregates = [];
    for (const pt of [...orderedPts, ...pending]) {
      const grouped = Boolean(aggregateShape(pt));
      const hasValue = pt.tflops > 0;
      const item = document.createElement(hasValue ? "button" : "div");
      item.className = "legend-item";
      const shape = operatorShape(pt);
      const label = document.createElement("span");
      const name = grouped && pt.measurement === "aggregate" ? pt.phase : operatorName(pt, grouped);
      label.textContent = grouped ? name : shape || name;
      item.append(label);
      const outside = hasValue && !visibleIds.has(pt.id);
      const caption = shape ? [grouped ? shape : name] : [];
      if ((pt.representative || pt.policy || pt.replay_samples) && ["comparison", "scalar"].includes(measurement)) {
        if (pt.measurement === "calibration") caption.push(pt.output_dtype);
        if (pt.reported_status === "ranking_unstable") caption.push(tr("排名不稳", "Ranking unstable"));
      } else {
        caption.push(...pointDetails(pt));
      }
      if (outside) caption.push(tr("图外", "Outside view"));
      if (!hasValue) caption.push(tr("待重测", "Pending retest"));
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
    setReading(pt ?? selectedPoints().find(p => p.id === selectedId));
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
    const extra = data.additional_operators?.[precision];
    const modes = new Set([...data.operators[precision], ...(extra ?? [])].map(pt => pt.measurement).filter(Boolean));
    if (extra) {
      modes.add("comparison");
      if (data.comparison_id === "agx-orin-l1-final") modes.add("b1");
      if (extra.some(pt => pt.measurement === "aggregate" && pt.scale === "tensor_scalar")) modes.add("scalar");
    }
    measurementPicker.hidden = modes.size === 0;
    if (modes.size && !modes.has(measurement)) measurement = extra ? "comparison" : modes.has("main") ? "main" : modes.values().next().value;
    measurementSelect.replaceChildren(...[
      ["comparison", modes.has("scalar") ? tr("Thor 对齐 · 逐 token × 通道", "Thor view · Token × channel") : tr("Thor 对齐 · B1", "Thor view · B1")],
      ["scalar", tr("Thor 对齐 · 双标量", "Thor view · Two scalars")],
      ["b1", tr("B1 全部投影", "All B1 projections")],
      ["main", tr("全部投影 · B1 和 B64", "All projections · B1 and B64")],
      ["pure", tr("INT32 纯核诊断", "INT32 kernel diagnostics")], ["calibration", tr("方阵校准", "Square calibration")]]
      .filter(([value]) => modes.has(value)).map(([value, label]) => new Option(label, value, false, measurement === value)));
    updateSummary();
    renderChart();
  }

  // Controls
  const ac = new AbortController();
  const sig = {signal: ac.signal};
  measurementSelect.addEventListener("change", () => {
    measurement = measurementSelect.value;
    selectedId = null;
    zoom = null;
    refreshAll();
  }, sig);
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
  hardwareSelect.value = initial.id;
  hardwareSelect.disabled = devices.length === 1;
  setPrecisionOptions();
  hardwareSelect.addEventListener("change", () => {
    data = devices[hardwareSelect.selectedIndex].report;
    measurement = "comparison";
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
