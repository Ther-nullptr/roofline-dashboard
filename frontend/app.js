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

const evidenceLabels = {
  l1: ["L1 独立微基准", "L1 microbenchmark"],
  calibration: ["方阵校准", "Square calibration"],
  model_projection: ["模型内投影", "In-model projection"],
  model_core: ["整模 Linear Core", "Model Linear Core"],
  fused: ["融合算子", "Fused operator"],
  estimate: ["组合估算", "Composite estimate"],
  multi_launch: ["多次发射实测", "Multi-launch measurement"],
  historical_microbenchmark: ["历史独立测量", "Historical microbenchmark"]
};
const scalingLabels = {
  BF16: ["BF16", "BF16"],
  FP8: ["逐 token × 逐输出通道", "Per-token × per-output-channel"],
  fp8_tensor: ["逐张量标量", "Per-tensor scalar"],
  single_alpha: ["K16 块缩放 + 单 α", "K16 block scales + single α"],
  two_scales: ["K16 块缩放 + 两次全局缩放", "K16 block scales + two global scales"],
  request_scales: ["K16 块缩放 + 逐请求缩放", "K16 block scales + per-request scales"],
  segmented: ["K16 块缩放 + 分段缩放", "K16 block scales + segment scales"]
};
const backendLabels = {cutlass: "CUTLASS", cutlass_evt: "CUTLASS EVT", cublaslt: "cuBLASLt",
  triton: "Triton", tvm: "TVM TIRx", model: "Linear Core"};
const outcomeLabels = {
  cross_backend_tie: ["跨后端持平", "Tie across backends"],
  same_backend_tie: ["同后端配置持平", "Tie within one backend"],
  unstable_comparison: ["对照未通过稳定性门槛，排名未定", "Unstable competitors · ranking unresolved"],
  stable_winner: ["同场领先，选中配置通过重放", "Led the measured round · selection replayed"],
  archived_lead: ["该批次领先", "Led the archived round"],
  only_available_backend: ["仅一个后端有结果", "Only one backend measured"]
};
const frequencyLabels = {full: ["满频", "Full clocks"], dynamic_maxn: ["动态 MAXN", "Dynamic MAXN"],
  emc3200: ["稳定 EMC 3200", "Stable EMC 3200"], emc4266_observed: ["稳定 EMC 4266", "Stable EMC 4266"],
  archived_uncontrolled: ["历史档 · 无频率门禁", "Archived · no clock gate"],
  observed_eligible_blocks: ["有效区组", "Accepted blocks"], recorded_session: ["实测频率", "Recorded clocks"]};
const parameterLabels = {tile: "Tile", stages: "Stages", scheduler: "Scheduler", swizzle: "Swizzle",
  cluster: "Cluster", split_k: "Split-K", algo_id: "Algo ID", lt_version: "Lt", raster: "Raster",
  warps: "Warps", group: "Group", workspace_bytes: "Workspace", tile_id: "Tile ID", stages_id: "Stages ID",
  cluster_shape_id: "Cluster ID", tile_variant: "Tile variant", cta_swizzle: "CTA Swizzle",
  reduction_scheme: "Reduction scheme", output_block: "Output block", k_block: "K block", sm_per_mma: "SM / MMA"};

function translated(labels, code) {
  return labels[code] ? tr(...labels[code]) : code;
}

function variantText(pt) {
  if (pt.variant === "last_strided") return tr("跨步输入", "Strided input");
  if (pt.variant === "constructed_tensor") return tr("真实输入重新量化", "Requantized inputs");
  if (pt.variant === "captured-single_alpha") return tr("独立采集的单 α 输入", "Separate single-α capture");
  return "";
}

function parameterText(parameters, backend) {
  return Object.entries(parameters).filter(([, value]) => value != null).map(([key,value]) => {
    const isLtId = backend === "cublaslt" && ["tile", "stages", "cluster"].includes(key);
    const label = (parameterLabels[key] ?? key) + (isLtId ? " ID" : "");
    const formatted = Array.isArray(value) ? value.join("×") :
      typeof value === "object" ? Object.entries(value).map(([axis, size]) => axis + "=" + size).join(", ") :
      key === "lt_version" ? Math.floor(value / 10000) + "." + Math.floor(value / 100) % 100 :
      key === "workspace_bytes" ? value + " B" : String(value);
    return label + " " + formatted;
  }).join(" · ");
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
  const filters = document.querySelector("#point-filters");
  const fitBtn = document.querySelector("#fit-points");
  const pointSet = document.querySelector("#point-set");
  const pointSetLabels = {
    default: ["默认九点", "Default nine"],
    b1: ["全部 B1 投影", "All B1 projections"],
    b64: ["B64 投影", "B64 projections"],
    extension: ["扩展形状及合同", "Extended shapes and contracts"],
    diagnostic: ["诊断", "Diagnostics"],
    all: ["全部测量", "All measurements"],
    comparison: ["B1 对齐视图", "B1 comparison view"],
    scalar: ["双标量视图", "Two-scalar view"],
    main: ["全部投影 · B1 和 B64", "All projections · B1 and B64"],
    pure: ["INT32 纯核诊断", "INT32 kernel diagnostics"],
    calibration: ["方阵校准", "Square calibration"]
  };
  const filterControls = [
    ["evidence_kind", "point-kind", code => translated(evidenceLabels, code)],
    ["phase", "point-phase", code => code === "prefill" ? "Prefill" : code === "decode" ? "Decode" : code],
    ["m", "point-m", String],
    ["projection", "point-op", code => code.toUpperCase().replace("_", "/")],
    ["scale_mode", "point-scale", code => translated(scalingLabels, code)]
  ].map(([key, id, label]) => ({key, select: document.getElementById(id), label}));
  const reading = {
    name: document.querySelector("#reading-name"),
    hint: document.querySelector("#reading-hint"),
    detail: document.querySelector("#reading-detail"),
    throughput: document.querySelector("#reading-throughput"),
    p50: document.querySelector("#reading-throughput-p50"),
    maximum: document.querySelector("#reading-throughput-max"),
    evidence: document.querySelector("#reading-evidence"),
    sustained: document.querySelector("#measured-reference"),
    theoretical: document.querySelector("#theoretical-reference"),
    axis: document.querySelector("#reading-axis"),
    coordinate: document.querySelector("#reading-coordinate")
  };

  function measuredCeiling() {
    return data.ceilings.measured;
  }

  function officialCeiling() {
    return data.ceilings.official;
  }

  function theoreticalOnly() {
    return Boolean(data.display?.theoretical_only || !measuredCeiling());
  }

  function units() {
    const config = precisionRoof(officialCeiling(), precision) ?? precisionRoof(measuredCeiling(), precision);
    return {throughput: config?.throughput_unit ?? "TFLOP/s", intensity: config?.intensity_unit ?? "FLOP/Byte"};
  }

  function roofSlope(ceiling) {
    return ceiling.bandwidth_gbs / 1000;
  }

  function roofAt(ceiling, config, x) {
    return Math.min(config.roof_tflops ?? Infinity, roofSlope(ceiling) * x);
  }

  function setSwitch(containerId, value) {
    for (const btn of document.querySelectorAll(`#${containerId} button`)) {
      btn.setAttribute("aria-pressed", String(btn.dataset.value === value));
    }
  }

  function reportPoints() {
    const points = data.operators[precision];
    const extra = data.additional_operators?.[precision];
    if (!data.display?.point_sets) {
      if (!extra || !pointSet.value || pointSet.value === "comparison") return points;
      const combined = [...points, ...extra];
      if (pointSet.value === "scalar") return combined.filter(pt => pt.measurement === "calibration" ||
        (pt.scale === "tensor_scalar" && (pt.representative || pt.measurement === "aggregate")));
      return combined.filter(pt => pt.measurement === pointSet.value);
    }
    if (pointSet.value === "all") return points;
    if (pointSet.value === "default" || !pointSet.value) return points.filter(pt => pt.default_point);
    return points.filter(pt => pt.point_set === pointSet.value);
  }

  function visiblePoints() {
    return reportPoints().filter(pt => filters.hidden || filterControls.every(({key, select}) =>
      !select.value || String(pt[key]) === select.value));
  }

  function updateFilters(reset = false) {
    const extra = data.additional_operators?.[precision];
    let options = [];
    if (data.display?.point_sets) {
      options = ["default", "b1", "b64", "extension", "diagnostic", "all"];
    } else if (extra) {
      const modes = new Set([...data.operators[precision], ...extra].map(pt => pt.measurement));
      options = ["comparison", ...["main", "pure", "calibration"].filter(mode => modes.has(mode))];
      if (extra.some(pt => pt.measurement === "aggregate" && pt.scale === "tensor_scalar")) options.splice(1, 0, "scalar");
    }
    const supportsSets = options.length > 0;
    document.querySelector("#point-set-label").hidden = !supportsSets;
    if (supportsSets) {
      const current = !reset && options.includes(pointSet.value) ? pointSet.value : options[0];
      pointSet.replaceChildren(...options.map(key => new Option(translated(pointSetLabels, key), key)));
      pointSet.value = current;
    }
    const points = reportPoints();
    filters.hidden = !supportsSets && !points.some(pt => pt.evidence_kind === "l1");
    for (const {key, select, label} of filterControls) {
      const values = [...new Set(points.map(pt => pt[key]).filter(value => value != null))];
      values.sort(key === "m" ? (a, b) => a - b : undefined);
      const selected = reset ? "" : select.value;
      select.replaceChildren(new Option(tr("全部", "All"), ""), ...values.map(value => new Option(label(value), value)));
      select.value = values.some(value => String(value) === selected) ? selected : "";
    }
    document.querySelector("#point-scale-label").hidden = !points.some(pt => pt.scale_mode);
  }

  function updateSummary() {
    const mc = measuredCeiling();
    const oc = officialCeiling();
    const mp = precisionRoof(mc, precision);
    const op = precisionRoof(oc, precision);
    const points = visiblePoints();
    const measured = points.filter(pt => pt.tflops > 0).length;
    const pending = points.length - measured;
    const title = typeof data.title === "string" && data.title !== legacyThorTitle ? data.title.trim() : "";
    setBilingualText(document.querySelector("#report-title"), title || "硬件性能分析", title || "Hardware performance");
    document.querySelector("#report-subtitle").textContent =
      tr(measured + " 项实测", measured + " measured") + (pending ? tr(" · " + pending + " 项待测", " · " + pending + " pending") : "");
    document.querySelector("#report").dataset.precision = precision;
    document.querySelector("#summary-precision").textContent = precision;
    const officialOnly = theoreticalOnly();
    document.querySelector(".official-key").hidden = !op;
    document.querySelector(".measured-key").hidden = officialOnly;
    const unit = units();
    const items = [
      [tr("理论算力", "Theoretical compute"), op?.roof_tflops != null ? op.roof_tflops + " " + unit.throughput : tr("未提供", "Unavailable")],
      [tr("理论带宽", "Theoretical bandwidth"), oc?.bandwidth_gbs ? oc.bandwidth_gbs + " GB/s" : tr("未提供", "Unavailable")],
    ];
    if (officialOnly && op?.ridge_ai) items.push([tr("理论拐点", "Theoretical ridge"), op.ridge_ai + " " + unit.intensity]);
    if (!officialOnly) {
      items.unshift(
        [tr("实测算力", "Sustained compute"), mp.roof_tflops.toFixed(2) + " " + unit.throughput],
        [tr("实测带宽", "Sustained bandwidth"), mc.bandwidth_gbs.toFixed(2) + " GB/s"]);
      items.push([tr("实测拐点", "Measured ridge"), mp.ridge_ai + " " + unit.intensity]);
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

  function showReference(row, ceiling, pt) {
    const config = precisionRoof(ceiling, precision);
    const value = row.querySelector(".ceiling-value");
    const attainment = row.querySelector(".attainment-value");
    attainment.parentElement.hidden = !config;
    if (!config) {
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
    reading.evidence.hidden = true;
    reading.name.textContent = pt ? [operatorName(pt), operatorShape(pt)].filter(Boolean).join(" ") : "";
    if (!pt) return;
    const unit = units();
    const hasMaximum = pt.max_tflops != null;
    reading.p50.hidden = !hasMaximum || pt.p50_tflops == null;
    reading.maximum.hidden = !hasMaximum;
    if (hasMaximum) {
      const digits = pt.tflops < 5 ? 4 : 2;
      reading.throughput.textContent = tr("平均值 ", "Mean ") + pt.tflops.toFixed(digits) + " " + units().throughput;
      if (!reading.p50.hidden) reading.p50.textContent = "P50 " + pt.p50_tflops.toFixed(digits) + " " + units().throughput;
      reading.maximum.textContent = tr("最高值 ", "Max ") + pt.max_tflops.toFixed(digits) + " " + units().throughput;
    } else {
      reading.throughput.textContent = pt.tflops.toFixed(pt.tflops < 5 ? 3 : 1) + " " + units().throughput;
    }
    reading.axis.textContent = "AI";
    reading.coordinate.textContent = Number(pt.ai.toPrecision(6)) + " " + unit.intensity;
    reading.sustained.hidden = theoreticalOnly();
    if (!reading.sustained.hidden) showReference(reading.sustained, measuredCeiling(), pt);
    showReference(reading.theoretical, officialCeiling(), pt);

    const fields = [];
    if (pt.evidence_kind) fields.push([tr("测量类别", "Measurement"), translated(evidenceLabels, pt.evidence_kind)]);
    if (pt.p50_ms != null) fields.push([tr("P50 延迟", "P50 latency"), pt.p50_ms.toPrecision(5) + " ms"]);
    if (pt.scale_mode) fields.push([tr("缩放合同", "Scaling"), translated(scalingLabels, pt.scale_mode)]);
    if (variantText(pt)) fields.push([tr("输入", "Input"), variantText(pt)]);
    if (Array.isArray(pt.activation_stride)) fields.push([tr("激活步长", "Activation stride"), pt.activation_stride.join(", ")]);
    if (pt.backend) fields.push([tr("选中后端", "Selected backend"), backendLabels[pt.backend] ?? pt.backend]);
    if (pt.kernel) fields.push([tr("核实现", "Kernel"), pt.kernel]);
    const parameters = parameterText(pt.parameters ?? {}, pt.backend);
    if (parameters) fields.push([tr("配置", "Configuration"), parameters]);
    if (pt.frequency_profile) {
      const clocks = ["gpu_hz", "memory_hz"].flatMap((key, index) => {
        const hz = pt.frequency?.[key];
        if (!hz?.length) return [];
        const range = hz.length === 1 ? hz[0]/1e6 : [Math.min(...hz)/1e6, Math.max(...hz)/1e6].join("–");
        return [(index === 0 ? "GPU " : "EMC ") + range + " MHz"];
      });
      fields.push([tr("频率档", "Clock profile"), [translated(frequencyLabels, pt.frequency_profile), ...clocks].join(" · ")]);
    }
    if (pt.reference_warning) fields.push([tr("稳定性", "Stability"),
      tr("历史参考漂移，保留实测及重放记录", "Historical reference drift. Measurement and replay retained.")]);
    if (Object.hasOwn(outcomeLabels, pt.selection_outcome)) {
      fields.push([tr("选型结果", "Selection"), translated(outcomeLabels, pt.selection_outcome)]);
    }
    else if (pt.stability === "tied") fields.push([tr("稳定性", "Stability"), tr("配对持平", "Paired tie")]);
    else if (pt.stability === "stable_winner") fields.push([tr("选型结果", "Selection"), translated(outcomeLabels, "stable_winner")]);
    if (pt.source) fields.push([tr("数据来源", "Source"), pt.source]);
    reading.evidence.hidden = !fields.length;
    reading.evidence.replaceChildren(...fields.map(([name, value]) => {
      const group = document.createElement("div");
      const term = document.createElement("dt");
      const reading = document.createElement("dd");
      term.textContent = name;
      reading.textContent = value;
      group.append(term, reading);
      return group;
    }));
  }

  function renderChart() {
    const mc = measuredCeiling();
    const oc = officialCeiling();
    const mp = precisionRoof(mc, precision);
    const op = precisionRoof(oc, precision);
    const allPts = visiblePoints();
    const activePts = allPts.filter(p => Number.isFinite(p.tflops) && p.tflops > 0);
    fitBtn.disabled = !activePts.length;

    const width = svg.clientWidth || 720;
    const height = svg.clientHeight || 400;
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);

    const pad = {left: width < 440 ? 45 : 58, right: 16, top: 26, bottom: 44};
    const bounds = {left: pad.left, right: width - pad.right, top: pad.top, bottom: height - pad.bottom};
    plotBounds = bounds;

    const officialOnly = theoreticalOnly();
    const knee = officialOnly && op ? op : mp;
    const ridgeX = knee?.ridge_ai ?? 0;
    const fullX = 1.1 * Math.max(1, ridgeX, op?.ridge_ai ?? 0, ...activePts.map(pt => pt.ai));
    const fullY = 1.1 * Math.max(1, knee?.roof_tflops ?? 0, op?.roof_tflops ?? 0, ...activePts.map(pt => pt.tflops));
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
      const ridge = config.roof_tflops / roofSlope(ceiling);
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
      mark.dataset.kind = pt.evidence_kind ?? "other";
      mark.classList.toggle("selected", pt.id === selectedId);
      const symbol = pt.evidence_kind === "calibration"
        ? svgEl("rect", {class: "evidence-symbol", x: -4.5, y: -4.5, width: 9, height: 9})
        : pt.evidence_kind === "fused"
        ? svgEl("path", {class: "evidence-symbol", d: "M0 -6 6 5 -6 5Z"})
        : aggregateShape(pt)
        ? svgEl("path", {class: "aggregate-symbol", d: "M0 -6.5 6.5 0 0 6.5 -6.5 0Z"})
        : svgEl("circle", {class: "dot", r: 5});
      mark.append(svgEl("circle", {class: "halo", r: 9}), symbol);
      marks.append(mark);
      positions.push({pt, px, py, el: mark});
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
      const name = operatorName(pt, grouped);
      label.textContent = grouped ? name : shape || name;
      item.append(label);
      const outside = hasValue && !visibleIds.has(pt.id);
      const caption = shape ? [grouped ? shape : name] : [];
      if (pt.evidence_kind) caption.push(translated(evidenceLabels, pt.evidence_kind));
      if (pt.scale_mode && pt.scale_mode !== "BF16") caption.push(translated(scalingLabels, pt.scale_mode));
      if (variantText(pt)) caption.push(variantText(pt));
      if (pt.selection_outcome === "unstable_comparison") caption.push(tr("对照不稳", "Unstable comparison"));
      if (pt.reference_warning) caption.push(tr("参考漂移", "Reference drift"));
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

  function refreshAll(reset = false) {
    updateFilters(reset === true);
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
  const hardwareName = document.querySelector("#hardware-name");
  const name = devices[0].name;
  setBilingualText(hardwareName, name ?? "未指定硬件", name ?? "Unspecified hardware");
  hardwareName.hidden = !singleDevice;
  hardwareSelect.closest("label").hidden = singleDevice;
  hardwareSelect.disabled = singleDevice;
  setPrecisionOptions();
  hardwareSelect.addEventListener("change", () => {
    data = devices[hardwareSelect.selectedIndex].report;
    selectedId = zoom = drag = null;
    setPrecisionOptions();
    refreshAll(true);
  }, sig);
  document.addEventListener("report-language-change", refreshAll, sig);
  precisionSwitch.addEventListener("click", ev => {
    const btn = ev.target.closest("button[data-value]");
    if (!btn || btn.dataset.value === precision) return;
    precision = btn.dataset.value;
    setSwitch("precision-switch", precision);
    selectedId = null;
    zoom = null;
    refreshAll(true);
  }, sig);

  filters.addEventListener("change", event => {
    selectedId = zoom = drag = null;
    if (event.target === pointSet) updateFilters();
    updateSummary();
    renderChart();
  }, sig);
  fitBtn.addEventListener("click", () => {
    const points = visiblePoints().filter(pt => pt.tflops > 0);
    if (!points.length) return;
    zoom = ["ai", "tflops"].map(key => {
      const values = points.map(pt => pt[key]);
      const low = Math.min(...values), high = Math.max(...values);
      const margin = Math.max((high - low) * 0.12, high * 0.05);
      return [Math.max(0, low - margin), high + margin];
    });
    renderChart();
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
