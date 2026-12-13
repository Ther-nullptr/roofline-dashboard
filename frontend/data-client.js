"use strict";

function reportPrecisions(report) {
  return Object.keys(report?.operators ?? {}).filter(key => key.trim());
}

function precisionRoof(ceiling, precision) {
  const configs = ceiling?.precisions;
  if (!configs || !Object.hasOwn(configs, precision) || !configs[precision]) return null;
  const config = configs[precision];
  const peak = config.roof_tflops;
  const bandwidth = ceiling.bandwidth_gbs;
  if (!(peak > 0 || bandwidth > 0)) return null;
  return {...config, ridge_ai: peak > 0 && bandwidth > 0 ? peak * 1000 / bandwidth : null};
}

function normalizePoint(point) {
  return {...point, max_tflops: point?.max_tflops ?? point?.max_throughput,
    samples: point?.samples ?? point?.sample_count, parameters: point?.parameters ?? point?.config,
    source: point?.source ?? point?.source_id};
}

function normalizeRooflineData(input) {
  const positive = value => Number.isFinite(value) && value > 0;
  const available = reportPrecisions(input);
  if (!available.length) throw new ReportError("没有可显示的精度。", "No supported precision is available.");
  const operators = {};
  for (const p of available) {
    for (const ceiling of [input.ceilings?.official, input.ceilings?.measured]) {
      const peak = ceiling?.precisions?.[p]?.roof_tflops;
      if ((peak != null && !positive(peak)) ||
          (ceiling?.bandwidth_gbs != null && !positive(ceiling.bandwidth_gbs))) {
        throw new ReportError(p + " 的基准参数无效。", "Invalid reference parameters for " + p + ".");
      }
    }
    const points = input.operators[p];
    if (!Array.isArray(points)) throw new ReportError(p + " 缺少算子列表。", "Missing operator list for " + p + ".");
    const ids = new Set();
    operators[p] = points.map(raw => {
      const point = normalizePoint(raw);
      if (typeof point.name !== "string" || !point.name.trim() || typeof point.id !== "string" ||
          !point.id.trim() || ids.has(point.id) || (point.tflops != null &&
          (!Number.isFinite(point.tflops) || (point.tflops > 0 && !positive(point.ai))))) {
        throw new ReportError(p + " 的算子名称、编号或测量值无效。", "Invalid operator name, ID or measurement for " + p + ".");
      }
      if ((point.p50_ms != null && !positive(point.p50_ms)) ||
          (point.max_tflops != null && (!positive(point.tflops) || !positive(point.max_tflops) ||
           point.max_tflops < point.tflops))) {
        throw new ReportError(p + " 的最高吞吐或时延无效。", "Invalid maximum throughput or latency for " + p + ".");
      }
      if (point.samples != null && (!Number.isSafeInteger(point.samples) || point.samples < 0)) {
        throw new ReportError(p + " 的样本数无效。", "Invalid sample count for " + p + ".");
      }
      ids.add(point.id);
      return point;
    });
  }
  return {...input, operators};
}

function devicesInReport(input) {
  const catalog = input != null && Object.hasOwn(input, "devices");
  const reports = catalog ? input.devices : [input];
  if (!Array.isArray(reports) || !reports.length) {
    throw new ReportError("硬件列表为空或格式无效。", "Provide a non-empty devices list.");
  }
  const ids = new Set();
  return reports.map(input => {
    const report = normalizeRooflineData(input);
    const hw = report.hardware;
    if (!catalog && hw === undefined) {
      return {id: "legacy", name: null, report};
    }
    if (typeof hw?.id !== "string" || !hw.id.trim() || typeof hw.name !== "string" ||
        !hw.name.trim() || ids.has(hw.id.trim())) {
      throw new ReportError("每项硬件需要唯一的 hardware.id 和非空的 hardware.name。",
        "Each device needs a unique hardware.id and a non-empty hardware.name.");
    }
    const id = hw.id.trim();
    ids.add(id);
    return {id, name: hw.name.trim(), report};
  });
}

async function readDefaultRoofline() {
  const embedded = document.querySelector("#roofline-data");
  if (embedded?.textContent.trim()) return JSON.parse(embedded.textContent);
  const url = document.querySelector('meta[name="roofline-data-url"]')?.content || "/api/roofline";
  const response = await fetch(url, {headers: {Accept: "application/json"}});
  if (!response.ok) throw new ReportError("读取报告失败（HTTP " + response.status + "）。", "Report request failed (HTTP " + response.status + ").");
  return response.json();
}

async function readRooflineFile(file) {
  return JSON.parse(await file.text());
}
