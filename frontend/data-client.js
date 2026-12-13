"use strict";

const legacyThorTitle = "NVIDIA Thor Roofline · 单算子吞吐分析";

function reportPrecisions(report) {
  const configs = (report.ceilings.measured ?? report.ceilings.official).precisions;
  return Object.keys(configs).filter(key => key.trim() && configs[key] != null);
}

function precisionRoof(ceiling, precision) {
  const configs = ceiling?.precisions;
  return configs && Object.hasOwn(configs, precision) ? configs[precision] : null;
}

function normalizeRooflineData(input) {
  const measured = input?.ceilings?.measured;
  const official = input?.ceilings?.official;
  const positive = value => Number.isFinite(value) && value > 0;
  const validRoof = roof => roof && ["roof_tflops", "weight_bytes", "ridge_ai", "ridge_m"].every(key => positive(roof[key]));
  const baseline = measured ?? official;
  if (!baseline?.precisions || !positive(baseline.bandwidth_gbs) || !input.operators) {
    throw new ReportError("需要有效的上限、带宽和算子数据。", "Provide ceilings, bandwidth and operator data.");
  }
  const available = reportPrecisions(input);
  if (!available.length) throw new ReportError("没有可显示的精度。", "No supported precision is available.");
  for (const p of available) {
    const reference = precisionRoof(official, p);
    const validReference = reference?.bandwidth_only === true
      ? positive(reference.weight_bytes) && reference.roof_tflops == null
      : validRoof(reference);
    if ((measured && !validRoof(measured.precisions[p])) ||
        (reference && (!validReference || !positive(official.bandwidth_gbs)))) {
      throw new ReportError(p + " 的基准参数无效。", "Invalid reference parameters for " + p + ".");
    }
    const points = input.operators[p];
    const extra = input.additional_operators?.[p] ?? [];
    if (!Array.isArray(points) || !Array.isArray(extra)) throw new ReportError(p + " 缺少算子列表。", "Missing operator list for " + p + ".");
    const ids = new Set();
    for (const point of [...points, ...extra]) {
      if (!point || typeof point.name !== "string" || !point.name.trim() || typeof point.id !== "string" ||
          !point.id.trim() || ids.has(point.id) || (point.tflops != null &&
          (!Number.isFinite(point.tflops) || (point.tflops > 0 && (!positive(point.ai) || !positive(point.m)))))) {
        throw new ReportError(p + " 的算子名称、编号或测量值无效。", "Invalid operator name, ID or measurement for " + p + ".");
      }
      if ((point.p50_ms != null && !positive(point.p50_ms)) ||
          (point.p50_tflops != null && (!positive(point.p50_tflops) || !positive(point.tflops) ||
            (point.max_tflops != null && point.p50_tflops > point.max_tflops)))) {
        throw new ReportError(p + " 的 P50 延迟或吞吐无效。", "Invalid P50 latency or throughput for " + p + ".");
      }
      if (point.max_tflops != null && (!positive(point.tflops) || !Number.isFinite(point.max_tflops) ||
          point.max_tflops < point.tflops)) {
        throw new ReportError(p + " 的算子最高吞吐无效。", "Invalid operator maximum throughput for " + p + ".");
      }
      ids.add(point.id);
    }
  }
  return input;
}

function devicesInReport(input) {
  const catalog = input != null && Object.hasOwn(input, "devices");
  const reports = catalog ? input.devices : [input];
  if (!Array.isArray(reports) || !reports.length) {
    throw new ReportError("硬件列表为空或格式无效。", "Provide a non-empty devices list.");
  }
  const ids = new Set();
  return reports.map(report => {
    normalizeRooflineData(report);
    const hw = report.hardware;
    if (!catalog && hw === undefined) {
      return {id: "legacy", name: report.title === legacyThorTitle ? "NVIDIA Thor" : null, report};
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
