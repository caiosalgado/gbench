import { useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Activity, AlertTriangle, CheckCircle2, Gauge, ShieldAlert, Zap } from 'lucide-react';
import type { SummaryRecord } from '../types/gbench';

interface PerfChartsProps {
  records: SummaryRecord[];
  maxCvPercentThreshold?: number;
}

type PerfBucket = 'serving_text' | 'serving_mm' | 'throughput' | 'stress';

const CHART_CURSOR = { fill: 'rgba(148, 163, 184, 0.08)' };
const BAR_CHART_MARGIN = { top: 8, right: 12, bottom: 4, left: 4 };

function truncateChartLabel(v: string): string {
  return v.length > 18 ? `${v.slice(0, 17)}…` : v;
}

function ChartEmptyState() {
  return (
    <div className="h-full w-full flex items-center justify-center text-center px-3">
      <span className="text-[11px] font-mono text-[var(--ink-secondary)]">
        No non-null metric values recorded.
      </span>
    </div>
  );
}

function CvTierBadge({
  cv,
  threshold = 5,
}: {
  cv: number | null | undefined;
  threshold?: number;
}) {
  if (typeof cv !== 'number' || Number.isNaN(cv)) {
    return (
      <span className="px-1.5 py-0.5 rounded text-[10px] font-mono panel-elevated text-[var(--ink-secondary)]">
        CV —
      </span>
    );
  }
  const ratio = cv / Math.max(threshold, 0.1);
  if (ratio <= 1) {
    return (
      <span
        className="px-1.5 py-0.5 rounded text-[10px] font-mono bg-[var(--emerald-soft)] text-[var(--emerald)] border border-[var(--emerald)]/30"
        title={`Within repeatability threshold (<= ${threshold}%)`}
      >
        CV {cv.toFixed(1)}% (≤1×)
      </span>
    );
  }
  if (ratio <= 2) {
    return (
      <span
        className="px-1.5 py-0.5 rounded text-[10px] font-mono bg-[var(--amber-soft)] text-[var(--amber)] border border-[var(--amber)]/30"
        title={`Moderate variance (1×–2× of ${threshold}% threshold)`}
      >
        CV {cv.toFixed(1)}% (1–2×)
      </span>
    );
  }
  return (
    <span
      className="px-1.5 py-0.5 rounded text-[10px] font-mono bg-[var(--crimson-soft)] text-[var(--crimson)] border border-[var(--crimson)]/30"
      title={`High variance (> 2× of ${threshold}% threshold)`}
    >
      CV {cv.toFixed(1)}% (&gt;2×)
    </span>
  );
}

function CvLegend() {
  return (
    <div className="flex flex-wrap items-center gap-1.5 text-[10px] font-mono">
      <span className="px-1.5 py-0.5 rounded bg-[var(--emerald-soft)] text-[var(--emerald)]">
        CV ≤1× valid
      </span>
      <span className="px-1.5 py-0.5 rounded bg-[var(--amber-soft)] text-[var(--amber)]">
        CV (1×,2×] caution
      </span>
      <span className="px-1.5 py-0.5 rounded bg-[var(--crimson-soft)] text-[var(--crimson)]">
        CV &gt;2× unstable
      </span>
    </div>
  );
}

function ChartTooltip({
  active,
  payload,
  label,
}: {
  active?: boolean;
  payload?: Array<{ name?: string; value?: unknown; color?: string }>;
  label?: string | number;
}) {
  if (!active || !payload || payload.length === 0) return null;
  const hasLabel = label !== undefined && label !== null && String(label) !== '';
  return (
    <div className="panel-surface rounded p-2.5 shadow-md text-[11px] font-mono space-y-1 border border-[var(--border-strong)] max-w-[260px] break-words">
      {hasLabel && (
        <div className="font-semibold text-[var(--ink-primary)] border-b border-[var(--border-hairline)] pb-1">
          {String(label)}
        </div>
      )}
      {payload.map((entry, idx) => (
        <div key={`${entry.name}-${idx}`} className="flex items-center justify-between gap-3">
          <span className="flex items-center gap-1.5 text-[var(--ink-secondary)] min-w-0">
            {entry.color && (
              <span
                className="w-2 h-2 rounded-xs shrink-0"
                style={{ backgroundColor: entry.color }}
                aria-hidden="true"
              />
            )}
            <span>{entry.name}:</span>
          </span>
          <span className="text-[var(--ink-primary)] font-semibold shrink-0">
            {typeof entry.value === 'number' && Number.isFinite(entry.value)
              ? entry.value.toFixed(2)
              : '—'}
          </span>
        </div>
      ))}
    </div>
  );
}

function finiteOrNull(v: unknown): number | null {
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

function pickFirstNumber(rec: SummaryRecord, keys: string[]): number | null {
  for (const k of keys) {
    const val = finiteOrNull(rec[k]);
    if (val !== null) return val;
  }
  return null;
}

function pickLatencyMs(rec: SummaryRecord, metric: 'ttft' | 'tpot' | 'itl'): number | null {
  return pickFirstNumber(rec, [
    `${metric}_p50_ms`,
    `median_${metric}_ms`,
    `median_${metric}_ms_mean`,
    `mean_${metric}_ms`,
    `mean_${metric}_ms_mean`,
  ]);
}

function pickCv(rec: SummaryRecord): number | null {
  const keys: string[] = [];
  if (typeof rec.repeatability_metric === 'string' && rec.repeatability_metric.trim()) {
    keys.push(`${rec.repeatability_metric.trim()}_cv_percent`);
  }
  keys.push(
    'output_tokens_per_second_cv_percent',
    'output_throughput_cv_percent',
    'total_tokens_per_second_cv_percent',
    'request_throughput_cv_percent',
    'p99_ttft_run_to_run_cv_percent',
    'mean_tpot_ms_cv_percent',
  );
  return pickFirstNumber(rec, keys);
}

function pickThroughputTokPerSec(rec: SummaryRecord, isServing: boolean): number | null {
  const keys = isServing
    ? [
        'output_throughput_mean',
        'output_throughput',
        'output_token_throughput',
        'output_tokens_per_second_mean',
        'output_tokens_per_second',
      ]
    : [
        'output_tokens_per_second_mean',
        'output_tokens_per_second',
        'output_throughput_mean',
        'output_throughput',
        'output_token_throughput',
      ];
  return pickFirstNumber(rec, keys);
}

function pickTotalTokensPerSec(rec: SummaryRecord): number | null {
  return pickFirstNumber(rec, [
    'total_tokens_per_second_mean',
    'total_tokens_per_second',
    'total_throughput_mean',
    'total_throughput',
    'total_token_throughput',
  ]);
}

function pickRequestThroughput(rec: SummaryRecord): number | null {
  const direct = pickFirstNumber(rec, [
    'request_throughput_mean',
    'request_throughput',
    'requests_per_second_mean',
    'requests_per_second',
  ]);
  if (direct !== null) return direct;
  // Fallback for legacy MM throughput artifacts that stored requests_per_second
  // only inside per-iteration entries.
  const iters = (rec as { iterations?: unknown }).iterations;
  if (Array.isArray(iters)) {
    const vals = iters
      .map((it) => {
        if (!it || typeof it !== 'object') return null;
        const obj = it as Record<string, unknown>;
        return (
          finiteOrNull(obj.request_throughput) ??
          finiteOrNull(obj.requests_per_second)
        );
      })
      .filter((v): v is number => v !== null);
    if (vals.length > 0) {
      return vals.reduce((a, b) => a + b, 0) / vals.length;
    }
  }
  return null;
}

function isMultimodalRecord(rec: SummaryRecord): boolean {
  if (rec.multimodal === true || rec.benchmark_type?.endsWith('_multimodal')) {
    return true;
  }
  if (
    rec.run_fingerprint &&
    typeof rec.run_fingerprint === 'object' &&
    rec.run_fingerprint.multimodal === true
  ) {
    return true;
  }
  return false;
}

const SERVING_TYPES = new Set(['serving', 'serving_multimodal']);
const THROUGHPUT_TYPES = new Set(['throughput', 'throughput_multimodal']);
const STRESS_TYPES = new Set(['stress_test', 'stress_test_multimodal']);

function classifyPerfRecord(r: SummaryRecord): PerfBucket | null {
  const bt = r.benchmark_type;
  const isMm = isMultimodalRecord(r);
  if (bt) {
    if (SERVING_TYPES.has(bt)) return isMm ? 'serving_mm' : 'serving_text';
    if (THROUGHPUT_TYPES.has(bt)) return 'throughput';
    if (STRESS_TYPES.has(bt)) return 'stress';
    return null;
  }
  if (r.stress_test === true || Array.isArray(r.sweep_points)) return 'stress';
  if (pickLatencyMs(r, 'ttft') !== null || pickLatencyMs(r, 'tpot') !== null) {
    return isMm ? 'serving_mm' : 'serving_text';
  }
  if (
    typeof r.output_tokens_per_second_mean === 'number' ||
    typeof r.output_tokens_per_second === 'number' ||
    typeof r.output_throughput_mean === 'number' ||
    typeof r.output_throughput === 'number' ||
    typeof r.total_tokens_per_second_mean === 'number' ||
    typeof r.total_tokens_per_second === 'number'
  ) {
    return 'throughput';
  }
  return null;
}

function ensureUniqueLabels<T extends { label: string }>(rows: T[]): T[] {
  const counts = new Map<string, number>();
  for (const row of rows) {
    counts.set(row.label, (counts.get(row.label) ?? 0) + 1);
  }
  const seen = new Map<string, number>();
  return rows.map((row) => {
    if ((counts.get(row.label) ?? 0) <= 1) return row;
    const n = (seen.get(row.label) ?? 0) + 1;
    seen.set(row.label, n);
    return { ...row, label: `${row.label} #${n}` };
  });
}

function formatLengthToken(prefix: 'in' | 'out', val: unknown): string | null {
  if (typeof val === 'number' && !Number.isNaN(val)) {
    return `${prefix}${val}`;
  }
  if (typeof val === 'string') {
    const trimmed = val.trim();
    if (!trimmed) return null;
    if (trimmed === 'img') return 'img';
    if (trimmed.startsWith(prefix)) return trimmed;
    return `${prefix}${trimmed}`;
  }
  return null;
}

function formatThroughputGeometry(
  rec: SummaryRecord,
  idx: number,
  showModel: boolean,
): { label: string; tableLabel: string; isMm: boolean } {
  const isMm = isMultimodalRecord(rec);
  const inVal = rec.input_length ?? rec.input_len ?? rec.input_length_nominal;
  const outVal = rec.output_length ?? rec.output_len;
  const inPart = formatLengthToken('in', inVal);
  const outPart = formatLengthToken('out', outVal);
  const geom =
    inPart && outPart ? `${inPart} / ${outPart}` : (inPart ?? outPart ?? null);

  const rawCampaign =
    typeof rec.campaign === 'string' && rec.campaign.trim()
      ? rec.campaign.trim()
      : null;
  const campaign =
    rawCampaign && rawCampaign.toLowerCase() !== 'custom' ? rawCampaign : null;
  const dataset =
    typeof rec.dataset === 'string' && rec.dataset.trim()
      ? rec.dataset.trim()
      : typeof rec.workload_dataset === 'string' && rec.workload_dataset.trim()
        ? rec.workload_dataset.trim()
        : null;

  const mmPrefix = isMm ? 'MM ' : '';
  let baseLabel: string;
  if (campaign && geom) {
    baseLabel = `${mmPrefix}${campaign} · ${geom}`;
  } else if (geom) {
    baseLabel = `${mmPrefix}${geom}`;
  } else if (campaign) {
    baseLabel = `${mmPrefix}${campaign}`;
  } else if (dataset) {
    baseLabel = `${mmPrefix}${dataset}`;
  } else {
    baseLabel = `${mmPrefix}config #${idx + 1}`;
  }

  const modelShort = rec.model_short ?? rec.model_name ?? rec.model;
  const labelWithModel =
    showModel && modelShort ? `${baseLabel} · ${modelShort}` : baseLabel;

  return {
    label: labelWithModel,
    tableLabel: labelWithModel,
    isMm,
  };
}

function stressCertBadge(rec: SummaryRecord): {
  label: string;
  tone: 'emerald' | 'amber' | 'rose' | 'crimson';
} {
  const cert = rec.certification;
  const outcome = cert?.outcome;
  const isCertified = Boolean(rec.max_sustainable_qps_certified || cert?.certified);
  const isLowerBound =
    outcome === 'certified_lower_bound' ||
    (isCertified &&
      (outcome === 'lower_bound' ||
        cert?.censored_at_cap === true ||
        (Array.isArray(cert?.interval) &&
          cert.interval.length >= 2 &&
          cert.interval[1] === null) ||
        (typeof cert?.note === 'string' &&
          cert.note.toLowerCase().includes('lower bound')) ||
        (typeof cert?.resolution_pct === 'number' && cert.resolution_pct > 9.1)));

  if (isLowerBound) {
    return { label: 'CERTIFIED LOWER BOUND', tone: 'emerald' };
  }
  if (isCertified) {
    return { label: 'CERTIFIED', tone: 'emerald' };
  }
  if (outcome === 'censored') {
    return { label: 'CENSORED', tone: 'amber' };
  }
  if (outcome === 'refuted') {
    return { label: 'REFUTED', tone: 'rose' };
  }
  const noRateReason =
    typeof rec.no_rate_reason === 'string'
      ? rec.no_rate_reason.toLowerCase()
      : '';
  const sweepPts = Array.isArray(rec.sweep_points) ? rec.sweep_points : [];
  const hasPoolFailed =
    noRateReason.includes('pool failed') ||
    sweepPts.some(
      (pt) =>
        Array.isArray(pt.flags) &&
        pt.flags.some(
          (f) =>
            typeof f === 'string' &&
            f.toLowerCase().includes('client pool failed'),
        ),
    );
  if (hasPoolFailed) {
    return { label: 'POOL FAILED', tone: 'crimson' };
  }
  const isClientBound =
    rec.client_bound === true ||
    sweepPts.some((pt) => pt.client_bound === true) ||
    noRateReason.includes('client_bound') ||
    noRateReason.includes('client bound') ||
    noRateReason.includes('client-bound');
  if (isClientBound) {
    return { label: 'CLIENT_BOUND', tone: 'amber' };
  }
  return { label: 'UNCERTIFIED', tone: 'amber' };
}

function ServingSection({
  records,
  modality,
  maxCvPercentThreshold,
}: {
  records: SummaryRecord[];
  modality: 'text' | 'multimodal';
  maxCvPercentThreshold: number;
}) {
  const distinctModels = new Set(
    records
      .map((r) => r.model_short ?? r.model_name ?? r.model ?? '')
      .filter(Boolean),
  );
  const showModel = distinctModels.size > 1;

  const rawRows = records.map((r, idx) => {
    const campaign =
      typeof r.campaign === 'string' && r.campaign.trim()
        ? r.campaign.trim()
        : `config #${idx + 1}`;
    const batchPart =
      r.batch_size !== undefined && r.batch_size !== null && r.batch_size !== 'N/A'
        ? ` b${r.batch_size}`
        : ` #${idx + 1}`;
    const modelShort = r.model_short ?? r.model_name ?? r.model ?? null;
    const modelPart = showModel && modelShort ? ` · ${modelShort}` : '';
    return {
      label: `${campaign}${modelPart}${batchPart}`,
      campaign,
      model: modelShort,
      batch: r.batch_size ?? '—',
      ttftMs: pickLatencyMs(r, 'ttft'),
      tpotMs: pickLatencyMs(r, 'tpot'),
      itlMs: pickLatencyMs(r, 'itl'),
      tokPerSec: pickThroughputTokPerSec(r, true),
      cv: pickCv(r),
      benchmarkType: r.benchmark_type ?? 'serving',
    };
  });
  const chartData = ensureUniqueLabels(rawRows);
  const hasLatencyMetrics = chartData.some(
    (d) => d.ttftMs !== null || d.tpotMs !== null || d.itlMs !== null,
  );
  const hasServingThroughput = chartData.some((d) => d.tokPerSec !== null);

  return (
    <div className="panel-surface rounded-md p-4 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] pb-2.5">
        <div className="flex items-center gap-2 min-w-0">
          <Gauge className="w-4 h-4 text-[var(--accent)] shrink-0" />
          <h3 className="text-xs font-semibold uppercase tracking-wider min-w-0">
            {modality === 'multimodal'
              ? 'Serving Latency & Throughput — Multimodal'
              : 'Serving Latency & Throughput — Text'}
          </h3>
        </div>
        <CvLegend />
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        <div className="panel-inset rounded p-3 min-w-0">
          <div className="text-[11px] font-mono text-[var(--ink-secondary)] mb-2">
            TTFT / TPOT / ITL p50 (ms)
          </div>
          <div className="h-56 w-full">
            {hasLatencyMetrics ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={BAR_CHART_MARGIN}>
                  <CartesianGrid stroke="var(--border-hairline)" strokeDasharray="3 3" />
                  <XAxis
                    dataKey="label"
                    tick={{ fontSize: 10, fill: 'var(--ink-secondary)' }}
                    tickFormatter={truncateChartLabel}
                  />
                  <YAxis tick={{ fontSize: 10, fill: 'var(--ink-secondary)' }} />
                  <Tooltip content={<ChartTooltip />} cursor={CHART_CURSOR} />
                  <Legend wrapperStyle={{ fontSize: 10 }} />
                  <Bar dataKey="ttftMs" name="TTFT (ms)" fill="#14b8a6" radius={[2, 2, 0, 0]} />
                  <Bar dataKey="tpotMs" name="TPOT (ms)" fill="#f59e0b" radius={[2, 2, 0, 0]} />
                  <Bar dataKey="itlMs" name="ITL (ms)" fill="#6366f1" radius={[2, 2, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <ChartEmptyState />
            )}
          </div>
        </div>

        <div className="panel-inset rounded p-3 min-w-0">
          <div className="text-[11px] font-mono text-[var(--ink-secondary)] mb-2">
            Output Throughput (tok/s)
          </div>
          <div className="h-56 w-full">
            {hasServingThroughput ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={BAR_CHART_MARGIN}>
                  <CartesianGrid stroke="var(--border-hairline)" strokeDasharray="3 3" />
                  <XAxis
                    dataKey="label"
                    tick={{ fontSize: 10, fill: 'var(--ink-secondary)' }}
                    tickFormatter={truncateChartLabel}
                  />
                  <YAxis tick={{ fontSize: 10, fill: 'var(--ink-secondary)' }} />
                  <Tooltip content={<ChartTooltip />} cursor={CHART_CURSOR} />
                  <Bar
                    dataKey="tokPerSec"
                    name="Output tok/s"
                    fill="#10b981"
                    radius={[2, 2, 0, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <ChartEmptyState />
            )}
          </div>
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-xs border-collapse">
          <thead>
            <tr className="border-b border-[var(--border-hairline)] text-[10px] font-mono uppercase text-[var(--ink-secondary)]">
              <th className="text-left py-2 px-2">Campaign</th>
              <th className="text-right py-2 px-2">Batch</th>
              <th className="text-right py-2 px-2">TTFT p50</th>
              <th className="text-right py-2 px-2">TPOT/ITL p50</th>
              <th className="text-right py-2 px-2">Out tok/s</th>
              <th className="text-right py-2 px-2">Repeatability</th>
            </tr>
          </thead>
          <tbody>
            {chartData.map((row, i) => {
              const tpotItlText =
                row.tpotMs !== null && row.itlMs !== null
                  ? `${row.tpotMs.toFixed(1)} / ${row.itlMs.toFixed(1)} ms`
                  : row.tpotMs !== null
                    ? `${row.tpotMs.toFixed(1)} ms`
                    : row.itlMs !== null
                      ? `${row.itlMs.toFixed(1)} ms`
                      : '—';
              return (
                <tr
                  key={`${row.benchmarkType}-${row.label}-${i}`}
                  className="border-b border-[var(--border-hairline)]/60 font-mono"
                >
                  <td className="py-1.5 px-2">
                    <span>{row.campaign}</span>
                    {showModel && row.model && (
                      <span className="ml-1.5 text-[10px] text-[var(--ink-secondary)]">
                        · {row.model}
                      </span>
                    )}
                  </td>
                  <td className="py-1.5 px-2 text-right">{String(row.batch)}</td>
                  <td className="py-1.5 px-2 text-right">
                    {row.ttftMs !== null ? `${row.ttftMs.toFixed(1)} ms` : '—'}
                  </td>
                  <td className="py-1.5 px-2 text-right">{tpotItlText}</td>
                  <td className="py-1.5 px-2 text-right">
                    {row.tokPerSec !== null ? row.tokPerSec.toFixed(1) : '—'}
                  </td>
                  <td className="py-1.5 px-2 text-right">
                    <CvTierBadge cv={row.cv} threshold={maxCvPercentThreshold} />
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function ThroughputSection({
  records,
  maxCvPercentThreshold,
}: {
  records: SummaryRecord[];
  maxCvPercentThreshold: number;
}) {
  const distinctModels = new Set(
    records
      .map((r) => r.model_short ?? r.model_name ?? r.model ?? '')
      .filter(Boolean),
  );
  const showModel = distinctModels.size > 1;

  const rawRows = records.map((r, idx) => {
    const { label, tableLabel, isMm } = formatThroughputGeometry(r, idx, showModel);
    return {
      label,
      tableLabel,
      isMm,
      outTokPerSec: pickThroughputTokPerSec(r, false),
      totalTokPerSec: pickTotalTokensPerSec(r),
      reqPerSec: pickRequestThroughput(r),
      cv: pickCv(r),
      benchmarkType: r.benchmark_type ?? 'throughput',
    };
  });
  const chartData = ensureUniqueLabels(rawRows);
  const hasOutTok = chartData.some((d) => d.outTokPerSec !== null);
  const hasTotalTok = chartData.some((d) => d.totalTokPerSec !== null);
  const hasReqPerSec = chartData.some((d) => d.reqPerSec !== null);
  const hasSecondaryThroughput = hasTotalTok || hasReqPerSec;

  return (
    <div className="panel-surface rounded-md p-4 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] pb-2.5">
        <div className="flex items-center gap-2 min-w-0">
          <Zap className="w-4 h-4 text-[var(--accent)] shrink-0" />
          <h3 className="text-xs font-semibold uppercase tracking-wider min-w-0">
            Offline Throughput Across Prompt/Output Geometries
          </h3>
        </div>
        <CvLegend />
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        <div className="panel-inset rounded p-3 min-w-0">
          <div className="text-[11px] font-mono text-[var(--ink-secondary)] mb-2">
            Output Throughput (tok/s)
          </div>
          <div className="h-56 w-full">
            {hasOutTok ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={BAR_CHART_MARGIN}>
                  <CartesianGrid stroke="var(--border-hairline)" strokeDasharray="3 3" />
                  <XAxis
                    dataKey="label"
                    tick={{ fontSize: 10, fill: 'var(--ink-secondary)' }}
                    tickFormatter={truncateChartLabel}
                  />
                  <YAxis tick={{ fontSize: 10, fill: 'var(--ink-secondary)' }} />
                  <Tooltip content={<ChartTooltip />} cursor={CHART_CURSOR} />
                  <Bar
                    dataKey="outTokPerSec"
                    name="Output tok/s"
                    fill="#10b981"
                    radius={[2, 2, 0, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <ChartEmptyState />
            )}
          </div>
        </div>

        <div className="panel-inset rounded p-3 min-w-0">
          <div className="text-[11px] font-mono text-[var(--ink-secondary)] mb-2">
            {hasTotalTok ? 'Total Throughput (tok/s)' : 'Request Throughput (req/s)'}
          </div>
          <div className="h-56 w-full">
            {hasSecondaryThroughput ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={BAR_CHART_MARGIN}>
                  <CartesianGrid stroke="var(--border-hairline)" strokeDasharray="3 3" />
                  <XAxis
                    dataKey="label"
                    tick={{ fontSize: 10, fill: 'var(--ink-secondary)' }}
                    tickFormatter={truncateChartLabel}
                  />
                  <YAxis tick={{ fontSize: 10, fill: 'var(--ink-secondary)' }} />
                  <Tooltip content={<ChartTooltip />} cursor={CHART_CURSOR} />
                  {hasTotalTok ? (
                    <Bar
                      dataKey="totalTokPerSec"
                      name="Total tok/s"
                      fill="#14b8a6"
                      radius={[2, 2, 0, 0]}
                    />
                  ) : (
                    <Bar
                      dataKey="reqPerSec"
                      name="Requests / s"
                      fill="var(--cli-flag)"
                      radius={[2, 2, 0, 0]}
                    />
                  )}
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <ChartEmptyState />
            )}
          </div>
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-xs border-collapse">
          <thead>
            <tr className="border-b border-[var(--border-hairline)] text-[10px] font-mono uppercase text-[var(--ink-secondary)]">
              <th className="text-left py-2 px-2">Geometry / Campaign</th>
              <th className="text-left py-2 px-2">Modality</th>
              <th className="text-right py-2 px-2 whitespace-nowrap">Out tok/s</th>
              <th className="text-right py-2 px-2 whitespace-nowrap">Total tok/s</th>
              <th className="text-right py-2 px-2 whitespace-nowrap">Req/s</th>
              <th className="text-right py-2 px-2 whitespace-nowrap">Repeatability</th>
            </tr>
          </thead>
          <tbody>
            {chartData.map((row, i) => (
              <tr
                key={`${row.benchmarkType}-${row.label}-${i}`}
                className="border-b border-[var(--border-hairline)]/60 font-mono"
              >
                <td className="py-1.5 px-2">{row.tableLabel}</td>
                <td className="py-1.5 px-2">{row.isMm ? 'MM' : 'Text'}</td>
                <td className="py-1.5 px-2 text-right">
                  {row.outTokPerSec !== null ? row.outTokPerSec.toFixed(1) : '—'}
                </td>
                <td className="py-1.5 px-2 text-right">
                  {row.totalTokPerSec !== null ? row.totalTokPerSec.toFixed(1) : '—'}
                </td>
                <td className="py-1.5 px-2 text-right">
                  {row.reqPerSec !== null ? row.reqPerSec.toFixed(2) : '—'}
                </td>
                <td className="py-1.5 px-2 text-right">
                  <CvTierBadge cv={row.cv} threshold={maxCvPercentThreshold} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function StressSection({ records }: { records: SummaryRecord[] }) {
  return (
    <div className="space-y-4">
      {records.map((stress, idx) => {
        const badge = stressCertBadge(stress);
        const isMm = isMultimodalRecord(stress);
        const mapPoint = (
          pt: NonNullable<SummaryRecord['sweep_points']>[number],
          isCert: boolean,
        ) => {
          const sloAtt = finiteOrNull(pt.slo_attainment);
          const flags = Array.isArray(pt.flags)
            ? pt.flags.filter(
                (f): f is string => typeof f === 'string' && f.trim().length > 0,
              )
            : [];
          return {
            arrivalQps:
              finiteOrNull(pt.arrival_qps) ?? finiteOrNull(pt.request_rate_qps),
            achievedQps: finiteOrNull(pt.achieved_qps),
            p99TtftMs: finiteOrNull(pt.p99_ttft_ms),
            p99ItlMs:
              finiteOrNull(pt.itl_gated_ms) ??
              finiteOrNull(pt.p99_itl_server_ms) ??
              finiteOrNull(pt.p99_itl_per_token_ms) ??
              finiteOrNull(pt.p99_itl_ms) ??
              finiteOrNull(pt.p99_tpot_ms),
            itlBucket:
              typeof pt.p99_itl_server_bucket === 'string' &&
              pt.p99_itl_server_bucket.trim()
                ? pt.p99_itl_server_bucket.trim()
                : null,
            itlSource: pt.itl_slo_source ?? null,
            sloPct: sloAtt !== null ? sloAtt * 100 : null,
            verdict: pt.verdict ?? (pt.passed ? 'pass' : 'fail'),
            clientBound: Boolean(pt.client_bound),
            isCert,
            flags,
          };
        };
        const sweep = (stress.sweep_points ?? []).map((pt) => mapPoint(pt, false));
        const certPoints = (stress.certification_points ?? []).map((pt) =>
          mapPoint(pt, true),
        );
        const tablePoints = [...sweep, ...certPoints];
        // Merge certification probes into separate series keys so a re-probe at
        // an existing sweep QPS (e.g. 4.44) never distorts the sweep line.
        type StressChartRow = {
          arrivalQps: number | null;
          achievedQps: number | null;
          p99TtftMs: number | null;
          p99ItlMs: number | null;
          sloPct: number | null;
          certAchievedQps: number | null;
          certP99TtftMs: number | null;
          certP99ItlMs: number | null;
          certSloPct: number | null;
        };
        const rawChartData: StressChartRow[] = sweep.map((pt) => ({
          arrivalQps: pt.arrivalQps,
          achievedQps: pt.achievedQps,
          p99TtftMs: pt.p99TtftMs,
          p99ItlMs: pt.p99ItlMs,
          sloPct: pt.sloPct,
          certAchievedQps: null,
          certP99TtftMs: null,
          certP99ItlMs: null,
          certSloPct: null,
        }));
        for (const cp of certPoints) {
          const existing =
            cp.arrivalQps !== null
              ? rawChartData.find(
                  (row) =>
                    row.arrivalQps === cp.arrivalQps &&
                    row.certP99TtftMs === null &&
                    row.certAchievedQps === null,
                )
              : undefined;
          if (existing) {
            existing.certAchievedQps = cp.achievedQps;
            existing.certP99TtftMs = cp.p99TtftMs;
            existing.certP99ItlMs = cp.p99ItlMs;
            existing.certSloPct = cp.sloPct;
          } else {
            rawChartData.push({
              arrivalQps: cp.arrivalQps,
              achievedQps: null,
              p99TtftMs: null,
              p99ItlMs: null,
              sloPct: null,
              certAchievedQps: cp.achievedQps,
              certP99TtftMs: cp.p99TtftMs,
              certP99ItlMs: cp.p99ItlMs,
              certSloPct: cp.sloPct,
            });
          }
        }
        const chartData = rawChartData
          .filter(
            (row): row is StressChartRow & { arrivalQps: number } =>
              row.arrivalQps !== null,
          )
          .sort((a, b) => a.arrivalQps - b.arrivalQps);
        const hasStressLatency = chartData.some(
          (d) =>
            d.p99TtftMs !== null ||
            d.p99ItlMs !== null ||
            d.certP99TtftMs !== null ||
            d.certP99ItlMs !== null,
        );
        const hasStressQpsSlo = chartData.some(
          (d) =>
            d.achievedQps !== null ||
            d.sloPct !== null ||
            d.certAchievedQps !== null ||
            d.certSloPct !== null,
        );
        const resPct = finiteOrNull(stress.certification?.resolution_pct);
        const ttftSlo = stress.ttft_threshold_ms ?? 5000;
        const itlSlo = stress.itl_threshold_ms ?? 200;
        const pairs = (stress.brackets?.brackets ?? [])
          .map((b) => `[${b.pass}, ${b.fail}]`)
          .join(', ');
        const certNote = stress.certification?.note || stress.certification?.reason;

        return (
          <div key={`stress-${idx}`} className="panel-surface rounded-md p-4 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] pb-2.5">
              <div className="flex items-center gap-2 min-w-0">
                <Activity className="w-4 h-4 text-[var(--accent)] shrink-0" />
                <h3 className="text-xs font-semibold uppercase tracking-wider min-w-0">
                  Stress QPS Sweep · {stress.campaign || 'default'}{' '}
                  {isMm ? '(Multimodal)' : '(Text)'}
                </h3>
              </div>

              <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono">
                <span className="text-[var(--ink-secondary)]">
                  Max Sustainable:{' '}
                  <strong className="text-[var(--ink-primary)]">
                    {typeof stress.max_sustainable_qps === 'number'
                      ? `${stress.max_sustainable_qps.toFixed(2)} req/s${
                          resPct !== null ? ` (±${resPct.toFixed(1)}%)` : ''
                        }`
                      : '—'}
                  </strong>
                </span>
                <span
                  className={`inline-flex items-center gap-1 px-2 py-0.5 rounded font-semibold border ${
                    badge.tone === 'emerald'
                      ? 'bg-[var(--emerald-soft)] text-[var(--emerald)] border-[var(--emerald)]/30'
                      : badge.tone === 'crimson'
                        ? 'bg-[var(--crimson-soft)] text-[var(--crimson)] border-[var(--crimson)]/30'
                        : badge.tone === 'rose'
                          ? 'bg-[var(--rose-soft)] text-[var(--rose)] border-[var(--rose)]/30'
                          : 'bg-[var(--amber-soft)] text-[var(--amber)] border-[var(--amber)]/30'
                  }`}
                >
                  {badge.tone === 'emerald' ? (
                    <CheckCircle2 className="w-3 h-3" />
                  ) : badge.tone === 'rose' || badge.tone === 'crimson' ? (
                    <ShieldAlert className="w-3 h-3" />
                  ) : (
                    <AlertTriangle className="w-3 h-3" />
                  )}
                  <span>{badge.label}</span>
                </span>
              </div>
            </div>

            <div className="flex flex-wrap gap-3 text-[11px] font-mono text-[var(--ink-secondary)]">
              <span>SLO P99 TTFT ≤ {ttftSlo} ms</span>
              <span>·</span>
              <span>SLO P99 ITL ≤ {itlSlo} ms</span>
              {pairs && (
                <>
                  <span>·</span>
                  <span>
                    Brackets: {pairs}
                    {stress.brackets?.consistent === false ? ' (inconsistent)' : ''}
                  </span>
                </>
              )}
              {typeof stress.little_law_n_users === 'number' && stress.little_law_n_users > 0 && (
                <>
                  <span>·</span>
                  <span>~{stress.little_law_n_users.toFixed(0)} concurrent users</span>
                </>
              )}
              {stress.itl_slo_source && (
                <>
                  <span>·</span>
                  <span>ITL source: {stress.itl_slo_source}</span>
                </>
              )}
            </div>

            {certNote && (
              <div className="text-[11px] font-mono text-[var(--ink-secondary)]">
                Certification: {certNote}
              </div>
            )}

            {chartData.length > 0 && (
              <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
                <div className="panel-inset rounded p-3 min-w-0">
                  <div className="text-[11px] font-mono text-[var(--ink-secondary)] mb-2">
                    P99 TTFT &amp; P99 ITL vs Arrival Rate (req/s)
                  </div>
                  <div className="h-56 w-full">
                    {hasStressLatency ? (
                      <ResponsiveContainer width="100%" height="100%">
                        <ComposedChart data={chartData}>
                          <CartesianGrid stroke="var(--border-hairline)" strokeDasharray="3 3" />
                          <XAxis
                            dataKey="arrivalQps"
                            type="number"
                            domain={['dataMin', 'dataMax']}
                            tick={{ fontSize: 10, fill: 'var(--ink-secondary)' }}
                          />
                          <YAxis tick={{ fontSize: 10, fill: 'var(--ink-secondary)' }} />
                          <Tooltip content={<ChartTooltip />} cursor={CHART_CURSOR} />
                          <Legend wrapperStyle={{ fontSize: 10 }} />
                          <ReferenceLine
                            y={ttftSlo}
                            stroke="var(--rose)"
                            strokeDasharray="4 4"
                            ifOverflow="extendDomain"
                            label={{
                              value: `SLO ${ttftSlo}ms`,
                              position: 'insideTopRight',
                              fill: 'var(--rose)',
                              fontSize: 10,
                            }}
                          />
                          <Line
                            type="monotone"
                            dataKey="p99TtftMs"
                            name="P99 TTFT (ms)"
                            stroke="#14b8a6"
                            strokeWidth={2}
                            dot={{ r: 3 }}
                            connectNulls={certPoints.length > 0}
                          />
                          <Line
                            type="monotone"
                            dataKey="p99ItlMs"
                            name="P99 ITL (ms)"
                            stroke="#f59e0b"
                            strokeWidth={2}
                            dot={{ r: 3 }}
                            connectNulls={certPoints.length > 0}
                          />
                          {certPoints.length > 0 && (
                            <Scatter
                              dataKey="certP99TtftMs"
                              name="Cert P99 TTFT (ms)"
                              fill="var(--accent-hover)"
                              shape="diamond"
                            />
                          )}
                          {certPoints.length > 0 && (
                            <Scatter
                              dataKey="certP99ItlMs"
                              name="Cert P99 ITL (ms)"
                              fill="var(--amber)"
                              shape="diamond"
                            />
                          )}
                        </ComposedChart>
                      </ResponsiveContainer>
                    ) : (
                      <ChartEmptyState />
                    )}
                  </div>
                </div>

                <div className="panel-inset rounded p-3 min-w-0">
                  <div className="text-[11px] font-mono text-[var(--ink-secondary)] mb-2">
                    Achieved QPS &amp; %SLO Attainment
                  </div>
                  <div className="h-56 w-full">
                    {hasStressQpsSlo ? (
                      <ResponsiveContainer width="100%" height="100%">
                        <ComposedChart data={chartData}>
                          <CartesianGrid stroke="var(--border-hairline)" strokeDasharray="3 3" />
                          <XAxis
                            dataKey="arrivalQps"
                            type="number"
                            domain={['dataMin', 'dataMax']}
                            tick={{ fontSize: 10, fill: 'var(--ink-secondary)' }}
                          />
                          <YAxis yAxisId="left" tick={{ fontSize: 10, fill: 'var(--ink-secondary)' }} />
                          <YAxis
                            yAxisId="right"
                            orientation="right"
                            domain={[0, 100]}
                            tick={{ fontSize: 10, fill: 'var(--ink-secondary)' }}
                            tickFormatter={(v: number) => `${v}%`}
                          />
                          <Tooltip content={<ChartTooltip />} cursor={CHART_CURSOR} />
                          <Legend wrapperStyle={{ fontSize: 10 }} />
                          <Bar
                            yAxisId="left"
                            dataKey="achievedQps"
                            name="Achieved QPS"
                            fill="#14b8a6"
                            radius={[2, 2, 0, 0]}
                          />
                          <Line
                            yAxisId="right"
                            type="monotone"
                            dataKey="sloPct"
                            name="SLO %"
                            stroke="#10b981"
                            strokeWidth={2}
                            dot={{ r: 3 }}
                            connectNulls={certPoints.length > 0}
                          />
                          {certPoints.length > 0 && (
                            <Scatter
                              yAxisId="left"
                              dataKey="certAchievedQps"
                              name="Cert Achieved QPS"
                              fill="var(--accent-hover)"
                              shape="diamond"
                            />
                          )}
                          {certPoints.length > 0 && (
                            <Scatter
                              yAxisId="right"
                              dataKey="certSloPct"
                              name="Cert SLO %"
                              fill="var(--emerald)"
                              shape="diamond"
                            />
                          )}
                        </ComposedChart>
                      </ResponsiveContainer>
                    ) : (
                      <ChartEmptyState />
                    )}
                  </div>
                </div>
              </div>
            )}

            {tablePoints.length > 0 && (
              <div className="overflow-x-auto">
                <table className="w-full text-xs border-collapse font-mono">
                  <thead>
                    <tr className="border-b border-[var(--border-hairline)] text-[10px] uppercase text-[var(--ink-secondary)]">
                      <th className="text-right py-1.5 px-2">Arrival QPS</th>
                      <th className="text-right py-1.5 px-2">Achieved QPS</th>
                      <th className="text-right py-1.5 px-2">P99 TTFT</th>
                      <th className="text-right py-1.5 px-2">P99 ITL</th>
                      <th className="text-left py-1.5 px-2">ITL Source</th>
                      <th className="text-right py-1.5 px-2">%SLO</th>
                      <th className="text-right py-1.5 px-2">Verdict</th>
                    </tr>
                  </thead>
                  <tbody>
                    {tablePoints.map((pt, pIdx) => (
                      <tr
                        key={`${pt.isCert ? 'cert' : 'sw'}-${pt.arrivalQps}-${pIdx}`}
                        className="border-b border-[var(--border-hairline)]/60"
                      >
                        <td className="py-1.5 px-2 text-right">
                          {pt.arrivalQps !== null ? pt.arrivalQps.toFixed(2) : '—'}
                        </td>
                        <td className="py-1.5 px-2 text-right">
                          {pt.achievedQps !== null ? pt.achievedQps.toFixed(2) : '—'}
                        </td>
                        <td className="py-1.5 px-2 text-right">
                          {pt.p99TtftMs !== null ? `${pt.p99TtftMs.toFixed(0)} ms` : '—'}
                        </td>
                        <td className="py-1.5 px-2 text-right">
                          {pt.itlSource === 'server' && pt.itlBucket
                            ? pt.itlBucket
                            : pt.p99ItlMs !== null
                              ? `${pt.p99ItlMs.toFixed(1)} ms`
                              : '-'}
                        </td>
                        <td className="py-1.5 px-2 text-left text-[10px] text-[var(--ink-secondary)]">
                          {pt.itlSource ?? '—'}
                        </td>
                        <td className="py-1.5 px-2 text-right">
                          {pt.sloPct !== null ? `${pt.sloPct.toFixed(0)}%` : '—'}
                        </td>
                        <td className="py-1.5 px-2 text-right">
                          <div className="inline-flex flex-wrap items-center justify-end gap-1.5">
                            {pt.isCert && (
                              <span className="px-1.5 py-0.5 rounded text-[10px] bg-[var(--accent)]/15 text-[var(--accent)]">
                                CERT
                              </span>
                            )}
                            <span
                              className={`px-1.5 py-0.5 rounded text-[10px] ${
                                pt.verdict === 'pass'
                                  ? 'bg-[var(--emerald-soft)] text-[var(--emerald)]'
                                  : pt.verdict === 'inconclusive'
                                    ? 'bg-[var(--amber-soft)] text-[var(--amber)]'
                                    : 'bg-[var(--rose-soft)] text-[var(--rose)]'
                              }`}
                            >
                              {pt.verdict.toUpperCase()}
                            </span>
                            {pt.clientBound && (
                              <span className="px-1.5 py-0.5 rounded text-[10px] bg-[var(--amber-soft)] text-[var(--amber)]">
                                CLIENT_BOUND
                              </span>
                            )}
                            {pt.flags.length > 0 && (
                              <span className="text-[10px] text-[var(--ink-muted)]">
                                {pt.flags.join('; ')}
                              </span>
                            )}
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}

export function PerfCharts({ records, maxCvPercentThreshold = 5 }: PerfChartsProps) {
  const servingTextRecords: SummaryRecord[] = [];
  const servingMmRecords: SummaryRecord[] = [];
  const throughputRecords: SummaryRecord[] = [];
  const stressRecords: SummaryRecord[] = [];

  for (const r of records) {
    const bucket = classifyPerfRecord(r);
    if (bucket === 'serving_text') servingTextRecords.push(r);
    else if (bucket === 'serving_mm') servingMmRecords.push(r);
    else if (bucket === 'throughput') throughputRecords.push(r);
    else if (bucket === 'stress') stressRecords.push(r);
  }

  const tabs: Array<{
    id: PerfBucket;
    label: string;
    count: number;
    icon: typeof Gauge;
  }> = [
    {
      id: 'serving_text' as const,
      label: 'Serving · Text',
      count: servingTextRecords.length,
      icon: Gauge,
    },
    {
      id: 'serving_mm' as const,
      label: 'Serving · Multimodal',
      count: servingMmRecords.length,
      icon: Gauge,
    },
    {
      id: 'throughput' as const,
      label: 'Offline Throughput',
      count: throughputRecords.length,
      icon: Zap,
    },
    {
      id: 'stress' as const,
      label: 'Stress Sweeps',
      count: stressRecords.length,
      icon: Activity,
    },
  ].filter((t) => t.count > 0);

  const [selectedTab, setSelectedTab] = useState<PerfBucket | null>(null);
  const isSelectedValid =
    selectedTab !== null && tabs.some((t) => t.id === selectedTab);

  useEffect(() => {
    if (selectedTab !== null && !isSelectedValid) {
      setSelectedTab(null);
    }
  }, [selectedTab, isSelectedValid]);

  if (tabs.length === 0) {
    return null;
  }

  const activeTab: PerfBucket = isSelectedValid
    ? (selectedTab as PerfBucket)
    : tabs[0].id;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div
          role="tablist"
          aria-label="Performance benchmark categories"
          className="inline-flex flex-wrap items-center gap-1 p-1 rounded-md panel-inset border border-[var(--border-hairline)]"
        >
          {tabs.map((tab) => {
            const Icon = tab.icon;
            const isActive = tab.id === activeTab;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={isActive}
                onClick={() => setSelectedTab(tab.id)}
                className={`px-3 py-1.5 rounded text-xs font-medium inline-flex items-center gap-1.5 whitespace-nowrap transition-colors cursor-pointer ${
                  isActive
                    ? 'bg-[var(--accent-soft)] text-[var(--accent)] border border-[var(--accent)]/40'
                    : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] hover:bg-[var(--bg-elevated)] border border-transparent'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{tab.label}</span>
                <span className="px-1.5 py-0.5 rounded text-[10px] font-mono bg-[var(--bg-surface)] text-[var(--ink-primary)] border border-[var(--border-hairline)]">
                  {tab.count}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {activeTab === 'serving_text' && (
        <ServingSection
          records={servingTextRecords}
          modality="text"
          maxCvPercentThreshold={maxCvPercentThreshold}
        />
      )}

      {activeTab === 'serving_mm' && (
        <ServingSection
          records={servingMmRecords}
          modality="multimodal"
          maxCvPercentThreshold={maxCvPercentThreshold}
        />
      )}

      {activeTab === 'throughput' && (
        <ThroughputSection
          records={throughputRecords}
          maxCvPercentThreshold={maxCvPercentThreshold}
        />
      )}

      {activeTab === 'stress' && <StressSection records={stressRecords} />}
    </div>
  );
}
