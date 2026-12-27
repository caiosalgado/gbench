import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertOctagon,
  AlertTriangle,
  ArrowDownToLine,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Info,
  Search,
  Server,
  Terminal,
  Trash2,
} from 'lucide-react';
import { fetchRunDetail, streamJobLogs } from '../api/client';
import type { JobSummary, RunDetail, SummaryRecord } from '../types/gbench';
import { formatEvalScore } from '../utils/scoreFormat';
import {
  parseTelemetryLines,
  type TelemetryLevel,
} from '../utils/telemetryParser';

interface LogViewerProps {
  job: JobSummary | null;
  onOpenRun?: (runId: string) => void;
}

type ViewerMode = 'telemetry' | 'raw';

const MAX_LOG_LINES = 5000;
const EMPTY_LINES: string[] = [];
const LOG_PREFIX_RE = /^\[([A-Za-z0-9._-]+)\]\s/;

function formatMetric(value: number | null, decimals = 1): string {
  if (value === null || !Number.isFinite(value)) return '—';
  return value.toFixed(decimals);
}

function formatIntegerMetric(value: number | null): string {
  if (value === null || !Number.isFinite(value)) return '—';
  return String(Math.round(value));
}

type PartialPartKind =
  | 'serving'
  | 'throughput'
  | 'stress'
  | 'specdec'
  | 'eval'
  | 'golden'
  | 'quality';

const SERVING_PART_TYPES = new Set(['serving', 'serving_multimodal']);
const THROUGHPUT_PART_TYPES = new Set(['throughput', 'throughput_multimodal']);
const STRESS_PART_TYPES = new Set(['stress_test', 'stress_test_multimodal']);

function pickNumeric(rec: SummaryRecord, keys: string[]): number | null {
  for (const key of keys) {
    const val = rec[key];
    if (typeof val === 'number' && Number.isFinite(val)) {
      return val;
    }
  }
  return null;
}

function pickPerfThroughput(rec: SummaryRecord, isServing: boolean): number | null {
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
  return pickNumeric(rec, keys);
}

function pickPerfReqPerSec(rec: SummaryRecord): number | null {
  return pickNumeric(rec, [
    'request_throughput_mean',
    'request_throughput',
    'requests_per_second_mean',
    'requests_per_second',
  ]);
}

function pickPerfCv(rec: SummaryRecord): number | null {
  const keys: string[] = [];
  if (typeof rec.repeatability_metric === 'string' && rec.repeatability_metric.trim()) {
    keys.push(`${rec.repeatability_metric.trim()}_cv_percent`);
  }
  keys.push(
    'output_tokens_per_second_cv_percent',
    'output_throughput_cv_percent',
    'request_throughput_cv_percent',
    'p99_ttft_run_to_run_cv_percent',
    'mean_tpot_ms_cv_percent',
    'tpot_cv_percent',
    'ttft_cv_percent',
  );
  return pickNumeric(rec, keys);
}

function getStressCertStatus(rec: SummaryRecord): {
  label: string;
  tone: 'emerald' | 'amber' | 'rose';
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

  if (isLowerBound) return { label: 'CERTIFIED LOWER BOUND', tone: 'emerald' };
  if (isCertified) return { label: 'CERTIFIED', tone: 'emerald' };
  if (outcome === 'censored') return { label: 'CENSORED', tone: 'amber' };
  if (outcome === 'refuted') return { label: 'REFUTED', tone: 'rose' };
  if (rec.no_rate_reason && String(rec.no_rate_reason).toLowerCase().includes('client')) {
    return { label: 'CLIENT_BOUND', tone: 'amber' };
  }
  return { label: 'UNCERTIFIED', tone: 'amber' };
}

function classifyPartialRecord(rec: SummaryRecord): PartialPartKind | null {
  const bt = rec.benchmark_type ?? '';
  if (SERVING_PART_TYPES.has(bt)) return 'serving';
  if (THROUGHPUT_PART_TYPES.has(bt)) return 'throughput';
  if (STRESS_PART_TYPES.has(bt)) return 'stress';
  if (bt === 'specdec') return 'specdec';
  if (bt === 'eval' || (typeof rec.eval_name === 'string' && rec.eval_name.trim().length > 0)) {
    return 'eval';
  }
  if (
    bt === 'golden' ||
    typeof rec.passed_cases === 'number' ||
    Array.isArray(rec.task_results)
  ) {
    return 'golden';
  }
  if (bt === 'quality' || typeof rec.passed_scenarios === 'number') {
    return 'quality';
  }
  if (bt) return null;
  if (
    rec.stress_test === true ||
    Array.isArray(rec.sweep_points) ||
    typeof rec.max_sustainable_qps === 'number'
  ) {
    return 'stress';
  }
  if (
    pickNumeric(rec, [
      'ttft_p50_ms',
      'median_ttft_ms',
      'output_throughput_mean',
      'output_throughput',
    ]) !== null
  ) {
    return 'serving';
  }
  if (
    pickNumeric(rec, [
      'output_tokens_per_second_mean',
      'output_tokens_per_second',
    ]) !== null
  ) {
    return 'throughput';
  }
  if (rec.accuracy !== undefined) return 'eval';
  return null;
}

// Model plus full configuration: the same record can sit in results and in summary.failures.
function specdecIdentity(rec: SummaryRecord): string {
  return JSON.stringify([
    rec.model_name ?? rec.model_short ?? rec.model,
    rec.format,
    rec.specdec_config,
  ]);
}

function SpecDecPartCard({ rec }: { rec: SummaryRecord }) {
  const cfg = rec.specdec_config;
  const status = String(rec.status ?? '').toLowerCase();
  // A failed Golden verification keeps valid metrics, so failure never hides them.
  const failed =
    rec.failed === true || ['error', 'failed', 'timeout', 'skipped'].includes(status);
  const reason = rec.error || rec.skip_reason || rec.status_reason;
  const withheld = rec.accuracy_withheld_reason;
  const points = rec.runs?.length
    ? rec.runs
    : rec.overall || cfg
      ? [
          {
            draft_length: cfg?.draft_length,
            concurrency: cfg?.concurrency,
            overall: rec.overall,
            speedup: rec.speedup,
          },
        ]
      : [];
  const metric = (value: unknown, decimals: number, unit = '') => {
    const text = formatMetric(typeof value === 'number' ? value : null, decimals);
    if (text !== '—') return `${text}${unit}`;
    return withheld ? 'withheld' : text;
  };

  return (
    <div className="panel-elevated rounded-md px-2.5 py-2 space-y-1 text-[11px] font-mono">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="font-semibold text-[var(--ink-primary)] break-all">
          SpecDec · {cfg ? (cfg.algorithm ?? 'baseline') : '—'} ·{' '}
          {rec.model_short ?? rec.model_name ?? rec.model ?? '—'}
        </span>
        {failed && (
          <span className="px-1.5 py-0.5 rounded text-[10px] bg-[var(--rose-soft)] text-[var(--rose)]">
            {status === 'skipped' ? 'skipped' : 'failed'}
          </span>
        )}
      </div>
      {points.map((point, idx) => (
        <div
          key={idx}
          className="flex flex-wrap justify-between gap-x-3 tabular-nums text-[var(--ink-secondary)]"
        >
          <span>
            draft_len={point.draft_length ?? '—'} · concurrency={point.concurrency ?? '—'}
          </span>
          <span className="flex flex-wrap gap-x-3">
            <span className="font-semibold text-[var(--ink-primary)]">
              {metric(point.overall?.output_tok_s, 1, ' tok/s')}
            </span>
            <span>speedup {metric(point.speedup?.output_tok_s_speedup, 2, 'x')}</span>
            <span>tau {metric(point.overall?.mean_acceptance_length, 2)}</span>
          </span>
        </div>
      ))}
      {(failed || reason) && (
        <div className="text-[var(--rose)] break-words">
          {reason || 'No error message recorded'}
        </div>
      )}
      {withheld && (
        <div className="text-[var(--ink-secondary)] break-words">Withheld: {withheld}</div>
      )}
    </div>
  );
}

function MilestoneIcon({ level }: { level: TelemetryLevel }) {
  switch (level) {
    case 'success':
      return (
        <CheckCircle2 className="w-3.5 h-3.5 text-[var(--emerald)] shrink-0 mt-0.5" />
      );
    case 'warn':
      return (
        <AlertTriangle className="w-3.5 h-3.5 text-[var(--amber)] shrink-0 mt-0.5" />
      );
    case 'error':
      return (
        <AlertOctagon className="w-3.5 h-3.5 text-[var(--crimson)] shrink-0 mt-0.5" />
      );
    default:
      return (
        <Info className="w-3.5 h-3.5 text-[var(--ink-muted)] shrink-0 mt-0.5" />
      );
  }
}

export function LogViewer({ job, onOpenRun }: LogViewerProps) {
  const [viewMode, setViewMode] = useState<ViewerMode>('telemetry');
  const [lines, setLines] = useState<string[]>([]);
  const [filter, setFilter] = useState('');
  const [selectedPrefix, setSelectedPrefix] = useState<string | null>(null);
  const [autoScroll, setAutoScroll] = useState(true);
  const [streamState, setStreamState] = useState<
    'idle' | 'streaming' | 'eof' | 'error'
  >('idle');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [partialDetail, setPartialDetail] = useState<RunDetail | null>(null);
  const [expandedPartKey, setExpandedPartKey] = useState<string | null>(null);
  const preRef = useRef<HTMLPreElement | null>(null);
  const timelineRef = useRef<HTMLDivElement | null>(null);
  const pendingLinesRef = useRef<string[]>([]);
  const rafIdRef = useRef<number | null>(null);

  const jobId = job?.id ?? null;
  const runId = job?.run_id ?? null;
  const completedCount = job?.progress?.completed ?? 0;
  const jobStatus = job?.status ?? null;
  const isJobActive = jobStatus === 'queued' || jobStatus === 'running';
  const isActiveRef = useRef(isJobActive);

  useEffect(() => {
    isActiveRef.current = isJobActive;
  }, [isJobActive]);

  useEffect(() => {
    if (rafIdRef.current !== null) {
      cancelAnimationFrame(rafIdRef.current);
      rafIdRef.current = null;
    }
    pendingLinesRef.current = [];
    setSelectedPrefix(null);

    if (!jobId) {
      setLines([]);
      setStreamState('idle');
      setErrorMsg(null);
      return;
    }

    const controller = new AbortController();
    setLines([]);
    setStreamState('streaming');
    setErrorMsg(null);

    const cancelPendingFlush = () => {
      if (rafIdRef.current !== null) {
        cancelAnimationFrame(rafIdRef.current);
        rafIdRef.current = null;
      }
    };

    const flushPendingLines = () => {
      rafIdRef.current = null;
      if (controller.signal.aborted) {
        pendingLinesRef.current = [];
        return;
      }
      const batch = pendingLinesRef.current;
      if (batch.length === 0) return;
      pendingLinesRef.current = [];
      setLines((prev) => {
        if (batch.length >= MAX_LOG_LINES) {
          return batch.slice(batch.length - MAX_LOG_LINES);
        }
        const overflow = prev.length + batch.length - MAX_LOG_LINES;
        const keptPrev = overflow > 0 ? prev.slice(overflow) : prev;
        return [...keptPrev, ...batch];
      });
    };

    void streamJobLogs(
      jobId,
      {
        onLine: (line) => {
          if (controller.signal.aborted) return;
          pendingLinesRef.current.push(line);
          if (rafIdRef.current === null) {
            rafIdRef.current = requestAnimationFrame(flushPendingLines);
          }
        },
        onEnd: () => {
          if (controller.signal.aborted) return;
          cancelPendingFlush();
          flushPendingLines();
          setStreamState('eof');
        },
        onError: (err) => {
          if (controller.signal.aborted) return;
          cancelPendingFlush();
          flushPendingLines();
          setStreamState('error');
          setErrorMsg(err.message);
        },
        shouldReconnectOnEnd: () => isActiveRef.current,
      },
      controller.signal,
    );

    return () => {
      controller.abort();
      cancelPendingFlush();
      pendingLinesRef.current = [];
    };
  }, [jobId]);

  useEffect(() => {
    setExpandedPartKey(null);
    setPartialDetail(null);
  }, [runId]);

  useEffect(() => {
    if (!runId || viewMode !== 'telemetry') {
      return;
    }
    const controller = new AbortController();
    void fetchRunDetail(runId, { signal: controller.signal })
      .then((detail) => {
        if (!controller.signal.aborted) {
          setPartialDetail(detail);
        }
      })
      .catch(() => {
        // Ignore aborted fetches or transient 404 while run directory initializes
      });
    return () => {
      controller.abort();
    };
  }, [runId, completedCount, jobStatus, viewMode]);

  const partialParts = useMemo(() => {
    if (!partialDetail) return [];
    const results = Array.isArray(partialDetail.results) ? partialDetail.results : [];
    const summaryModels = Array.isArray(partialDetail.summary?.models)
      ? partialDetail.summary.models
      : [];
    const summaryFailures = Array.isArray(partialDetail.summary?.failures)
      ? partialDetail.summary.failures
      : [];
    // A SpecDec pillar that raised writes no result file; only summary.failures has it.
    const raw =
      results.length > 0
        ? [...results, ...summaryFailures.filter((r) => r.benchmark_type === 'specdec')]
        : [...summaryModels, ...summaryFailures];
    const seenSpecdec = new Set<string>();
    return raw
      .map((rec, idx) => {
        const kind = classifyPartialRecord(rec);
        if (!kind) return null;
        if (kind === 'specdec') {
          const identity = specdecIdentity(rec);
          if (seenSpecdec.has(identity)) return null;
          seenSpecdec.add(identity);
        }
        const idHint =
          rec.eval_name ??
          rec.campaign ??
          rec.batch_size ??
          rec.model_short ??
          idx;
        return {
          rec,
          kind,
          key: `${kind}-${idx}-${String(idHint)}`,
        };
      })
      .filter(
        (
          item,
        ): item is { rec: SummaryRecord; kind: PartialPartKind; key: string } =>
          item !== null,
      );
  }, [partialDetail]);

  const telemetry = useMemo(
    () => parseTelemetryLines(lines, job?.mode),
    [lines, job?.mode],
  );

  const prefixCounts = useMemo(() => {
    const counts = new Map<string, number>();
    for (const line of lines) {
      const match = LOG_PREFIX_RE.exec(line);
      if (match) {
        const prefix = match[1];
        counts.set(prefix, (counts.get(prefix) ?? 0) + 1);
      }
    }
    return counts;
  }, [lines]);

  const sortedPrefixes = useMemo(
    () => Array.from(prefixCounts.entries()).sort(([a], [b]) => a.localeCompare(b)),
    [prefixCounts],
  );

  const effectivePrefix =
    prefixCounts.size >= 2 && selectedPrefix !== null && prefixCounts.has(selectedPrefix)
      ? selectedPrefix
      : null;

  const filteredLines = useMemo(() => {
    if (viewMode !== 'raw') return EMPTY_LINES;
    const q = filter.trim().toLowerCase();
    if (!q && effectivePrefix === null) return lines;
    return lines.filter((line) => {
      if (effectivePrefix !== null) {
        const match = LOG_PREFIX_RE.exec(line);
        if (!match || match[1] !== effectivePrefix) return false;
      }
      if (q && !line.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [lines, filter, viewMode, effectivePrefix]);

  useEffect(() => {
    if (viewMode === 'raw' && autoScroll && preRef.current) {
      preRef.current.scrollTop = preRef.current.scrollHeight;
    }
  }, [filteredLines, autoScroll, viewMode]);

  useEffect(() => {
    if (viewMode === 'telemetry' && autoScroll && timelineRef.current) {
      timelineRef.current.scrollTop = timelineRef.current.scrollHeight;
    }
  }, [telemetry.milestones, autoScroll, viewMode]);

  const hasAnyMetric = useMemo(() => {
    const m = telemetry.metrics;
    return (
      m.outputTokPerSec !== null ||
      m.reqPerSec !== null ||
      m.concurrency !== null ||
      m.ttftMedianMs !== null ||
      m.ttftP99Ms !== null ||
      m.itlMedianMs !== null ||
      m.itlP99Ms !== null ||
      m.e2elMedianMs !== null ||
      m.e2elP99Ms !== null ||
      m.stressQps !== null
    );
  }, [telemetry.metrics]);

  const showMetricsGrid = job !== null && (job.mode === 'performance' || hasAnyMetric);

  const progress = job?.progress ?? null;
  const progressTone =
    job?.status === 'succeeded'
      ? 'gbench-progress gbench-progress-done'
      : job?.status === 'failed' || job?.status === 'harness_error'
        ? 'gbench-progress gbench-progress-error'
        : 'gbench-progress';

  const totalNum = progress?.total ?? null;
  const clampedCompleted =
    totalNum != null && totalNum > 0
      ? Math.max(0, Math.min(progress?.completed ?? 0, totalNum))
      : 0;
  const pct =
    totalNum != null && totalNum > 0
      ? Math.round((clampedCompleted / totalNum) * 100)
      : null;

  const activeDetail = telemetry.stage.detail ?? progress?.phase ?? null;

  return (
    <div className="panel-surface rounded-md flex flex-col h-[580px] min-w-0 overflow-hidden">
      {/* Header with Segmented Control */}
      <div className="px-3.5 py-2.5 border-b border-[var(--border-hairline)] flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          {viewMode === 'telemetry' ? (
            <Activity className="w-4 h-4 text-[var(--accent)] shrink-0" />
          ) : (
            <Terminal className="w-4 h-4 text-[var(--accent)] shrink-0" />
          )}
          <span className="text-xs font-semibold truncate">
            {job
              ? `${job.id}`
              : 'Select a job to inspect telemetry'}
          </span>
          {job && (
            <span
              className={`shrink-0 whitespace-nowrap px-1.5 py-0.5 rounded text-[10px] font-mono ${
                streamState === 'streaming'
                  ? 'bg-[var(--accent-soft)] text-[var(--accent)]'
                  : streamState === 'error'
                    ? 'bg-[var(--crimson-soft)] text-[var(--crimson)]'
                    : 'panel-elevated text-[var(--ink-secondary)]'
              }`}
            >
              {streamState.toUpperCase()}
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          <div
            className="panel-inset rounded p-0.5 inline-flex items-center gap-0.5 border border-[var(--border-hairline)]"
            role="tablist"
            aria-label="Log viewer mode"
          >
            <button
              type="button"
              role="tab"
              aria-selected={viewMode === 'telemetry'}
              onClick={() => setViewMode('telemetry')}
              className={`px-2.5 py-1 rounded text-[11px] font-medium transition-colors cursor-pointer ${
                viewMode === 'telemetry'
                  ? 'bg-[var(--bg-surface)] text-[var(--ink-primary)] border border-[var(--border-strong)] shadow-xs'
                  : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] border border-transparent'
              }`}
            >
              Live Telemetry
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={viewMode === 'raw'}
              onClick={() => setViewMode('raw')}
              className={`px-2.5 py-1 rounded text-[11px] font-medium inline-flex items-center gap-1.5 transition-colors cursor-pointer ${
                viewMode === 'raw'
                  ? 'bg-[var(--bg-surface)] text-[var(--ink-primary)] border border-[var(--border-strong)] shadow-xs'
                  : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] border border-transparent'
              }`}
            >
              <span>Raw Logs</span>
              <span className="px-1.5 py-0 rounded text-[10px] font-mono tabular-nums panel-elevated text-[var(--ink-secondary)]">
                {lines.length}
              </span>
              {telemetry.errorCount > 0 && (
                <span className="px-1.5 py-0 rounded text-[10px] font-mono tabular-nums bg-[var(--crimson-soft)] text-[var(--crimson)] border border-[var(--crimson)]/30">
                  {telemetry.errorCount} err
                </span>
              )}
            </button>
          </div>
        </div>
      </div>

      {/* SSE Stream Error Banner */}
      {errorMsg && (
        <div className="px-3.5 py-1.5 text-[11px] font-mono bg-[var(--crimson-soft)] text-[var(--crimson)] border-b border-[var(--crimson)]/30">
          {errorMsg}
        </div>
      )}

      {/* Body */}
      {viewMode === 'telemetry' ? (
        <div className="flex-1 overflow-y-auto p-3.5 space-y-3">
          {!job ? (
            <div className="h-full flex items-center justify-center text-center px-4">
              <p className="text-xs font-mono text-[var(--ink-secondary)]">
                Click any job in the queue table to attach the live redacted
                telemetry stream.
              </p>
            </div>
          ) : (
            <>
              {/* Active Stage & Progress Card */}
              <div className="panel-elevated rounded-md p-3 space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--ink-secondary)]">
                    Active Stage &amp; Progress
                  </span>
                  <div className="flex flex-wrap items-center gap-2 text-xs font-mono tabular-nums">
                    {progress ? (
                      <span className="font-semibold text-[var(--ink-primary)]">
                        {totalNum != null && totalNum > 0
                          ? `${progress.completed} / ${totalNum} ${progress.unit}`
                          : progress.completed > 0 || !progress.phase
                            ? `${progress.completed} ${progress.unit} done`
                            : progress.phase}
                      </span>
                    ) : (
                      <span className="text-[var(--ink-secondary)]">
                        {job.status.toUpperCase()}
                      </span>
                    )}
                    {pct !== null && (
                      <span className="px-1.5 py-0.5 rounded text-[10px] panel-inset text-[var(--ink-secondary)]">
                        {pct}%
                      </span>
                    )}
                    {job.run_id && onOpenRun && (
                      <button
                        type="button"
                        onClick={() => onOpenRun(job.run_id!)}
                        className="px-2 py-0.5 rounded text-[10px] font-mono font-semibold bg-[var(--accent-soft)] text-[var(--accent)] border border-[var(--accent)]/40 hover:bg-[var(--accent)] hover:text-[var(--accent-ink)] transition-colors cursor-pointer"
                      >
                        Inspect Full Results →
                      </button>
                    )}
                  </div>
                </div>

                {totalNum != null && totalNum > 0 && (
                  <progress
                    value={clampedCompleted}
                    max={totalNum}
                    className={progressTone}
                    aria-label={`Progress: ${progress?.completed ?? 0} of ${totalNum} ${progress?.unit ?? 'items'}`}
                  />
                )}

                {telemetry.stage.sampleProgress && (
                  <div className="space-y-1 pt-0.5">
                    <div className="flex items-center justify-between gap-2 text-[10px] font-mono tabular-nums text-[var(--ink-secondary)]">
                      <span className="truncate min-w-0">{telemetry.stage.sampleProgress.label}</span>
                      <span className="shrink-0">
                        {telemetry.stage.sampleProgress.completed} /{' '}
                        {telemetry.stage.sampleProgress.total}
                      </span>
                    </div>
                    <progress
                      value={Math.min(
                        telemetry.stage.sampleProgress.completed,
                        telemetry.stage.sampleProgress.total,
                      )}
                      max={telemetry.stage.sampleProgress.total}
                      className="gbench-progress"
                      aria-label={`${telemetry.stage.sampleProgress.label}: ${telemetry.stage.sampleProgress.completed} of ${telemetry.stage.sampleProgress.total}`}
                    />
                  </div>
                )}

                {/* Crisp Status Pills */}
                <div className="flex flex-wrap items-center gap-1.5">
                  {telemetry.stage.pillar && (
                    <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-[var(--accent-soft)] text-[var(--accent)] border border-[var(--accent)]/30">
                      Pillar: {telemetry.stage.pillar}
                    </span>
                  )}
                  {telemetry.stage.campaign && (
                    <span className="px-2 py-0.5 rounded text-[10px] font-mono panel-inset text-[var(--ink-primary)] border border-[var(--border-hairline)]">
                      Campaign: {telemetry.stage.campaign}
                    </span>
                  )}
                  {telemetry.stage.modality && (
                    <span className="px-2 py-0.5 rounded text-[10px] font-mono panel-inset text-[var(--ink-secondary)] border border-[var(--border-hairline)]">
                      {telemetry.stage.modality === 'mm' ? 'Multimodal' : 'Text'}
                    </span>
                  )}
                  {telemetry.stage.serverState === 'ready' && (
                    <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-[var(--emerald-soft)] text-[var(--emerald)] border border-[var(--emerald)]/30 inline-flex items-center gap-1">
                      <Server className="w-2.5 h-2.5" />
                      <span>Server Ready</span>
                    </span>
                  )}
                  {telemetry.stage.serverState === 'starting' && (
                    <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-[var(--amber-soft)] text-[var(--amber)] border border-[var(--amber)]/30 inline-flex items-center gap-1">
                      <Server className="w-2.5 h-2.5" />
                      <span>Starting vLLM</span>
                    </span>
                  )}
                  {activeDetail && (
                    <span
                      className="px-2 py-0.5 rounded text-[10px] font-mono panel-inset text-[var(--ink-primary)] border border-[var(--border-hairline)] truncate max-w-full"
                      title={activeDetail}
                    >
                      {activeDetail}
                    </span>
                  )}
                </div>

                {telemetry.completedSuites.length > 0 && (
                  <div className="pt-1 border-t border-[var(--border-hairline)] flex flex-wrap items-center gap-1">
                    <span className="text-[10px] font-mono text-[var(--ink-secondary)] mr-1">
                      Completed ({telemetry.completedSuites.length}):
                    </span>
                    {telemetry.completedSuites.slice(-6).map((suite) => (
                      <span
                        key={suite}
                        className="px-1.5 py-0.5 rounded text-[10px] font-mono bg-[var(--emerald-soft)] text-[var(--emerald)] border border-[var(--emerald)]/25"
                      >
                        {suite}
                      </span>
                    ))}
                    {telemetry.completedSuites.length > 6 && (
                      <span className="text-[10px] font-mono text-[var(--ink-muted)]">
                        +{telemetry.completedSuites.length - 6} more
                      </span>
                    )}
                  </div>
                )}
              </div>

              {/* Latest Observed Metrics Grid */}
              {showMetricsGrid && (
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between gap-2 text-[10px] font-mono uppercase tracking-wider text-[var(--ink-secondary)]">
                    <span className="truncate">
                      Latest Observed Metrics
                      {telemetry.metricsContext
                        ? ` · ${telemetry.metricsContext}`
                        : ''}
                    </span>
                    <span className="tabular-nums shrink-0">
                      {[
                        telemetry.metrics.completedBlocks > 0
                          ? `${telemetry.metrics.completedBlocks} block${telemetry.metrics.completedBlocks === 1 ? '' : 's'}`
                          : null,
                        telemetry.metrics.stressRep
                          ? `Rep ${telemetry.metrics.stressRep}`
                          : null,
                        telemetry.metrics.stressQps !== null
                          ? `QPS ${formatMetric(telemetry.metrics.stressQps, 2)}`
                          : null,
                      ]
                        .filter(Boolean)
                        .join(' · ')}
                    </span>
                  </div>

                  <div className="grid grid-cols-2 gap-2">
                    <div className="panel-elevated rounded-md p-2.5 space-y-1">
                      <div className="text-[10px] font-mono uppercase text-[var(--ink-secondary)]">
                        Throughput
                      </div>
                      <div className="text-base font-mono font-semibold tabular-nums text-[var(--ink-primary)]">
                        {formatMetric(telemetry.metrics.outputTokPerSec, 1)}{' '}
                        <span className="text-[10px] font-normal text-[var(--ink-secondary)]">
                          tok/s
                        </span>
                      </div>
                      <div className="text-[10px] font-mono tabular-nums text-[var(--ink-secondary)] flex items-center justify-between gap-2">
                        <span>
                          Req/s: {formatMetric(telemetry.metrics.reqPerSec, 2)}
                        </span>
                        <span>
                          Conc: {formatIntegerMetric(telemetry.metrics.concurrency)}
                        </span>
                      </div>
                    </div>

                    <div className="panel-elevated rounded-md p-2.5 space-y-1">
                      <div className="text-[10px] font-mono uppercase text-[var(--ink-secondary)]">
                        TTFT
                      </div>
                      <div className="text-base font-mono font-semibold tabular-nums text-[var(--ink-primary)]">
                        {formatMetric(telemetry.metrics.ttftMedianMs, 1)}{' '}
                        <span className="text-[10px] font-normal text-[var(--ink-secondary)]">
                          ms med
                        </span>
                      </div>
                      <div className="text-[10px] font-mono tabular-nums text-[var(--ink-secondary)]">
                        P99: {formatMetric(telemetry.metrics.ttftP99Ms, 1)} ms
                      </div>
                    </div>

                    <div className="panel-elevated rounded-md p-2.5 space-y-1">
                      <div className="text-[10px] font-mono uppercase text-[var(--ink-secondary)]">
                        ITL
                      </div>
                      <div className="text-base font-mono font-semibold tabular-nums text-[var(--ink-primary)]">
                        {formatMetric(telemetry.metrics.itlMedianMs, 1)}{' '}
                        <span className="text-[10px] font-normal text-[var(--ink-secondary)]">
                          ms med
                        </span>
                      </div>
                      <div className="text-[10px] font-mono tabular-nums text-[var(--ink-secondary)]">
                        P99: {formatMetric(telemetry.metrics.itlP99Ms, 1)} ms
                      </div>
                    </div>

                    <div className="panel-elevated rounded-md p-2.5 space-y-1">
                      <div className="text-[10px] font-mono uppercase text-[var(--ink-secondary)]">
                        E2E Latency
                      </div>
                      <div className="text-base font-mono font-semibold tabular-nums text-[var(--ink-primary)]">
                        {formatMetric(telemetry.metrics.e2elMedianMs, 1)}{' '}
                        <span className="text-[10px] font-normal text-[var(--ink-secondary)]">
                          ms med
                        </span>
                      </div>
                      <div className="text-[10px] font-mono tabular-nums text-[var(--ink-secondary)]">
                        P99: {formatMetric(telemetry.metrics.e2elP99Ms, 1)} ms
                      </div>
                    </div>
                  </div>
                </div>
              )}

              {/* Completed Parts Browser (hidden when 0 partial results exist) */}
              {partialParts.length > 0 && (
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between gap-2 text-[10px] font-mono uppercase tracking-wider text-[var(--ink-secondary)]">
                    <span>Completed Parts ({partialParts.length})</span>
                    {partialParts.some(
                      (p) =>
                        p.kind === 'serving' ||
                        p.kind === 'throughput' ||
                        p.kind === 'stress',
                    ) && (
                      <span className="normal-case tracking-normal text-[var(--ink-muted)]">
                        Click a config to expand metrics
                      </span>
                    )}
                  </div>

                  <div className="space-y-1.5">
                    {partialParts.map(({ rec, kind, key }) => {
                      if (
                        kind === 'serving' ||
                        kind === 'throughput' ||
                        kind === 'stress'
                      ) {
                        const isExpanded = expandedPartKey === key;
                        const isMm = Boolean(
                          rec.multimodal ||
                            rec.benchmark_type?.endsWith('_multimodal'),
                        );
                        const modalityLabel = isMm ? 'mm' : 'text';
                        const batchPart =
                          rec.batch_size !== undefined &&
                          rec.batch_size !== null &&
                          rec.batch_size !== 'N/A'
                            ? `b=${rec.batch_size}`
                            : kind === 'throughput'
                              ? 'offline'
                              : null;
                        const title =
                          kind === 'stress'
                            ? ['stress', rec.campaign || null, modalityLabel]
                                .filter(Boolean)
                                .join(' · ')
                            : [
                                rec.campaign || kind,
                                modalityLabel,
                                batchPart,
                              ]
                                .filter(Boolean)
                                .join(' · ');

                        const outTokPerSec = pickPerfThroughput(
                          rec,
                          kind === 'serving',
                        );
                        const reqPerSec = pickPerfReqPerSec(rec);
                        const ttftMed = pickNumeric(rec, [
                          'ttft_p50_ms',
                          'median_ttft_ms',
                          'median_ttft_ms_mean',
                          'mean_ttft_ms',
                        ]);
                        const ttftP99 = pickNumeric(rec, [
                          'ttft_p99_ms',
                          'p99_ttft_ms',
                          'p99_ttft_ms_mean',
                        ]);
                        const itlMed = pickNumeric(rec, [
                          'itl_p50_ms',
                          'median_itl_ms',
                          'median_itl_ms_mean',
                          'mean_itl_ms',
                        ]);
                        const itlP99 = pickNumeric(rec, [
                          'itl_p99_ms',
                          'p99_itl_ms',
                          'p99_itl_ms_mean',
                          'itl_gated_ms',
                          'p99_itl_server_ms',
                          'p99_itl_per_token_ms',
                        ]);
                        const e2eMed = pickNumeric(rec, [
                          'e2el_p50_ms',
                          'median_e2el_ms',
                          'median_e2el_ms_mean',
                          'mean_e2el_ms',
                          'mean_e2e_ms',
                        ]);
                        const e2eP99 = pickNumeric(rec, [
                          'e2el_p99_ms',
                          'p99_e2el_ms',
                          'p99_e2el_ms_mean',
                        ]);
                        const cv = pickPerfCv(rec);
                        const cert =
                          kind === 'stress' ? getStressCertStatus(rec) : null;

                        return (
                          <div
                            key={key}
                            className="panel-elevated rounded-md overflow-hidden"
                          >
                            <button
                              type="button"
                              aria-expanded={isExpanded}
                              onClick={() =>
                                setExpandedPartKey(isExpanded ? null : key)
                              }
                              className="w-full px-2.5 py-2 flex flex-wrap items-center justify-between gap-2 text-left hover:bg-[var(--bg-surface)]/60 transition-colors cursor-pointer"
                            >
                              <div className="flex items-center gap-1.5 min-w-0 font-mono text-[11px] font-medium text-[var(--ink-primary)]">
                                {isExpanded ? (
                                  <ChevronDown className="w-3.5 h-3.5 text-[var(--accent)] shrink-0" />
                                ) : (
                                  <ChevronRight className="w-3.5 h-3.5 text-[var(--ink-muted)] shrink-0" />
                                )}
                                <span className="truncate">{title}</span>
                              </div>

                              <div className="flex flex-wrap items-center gap-2 text-[10px] font-mono tabular-nums text-[var(--ink-secondary)]">
                                {kind === 'stress' ? (
                                  <>
                                    <span>
                                      Max QPS{' '}
                                      <strong className="text-[var(--ink-primary)]">
                                        {formatMetric(
                                          rec.max_sustainable_qps ?? null,
                                          2,
                                        )}
                                      </strong>
                                    </span>
                                    {ttftP99 !== null && (
                                      <span>
                                        TTFT P99 {formatMetric(ttftP99, 0)}ms
                                      </span>
                                    )}
                                    {itlP99 !== null && (
                                      <span>
                                        ITL P99 {formatMetric(itlP99, 1)}ms
                                      </span>
                                    )}
                                  </>
                                ) : kind === 'serving' ? (
                                  <>
                                    <span>
                                      Out{' '}
                                      <strong className="text-[var(--ink-primary)]">
                                        {formatMetric(outTokPerSec, 1)}
                                      </strong>{' '}
                                      tok/s
                                    </span>
                                    <span>
                                      TTFT P99 {formatMetric(ttftP99, 0)}ms
                                    </span>
                                    <span>
                                      ITL P99 {formatMetric(itlP99, 1)}ms
                                    </span>
                                  </>
                                ) : (
                                  <>
                                    <span>
                                      Out{' '}
                                      <strong className="text-[var(--ink-primary)]">
                                        {formatMetric(outTokPerSec, 1)}
                                      </strong>{' '}
                                      tok/s
                                    </span>
                                    <span>
                                      Req/s {formatMetric(reqPerSec, 2)}
                                    </span>
                                  </>
                                )}
                              </div>
                            </button>

                            {isExpanded && (
                              <div className="px-2.5 pb-2.5 pt-2 border-t border-[var(--border-hairline)] panel-inset grid grid-cols-2 sm:grid-cols-3 gap-2 text-[10px] font-mono tabular-nums">
                                {kind === 'stress' ? (
                                  <>
                                    <div>
                                      <div className="text-[var(--ink-muted)] uppercase">
                                        Max QPS
                                      </div>
                                      <div className="text-[var(--ink-primary)] font-semibold">
                                        {formatMetric(
                                          rec.max_sustainable_qps ?? null,
                                          2,
                                        )}{' '}
                                        req/s
                                      </div>
                                    </div>
                                    <div>
                                      <div className="text-[var(--ink-muted)] uppercase">
                                        Req/s
                                      </div>
                                      <div className="text-[var(--ink-primary)] font-semibold">
                                        {formatMetric(reqPerSec, 2)} req/s
                                      </div>
                                    </div>
                                    <div>
                                      <div className="text-[var(--ink-muted)] uppercase">
                                        TTFT P99
                                      </div>
                                      <div className="text-[var(--ink-primary)] font-semibold">
                                        {formatMetric(ttftP99, 1)} ms
                                      </div>
                                    </div>
                                    <div>
                                      <div className="text-[var(--ink-muted)] uppercase">
                                        ITL P99
                                      </div>
                                      <div className="text-[var(--ink-primary)] font-semibold">
                                        {formatMetric(itlP99, 1)} ms
                                      </div>
                                    </div>
                                    <div>
                                      <div className="text-[var(--ink-muted)] uppercase">
                                        E2E Mean
                                      </div>
                                      <div className="text-[var(--ink-primary)] font-semibold">
                                        {formatMetric(e2eMed, 1)} ms
                                      </div>
                                    </div>
                                    {cert && (
                                      <div>
                                        <div className="text-[var(--ink-muted)] uppercase">
                                          Stress Cert
                                        </div>
                                        <span
                                          className={`inline-block mt-0.5 px-1.5 py-0.5 rounded text-[10px] font-semibold border ${
                                            cert.tone === 'emerald'
                                              ? 'bg-[var(--emerald-soft)] text-[var(--emerald)] border-[var(--emerald)]/30'
                                              : cert.tone === 'rose'
                                                ? 'bg-[var(--rose-soft)] text-[var(--rose)] border-[var(--rose)]/30'
                                                : 'bg-[var(--amber-soft)] text-[var(--amber)] border-[var(--amber)]/30'
                                          }`}
                                        >
                                          {cert.label}
                                        </span>
                                      </div>
                                    )}
                                  </>
                                ) : (
                                  <>
                                    <div>
                                      <div className="text-[var(--ink-muted)] uppercase">
                                        Throughput
                                      </div>
                                      <div className="text-[var(--ink-primary)] font-semibold">
                                        {formatMetric(outTokPerSec, 1)} tok/s
                                      </div>
                                    </div>
                                    <div>
                                      <div className="text-[var(--ink-muted)] uppercase">
                                        Req/s
                                      </div>
                                      <div className="text-[var(--ink-primary)] font-semibold">
                                        {formatMetric(reqPerSec, 2)} req/s
                                      </div>
                                    </div>
                                    <div>
                                      <div className="text-[var(--ink-muted)] uppercase">
                                        TTFT Med / P99
                                      </div>
                                      <div className="text-[var(--ink-primary)] font-semibold">
                                        {formatMetric(ttftMed, 1)} /{' '}
                                        {formatMetric(ttftP99, 1)} ms
                                      </div>
                                    </div>
                                    <div>
                                      <div className="text-[var(--ink-muted)] uppercase">
                                        ITL Med / P99
                                      </div>
                                      <div className="text-[var(--ink-primary)] font-semibold">
                                        {formatMetric(itlMed, 1)} /{' '}
                                        {formatMetric(itlP99, 1)} ms
                                      </div>
                                    </div>
                                    <div>
                                      <div className="text-[var(--ink-muted)] uppercase">
                                        E2E Med / P99
                                      </div>
                                      <div className="text-[var(--ink-primary)] font-semibold">
                                        {formatMetric(e2eMed, 1)} /{' '}
                                        {formatMetric(e2eP99, 1)} ms
                                      </div>
                                    </div>
                                    <div>
                                      <div className="text-[var(--ink-muted)] uppercase">
                                        CV%
                                      </div>
                                      <div className="text-[var(--ink-primary)] font-semibold">
                                        {cv !== null ? `${cv.toFixed(1)}%` : '—'}
                                      </div>
                                    </div>
                                  </>
                                )}
                              </div>
                            )}
                          </div>
                        );
                      }

                      if (kind === 'eval') {
                        const suiteName = String(rec.eval_name ?? 'eval');
                        const hasAcc =
                          typeof rec.accuracy === 'number' &&
                          Number.isFinite(rec.accuracy);
                        const accStr = hasAcc
                          ? formatEvalScore(rec)
                          : '— (withheld)';
                        const withheldReason =
                          rec.accuracy_withheld_reason ||
                          rec.error ||
                          rec.skip_reason ||
                          'Score withheld';

                        return (
                          <div
                            key={key}
                            className="panel-elevated rounded-md px-2.5 py-2 flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono"
                          >
                            <div className="flex items-center gap-1.5 min-w-0">
                              <span className="font-semibold text-[var(--ink-primary)] truncate">
                                {suiteName}
                              </span>
                              {rec.leaderboard_comparable === true && (
                                <span className="shrink-0 whitespace-nowrap px-1.5 py-0.5 rounded text-[10px] bg-[var(--emerald-soft)] text-[var(--emerald)]">
                                  Comparable
                                </span>
                              )}
                              {rec.leaderboard_comparable === false && (
                                <span className="shrink-0 whitespace-nowrap px-1.5 py-0.5 rounded text-[10px] bg-[var(--amber-soft)] text-[var(--amber)]">
                                  Non-Comparable
                                </span>
                              )}
                            </div>
                            <span
                              className={`tabular-nums font-semibold ${
                                hasAcc
                                  ? 'text-[var(--emerald)]'
                                  : 'px-1.5 py-0.5 rounded text-[10px] bg-[var(--rose-soft)] text-[var(--rose)]'
                              }`}
                              title={!hasAcc ? withheldReason : undefined}
                            >
                              {accStr}
                            </span>
                          </div>
                        );
                      }

                      if (kind === 'specdec') {
                        return <SpecDecPartCard key={key} rec={rec} />;
                      }

                      if (kind === 'golden') {
                        const applicable =
                          rec.applicable_tasks ?? rec.total_tasks ?? 0;
                        const passed = rec.passed_cases ?? 0;
                        const hasRate =
                          typeof rec.accuracy_percent === 'number' &&
                          Number.isFinite(rec.accuracy_percent);
                        const rateStr = hasRate
                          ? `${(rec.accuracy_percent as number).toFixed(1)}%`
                          : '— (withheld)';
                        return (
                          <div
                            key={key}
                            className="panel-elevated rounded-md px-2.5 py-2 flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono"
                          >
                            <div className="flex items-center gap-1.5 min-w-0">
                              <span className="shrink-0 whitespace-nowrap font-semibold text-[var(--ink-primary)]">
                                Golden Set
                              </span>
                              {rec.model_short && (
                                <span className="text-[10px] text-[var(--ink-secondary)] truncate">
                                  · {rec.model_short}
                                </span>
                              )}
                            </div>
                            <div className="flex items-center gap-2 tabular-nums">
                              <span className="text-[var(--ink-secondary)]">
                                {passed}/{applicable}
                              </span>
                              <span
                                className={`font-semibold ${
                                  hasRate
                                    ? 'text-[var(--emerald)]'
                                    : 'px-1.5 py-0.5 rounded text-[10px] bg-[var(--rose-soft)] text-[var(--rose)]'
                                }`}
                              >
                                {rateStr}
                              </span>
                            </div>
                          </div>
                        );
                      }

                      const passedScen = rec.passed_scenarios ?? 0;
                      const totalScen = rec.total_scenarios ?? 0;
                      const hasPassRate =
                        typeof rec.pass_rate === 'number' &&
                        Number.isFinite(rec.pass_rate);
                      const passRateStr = hasPassRate
                        ? `${(rec.pass_rate as number).toFixed(1)}%`
                        : '— (withheld)';
                      return (
                        <div
                          key={key}
                          className="panel-elevated rounded-md px-2.5 py-2 flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono"
                        >
                          <div className="flex items-center gap-1.5 min-w-0">
                            <span className="shrink-0 whitespace-nowrap font-semibold text-[var(--ink-primary)]">
                              Quality
                            </span>
                            {rec.model_short && (
                              <span className="text-[10px] text-[var(--ink-secondary)] truncate">
                                · {rec.model_short}
                              </span>
                            )}
                          </div>
                          <div className="flex items-center gap-2 tabular-nums">
                            <span className="text-[var(--ink-secondary)]">
                              {passedScen}/{totalScen}
                            </span>
                            <span
                              className={`font-semibold ${
                                hasPassRate
                                  ? 'text-[var(--emerald)]'
                                  : 'px-1.5 py-0.5 rounded text-[10px] bg-[var(--rose-soft)] text-[var(--rose)]'
                              }`}
                              title={
                                !hasPassRate
                                  ? rec.pass_rate_withheld_reason ??
                                    rec.error ??
                                    'Pass rate withheld'
                                  : undefined
                              }
                            >
                              {passRateStr}
                            </span>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Latest Error Banner */}
              {telemetry.latestError && (
                <div className="rounded-md p-2.5 bg-[var(--crimson-soft)] border border-[var(--crimson)]/35 flex flex-wrap items-start justify-between gap-2.5">
                  <div className="flex items-start gap-2 min-w-0">
                    <AlertOctagon className="w-4 h-4 text-[var(--crimson)] shrink-0 mt-0.5" />
                    <div className="min-w-0">
                      <div className="text-[10px] font-mono uppercase tracking-wider font-semibold text-[var(--crimson)]">
                        Latest Error ({telemetry.errorCount})
                      </div>
                      <div className="text-[11px] font-mono text-[var(--ink-primary)] break-words mt-0.5">
                        {telemetry.latestError}
                      </div>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => setViewMode('raw')}
                    className="px-2 py-1 rounded text-[10px] font-mono font-medium shrink-0 panel-surface border border-[var(--crimson)]/40 text-[var(--crimson)] hover:bg-[var(--crimson)] hover:text-white transition-colors cursor-pointer"
                  >
                    Inspect in Raw Logs
                  </button>
                </div>
              )}

              {/* Activity Timeline (Milestones) */}
              <div className="flex flex-col space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--ink-secondary)]">
                      Activity Timeline
                    </span>
                    <span className="text-[10px] font-mono tabular-nums text-[var(--ink-muted)]">
                      {telemetry.milestones.length} event
                      {telemetry.milestones.length === 1 ? '' : 's'}
                    </span>
                    {telemetry.warnCount > 0 && (
                      <span className="px-1.5 py-0 rounded text-[10px] font-mono tabular-nums bg-[var(--amber-soft)] text-[var(--amber)] border border-[var(--amber)]/30">
                        {telemetry.warnCount} warn
                      </span>
                    )}
                  </div>
                  <button
                    type="button"
                    onClick={() => setAutoScroll((v) => !v)}
                    className={`px-1.5 py-0.5 rounded text-[10px] font-mono border flex items-center gap-1 cursor-pointer ${
                      autoScroll
                        ? 'bg-[var(--accent-soft)] text-[var(--accent)] border-[var(--accent)]/40'
                        : 'panel-elevated text-[var(--ink-secondary)]'
                    }`}
                  >
                    <ArrowDownToLine className="w-2.5 h-2.5" />
                    <span>Auto</span>
                  </button>
                </div>

                <div
                  ref={timelineRef}
                  className="panel-inset rounded-md p-2.5 max-h-[210px] min-h-[120px] overflow-y-auto space-y-1.5"
                >
                  {telemetry.milestones.length === 0 ? (
                    <div className="py-6 text-center text-[11px] font-mono text-[var(--ink-secondary)]">
                      {streamState === 'streaming' ||
                      job.status === 'queued' ||
                      job.status === 'running'
                        ? 'Waiting for benchmark telemetry…'
                        : 'No benchmark milestones recorded for this session.'}
                    </div>
                  ) : (
                    telemetry.milestones.map((m) => (
                      <div
                        key={m.id}
                        className="flex items-start gap-2 text-[11px] font-mono leading-snug"
                      >
                        <MilestoneIcon level={m.level} />
                        {m.timestamp && (
                          <span className="text-[10px] tabular-nums text-[var(--ink-muted)] shrink-0 mt-0.5">
                            {m.timestamp}
                          </span>
                        )}
                        <span
                          className={`break-words min-w-0 ${
                            m.level === 'error'
                              ? 'text-[var(--crimson)]'
                              : m.level === 'warn'
                                ? 'text-[var(--amber)]'
                                : m.level === 'success'
                                  ? 'text-[var(--ink-primary)]'
                                  : 'text-[var(--ink-secondary)]'
                          }`}
                        >
                          {m.text}
                        </span>
                      </div>
                    ))
                  )}
                </div>
              </div>
            </>
          )}
        </div>
      ) : (
        <div className="flex-1 flex flex-col min-h-0 min-w-0">
          {/* Raw Logs Toolbar */}
          <div className="px-3.5 py-2 border-b border-[var(--border-hairline)] flex items-center justify-between gap-2 bg-[var(--bg-elevated)]/30">
            <div className="relative flex-1 max-w-xs">
              <Search className="w-3 h-3 text-[var(--ink-muted)] absolute left-2 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={filter}
                onChange={(e) => setFilter(e.target.value)}
                placeholder="Filter log…"
                className="input-instrument pl-6 pr-2 py-1 rounded text-[11px] font-mono w-full"
              />
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setAutoScroll((v) => !v)}
                className={`px-2 py-1 rounded text-[11px] font-mono border flex items-center gap-1 cursor-pointer ${
                  autoScroll
                    ? 'bg-[var(--accent-soft)] text-[var(--accent)] border-[var(--accent)]/40'
                    : 'panel-elevated text-[var(--ink-secondary)]'
                }`}
              >
                <ArrowDownToLine className="w-3 h-3" />
                <span>Auto</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  if (rafIdRef.current !== null) {
                    cancelAnimationFrame(rafIdRef.current);
                    rafIdRef.current = null;
                  }
                  pendingLinesRef.current = [];
                  setLines([]);
                }}
                className="p-1.5 rounded panel-elevated text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] cursor-pointer"
                title="Clear visible buffer"
                aria-label="Clear log buffer"
              >
                <Trash2 className="w-3 h-3" />
              </button>
            </div>
          </div>

          {sortedPrefixes.length >= 2 && (
            <div
              className="px-3.5 py-1.5 border-b border-[var(--border-hairline)] flex flex-wrap items-center gap-1.5 bg-[var(--bg-elevated)]/20"
              role="group"
              aria-label="Filter logs by source prefix"
            >
              <button
                type="button"
                onClick={() => setSelectedPrefix(null)}
                aria-pressed={effectivePrefix === null}
                className={`px-2 py-0.5 rounded text-[10px] font-mono border transition-colors cursor-pointer ${
                  effectivePrefix === null
                    ? 'bg-[var(--accent-soft)] text-[var(--accent)] border-[var(--accent)]/40'
                    : 'panel-elevated text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
                }`}
              >
                All ({lines.length})
              </button>
              {sortedPrefixes.map(([prefix, count]) => {
                const active = effectivePrefix === prefix;
                return (
                  <button
                    key={prefix}
                    type="button"
                    onClick={() => setSelectedPrefix(active ? null : prefix)}
                    aria-pressed={active}
                    className={`px-2 py-0.5 rounded text-[10px] font-mono border transition-colors cursor-pointer ${
                      active
                        ? 'bg-[var(--accent-soft)] text-[var(--accent)] border-[var(--accent)]/40'
                        : 'panel-elevated text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
                    }`}
                  >
                    {prefix} ({count})
                  </button>
                );
              })}
            </div>
          )}

          {/* Strictly plain text rendering via JSX text nodes inside <pre> (zero HTML parsing) */}
          <pre
            ref={preRef}
            className="flex-1 min-w-0 p-3.5 overflow-auto text-[11px] font-mono leading-relaxed bg-[var(--bg-inset)] border-0 rounded-none rounded-b-md whitespace-pre-wrap break-words text-[var(--ink-primary)]"
          >
            {filteredLines.length > 0
              ? filteredLines.join('\n')
              : job
                ? streamState === 'streaming'
                  ? 'Waiting for process stdout/stderr…'
                  : 'No log lines recorded for this session.'
                : 'Click any job in the queue table to attach the live redacted SSE stream.'}
          </pre>
        </div>
      )}
    </div>
  );
}
