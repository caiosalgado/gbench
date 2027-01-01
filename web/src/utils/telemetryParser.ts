export type TelemetryLevel = 'info' | 'success' | 'warn' | 'error';

export interface TelemetryMilestone {
  id: string;
  timestamp: string | null;
  level: TelemetryLevel;
  text: string;
}

export interface TelemetrySampleProgress {
  label: string;
  completed: number;
  total: number;
}

export interface TelemetryStage {
  pillar: string | null;
  campaign: string | null;
  modality: 'text' | 'mm' | null;
  serverState: 'starting' | 'ready' | null;
  detail: string | null;
  sampleProgress: TelemetrySampleProgress | null;
}

export interface TelemetryMetrics {
  outputTokPerSec: number | null;
  reqPerSec: number | null;
  concurrency: number | null;
  ttftMedianMs: number | null;
  ttftP99Ms: number | null;
  itlMedianMs: number | null;
  itlP99Ms: number | null;
  e2elMedianMs: number | null;
  e2elP99Ms: number | null;
  stressQps: number | null;
  stressRep: string | null;
  completedBlocks: number;
}

export interface ParsedTelemetry {
  stage: TelemetryStage;
  metrics: TelemetryMetrics;
  metricsContext: string | null;
  completedSuites: string[];
  milestones: TelemetryMilestone[];
  errorCount: number;
  warnCount: number;
  latestError: string | null;
}

const MAX_LINE_LENGTH = 4096;
const MAX_EVAL_LINE_LENGTH = 16384; // Same limit as the Python progress tracker.
const MAX_MILESTONES = 80;
const MAX_MILESTONE_TEXT = 220;

// Simple linear non-backtracking regexes only (zero ReDoS risk).
const LOGGER_PREFIX_RE =
  /^(\d{4}-\d{2}-\d{2}[ T](\d{2}:\d{2}:\d{2})) - [^\s-]+ - (DEBUG|INFO|WARNING|WARN|ERROR|CRITICAL) - (.*)$/;

const PERF_PILLAR_RE =
  /Running (serving|throughput) benchmarks \((text|multimodal)\)(?: - campaign: ([A-Za-z0-9_-]+))?/;
const STRESS_CAMPAIGN_RE = /Running stress test[^-\r\n]*- campaign:\s*([A-Za-z0-9_-]+)/;
const STRESS_MODE_RE = /Running (text|multimodal) stress test\b/;

const WARMUP_ITER_RE = /(MM )?Warmup \[[^\]]*\] (\d+)\/(\d+) starting/;
const BENCH_ITER_RE = /(MM )?Benchmark \[[^\]]*\] (\d+)\/(\d+) starting/;
const ITER_DONE_RE = /(MM )?(Warmup|Benchmark) (\d+) completed in (\d+(?:\.\d+)?)s/;
const TP_ITER_RE = /(MM )?[Ii]teration (\d+)\/(\d+)/;
const STRESS_REP_RE = /Sweep rep (\d+)\/(\d+)/;

const EVAL_RUNNING_RE = /Running eval:\s+([A-Za-z0-9_.-]+)/;
const EVAL_BAR_RE =
  /Eval \[([A-Za-z0-9_.-]+)\]:[^|\r\n]{0,16}\|[^|\r\n]{0,80}\|\s*(\d+)\/(\d+)/g;
const EVAL_LOG_RE = /\[([A-Za-z0-9_.-]+)\] progress: (\d+)\/(\d+) \(\d+\.\d+%\)/g;
const MM_SERVING_BAR_RE =
  /MM Serving:[^|\r\n]{0,16}\|[^|\r\n]{0,80}\|\s*(\d+)\/(\d+)/g;
const FETCHING_FILES_RE = /Fetching \d+ files:/;
const TQDM_PCT_BAR_RE = /\d+%\|[^|\r\n]{0,80}\|/;

const POOL_STARTED_RE = /\[pool\] ([A-Za-z0-9_.-]+) started/;
const POOL_FINISHED_RE = /\[pool\] ([A-Za-z0-9_.-]+) finished:\s*exit (-?\d+)/;
const SAVED_EVAL_TRACES_RE = /Saved ([A-Za-z0-9_.-]+) evaluation traces to/;
const COMPLETED_EVAL_RE = /Completed eval:\s*([A-Za-z0-9_.-]+)/;
const REUSED_EVAL_RE = /Skipping ([A-Za-z0-9_.-]+) \(reusing /;

const GOLDEN_START_RE = /Running Golden Set evaluation .+ \((\d+) tasks\)/;
const GOLDEN_DONE_RE = /Golden Set (PASS|FAIL|ERRORED)\b/;
const QUALITY_DONE_RE =
  /Quality benchmark complete:[^(\r\n]*\((\d+)\/(\d+) scenarios passed\)/;

// vLLM `bench serve` stdout table metrics
const MAX_CONCURRENCY_RE = /Maximum request concurrency:\s*([0-9]+(?:\.[0-9]+)?)/;
const REQ_THROUGHPUT_RE = /Request throughput \(req\/s\):\s*([0-9]+(?:\.[0-9]+)?)/;
const OUT_THROUGHPUT_RE = /Output token throughput \(tok\/s\):\s*([0-9]+(?:\.[0-9]+)?)/;
const MEDIAN_TTFT_RE = /Median TTFT \(ms\):\s*([0-9]+(?:\.[0-9]+)?)/;
const P99_TTFT_RE = /P99 TTFT \(ms\):\s*([0-9]+(?:\.[0-9]+)?)/;
const MEDIAN_ITL_RE = /Median ITL \(ms\):\s*([0-9]+(?:\.[0-9]+)?)/;
const P99_ITL_RE = /P99 ITL \(ms\):\s*([0-9]+(?:\.[0-9]+)?)/;
const MEDIAN_E2EL_RE = /Median E2EL \(ms\):\s*([0-9]+(?:\.[0-9]+)?)/;
const P99_E2EL_RE = /P99 E2EL \(ms\):\s*([0-9]+(?:\.[0-9]+)?)/;

// gbench serving / throughput / stress summary lines
const SERVING_REQ_MEAN_RE = /\brequest_throughput:\s*mean=([0-9]+(?:\.[0-9]+)?)/;
const SERVING_OUT_MEAN_RE = /\boutput_throughput:\s*mean=([0-9]+(?:\.[0-9]+)?)/;
const SERVING_RESULTS_RE =
  /Results:\s*request_throughput=([0-9]+(?:\.[0-9]+)?)\s*req\/s,\s*TTFT=([0-9]+(?:\.[0-9]+)?)ms/;
const SERVING_POOLED_RE =
  /Pooled \d+ req over \d+ iter \| TTFT P50=([0-9]+(?:\.[0-9]+)?)ms P99=([0-9]+(?:\.[0-9]+)?)ms [^|]*\| ITL P50=([0-9]+(?:\.[0-9]+)?)ms P99=([0-9]+(?:\.[0-9]+)?)ms/;

const TP_RESULTS_RE =
  /Results:\s*([0-9]+(?:\.[0-9]+)?)\s*req\/s,\s*([0-9]+(?:\.[0-9]+)?)\s*total tok\/s,\s*([0-9]+(?:\.[0-9]+)?)\s*output tok\/s/;
const VLLM_TP_STDOUT_RE =
  /Throughput:\s*([0-9]+(?:\.[0-9]+)?)\s*requests\/s,\s*([0-9]+(?:\.[0-9]+)?)\s*total tokens\/s,\s*([0-9]+(?:\.[0-9]+)?)\s*output tokens\/s/;

const STRESS_POINT_RE =
  /^\s*([0-9]+(?:\.[0-9]+)?)\s+req\/s\s+ach\s+([0-9]+(?:\.[0-9]+)?)\s+TTFT\s+([0-9]+(?:\.[0-9]+)?|inf)ms\s+ITL\s+([^\s]+)/;
const STRESS_ITL_MS_RE = /^([0-9]+(?:\.[0-9]+)?)ms$/;
const STRESS_HEADLINE_RE =
  /Max sustainable arrival rate:\s*([0-9]+(?:\.[0-9]+)?)\s*req\/s/;

const SEPARATOR_LINE_RE = /^[=\-─━]{6,}$/;

function parseFinite(raw: string | undefined): number | null {
  if (!raw) return null;
  const n = Number(raw);
  return Number.isFinite(n) ? n : null;
}

// A log line can contain several progress bar redraws and a plain text update.
function latestEvalProgress(line: string): RegExpExecArray | null {
  let latest: RegExpExecArray | null = null;
  for (const pattern of [EVAL_BAR_RE, EVAL_LOG_RE]) {
    for (const match of line.matchAll(pattern)) {
      if (!latest || match.index > latest.index) latest = match;
    }
  }
  return latest;
}

function isTqdmNoise(text: string): boolean {
  if (FETCHING_FILES_RE.test(text)) return true;
  if (text.includes('elapsed,') && text.includes('remaining')) return true;
  if (TQDM_PCT_BAR_RE.test(text)) return true;
  if (
    (text.includes('it/s]') || text.includes('s/it]')) &&
    text.includes('|')
  ) {
    return true;
  }
  return false;
}

function truncateMilestone(text: string): string {
  if (text.length <= MAX_MILESTONE_TEXT) return text;
  return `${text.slice(0, MAX_MILESTONE_TEXT - 1)}…`;
}

function pushSuite(suites: string[], seen: Set<string>, rawName: string): void {
  const clean = rawName.trim().toLowerCase();
  if (!clean || seen.has(clean)) return;
  seen.add(clean);
  suites.push(clean);
}

export function resetMetricValues(metrics: TelemetryMetrics): void {
  metrics.outputTokPerSec = null;
  metrics.reqPerSec = null;
  metrics.concurrency = null;
  metrics.ttftMedianMs = null;
  metrics.ttftP99Ms = null;
  metrics.itlMedianMs = null;
  metrics.itlP99Ms = null;
  metrics.e2elMedianMs = null;
  metrics.e2elP99Ms = null;
  metrics.stressQps = null;
  metrics.stressRep = null;
}

function formatStageContext(stage: TelemetryStage): string | null {
  const parts: string[] = [];
  if (stage.pillar) parts.push(stage.pillar);
  if (stage.campaign) parts.push(stage.campaign);
  if (stage.modality) {
    parts.push(stage.modality === 'mm' ? 'multimodal' : 'text');
  }
  return parts.length > 0 ? parts.join(' · ') : null;
}

export function parseTelemetryLines(
  lines: string[],
  mode?: string,
): ParsedTelemetry {
  const stage: TelemetryStage = {
    pillar: null,
    campaign: null,
    modality: null,
    serverState: null,
    detail: null,
    sampleProgress: null,
  };

  const metrics: TelemetryMetrics = {
    outputTokPerSec: null,
    reqPerSec: null,
    concurrency: null,
    ttftMedianMs: null,
    ttftP99Ms: null,
    itlMedianMs: null,
    itlP99Ms: null,
    e2elMedianMs: null,
    e2elP99Ms: null,
    stressQps: null,
    stressRep: null,
    completedBlocks: 0,
  };

  const completedSuites: string[] = [];
  const seenSuites = new Set<string>();
  const milestones: TelemetryMilestone[] = [];
  let metricsContext: string | null = null;
  let errorCount = 0;
  let warnCount = 0;
  let latestError: string | null = null;
  let inBenignProbeBlock = false;
  let inEvalPool = false;

  const resetStageMetrics = () => {
    resetMetricValues(metrics);
    metricsContext = null;
  };

  const enterCapabilityPillar = (
    pillar: 'evals' | 'golden' | 'quality' | 'specdec',
    forceReset = false,
  ) => {
    const changed = stage.pillar !== pillar;
    stage.pillar = pillar;
    stage.campaign = null;
    stage.modality = null;
    if (changed || forceReset) {
      inEvalPool = false;
      stage.detail = null;
      stage.sampleProgress = null;
      resetStageMetrics();
    }
  };

  const addMilestone = (
    idx: number,
    timestamp: string | null,
    level: TelemetryLevel,
    rawText: string,
  ) => {
    const text = truncateMilestone(rawText.trim());
    if (!text) return;
    const prev = milestones[milestones.length - 1];
    if (prev && prev.level === level && prev.text === text) {
      return;
    }
    milestones.push({
      id: `${idx}-${level}`,
      timestamp,
      level,
      text,
    });
    if (milestones.length > MAX_MILESTONES) {
      milestones.shift();
    }
  };

  for (let i = 0; i < lines.length; i++) {
    const rawLine = lines[i];
    if (!rawLine) continue;
    const safeLine =
      rawLine.length > MAX_LINE_LENGTH
        ? rawLine.slice(0, MAX_LINE_LENGTH)
        : rawLine;
    const trimmed = safeLine.trim();
    if (!trimmed || SEPARATOR_LINE_RE.test(trimmed)) continue;

    let timestamp: string | null = null;
    let logLevel: string | null = null;
    let body = trimmed;

    const prefixMatch = LOGGER_PREFIX_RE.exec(trimmed);
    if (prefixMatch) {
      inBenignProbeBlock = false;
      timestamp = prefixMatch[2];
      logLevel = prefixMatch[3];
      body = prefixMatch[4].trim();
      if (!body || SEPARATOR_LINE_RE.test(body)) continue;
    }

    // Ignore caught benign optional-dependency import probes (e.g., vLLM torchcodec)
    if (
      (body.startsWith('Module torchcodec.') && body.includes('failed to import')) ||
      body.includes('[start of libtorchcodec loading traceback]')
    ) {
      inBenignProbeBlock = true;
      continue;
    }
    if (inBenignProbeBlock) {
      if (body.includes('[end of libtorchcodec loading traceback]')) {
        inBenignProbeBlock = false;
      }
      continue;
    }

    // Redraws can push the latest count past the usual log preview.
    let lastEvalBar = null;
    if (!inEvalPool) {
      lastEvalBar = latestEvalProgress(rawLine.slice(-MAX_EVAL_LINE_LENGTH));
      if (!lastEvalBar && rawLine.length > MAX_EVAL_LINE_LENGTH) {
        lastEvalBar = latestEvalProgress(body);
      }
    }
    if (lastEvalBar) {
      const completed = parseFinite(lastEvalBar[2]);
      const total = parseFinite(lastEvalBar[3]);
      if (completed !== null && total !== null && total > 0) {
        enterCapabilityPillar('evals');
        const label = lastEvalBar[0].startsWith('Eval [')
          ? lastEvalBar[1]
          : lastEvalBar[1].toUpperCase();
        stage.detail = label;
        stage.sampleProgress = {
          label,
          completed,
          total,
        };
      }
    } else {
      let lastMmBar: RegExpExecArray | null = null;
      MM_SERVING_BAR_RE.lastIndex = 0;
      for (
        let m = MM_SERVING_BAR_RE.exec(body);
        m !== null;
        m = MM_SERVING_BAR_RE.exec(body)
      ) {
        lastMmBar = m;
      }
      if (lastMmBar) {
        const completed = parseFinite(lastMmBar[1]);
        const total = parseFinite(lastMmBar[2]);
        if (completed !== null && total !== null && total > 0) {
          stage.sampleProgress = {
            label: 'MM Serving',
            completed,
            total,
          };
        }
      }
    }

    if (isTqdmNoise(body)) {
      continue;
    }

    // 1. Parse Stage & Server Lifecycle
    const perfPillarMatch = PERF_PILLAR_RE.exec(body);
    if (perfPillarMatch) {
      stage.pillar = perfPillarMatch[1];
      stage.modality = perfPillarMatch[2] === 'multimodal' ? 'mm' : 'text';
      stage.campaign = perfPillarMatch[3] ?? null;
      stage.detail = null;
      stage.sampleProgress = null;
      resetStageMetrics();
      addMilestone(i, timestamp, 'info', body);
      continue;
    }

    const stressCampMatch = STRESS_CAMPAIGN_RE.exec(body);
    if (stressCampMatch) {
      stage.pillar = 'stress';
      stage.campaign = stressCampMatch[1];
      stage.modality = null;
      stage.detail = null;
      stage.sampleProgress = null;
      resetStageMetrics();
      addMilestone(i, timestamp, 'info', body);
      continue;
    }

    if (body.includes('Running stress test')) {
      stage.pillar = 'stress';
      stage.campaign = null;
      stage.modality = null;
      stage.detail = null;
      stage.sampleProgress = null;
      resetStageMetrics();
      addMilestone(i, timestamp, 'info', body);
      continue;
    }

    const stressModeMatch = STRESS_MODE_RE.exec(body);
    if (stressModeMatch) {
      stage.pillar = 'stress';
      stage.modality = stressModeMatch[1] === 'multimodal' ? 'mm' : 'text';
      stage.detail = null;
      stage.sampleProgress = null;
      resetStageMetrics();
      addMilestone(i, timestamp, 'info', body);
      continue;
    }

    if (body.includes('Running Evaluation benchmarks')) {
      enterCapabilityPillar('evals', true);
      addMilestone(i, timestamp, 'info', body);
      continue;
    }

    if (
      body.includes('Running Golden Set evaluation') ||
      body.includes('Running Golden Set benchmarks')
    ) {
      enterCapabilityPillar('golden', true);
      const gm = GOLDEN_START_RE.exec(body);
      if (gm) {
        stage.detail = `${gm[1]} tasks`;
      }
      addMilestone(i, timestamp, 'info', body);
      continue;
    }

    if (body.includes('Running quality benchmarks')) {
      enterCapabilityPillar('quality', true);
      addMilestone(i, timestamp, 'info', body);
      continue;
    }

    if (
      body.includes('Starting vLLM server') ||
      body.includes('Starting the local vLLM server')
    ) {
      stage.serverState = 'starting';
      stage.detail = 'Starting vLLM';
      addMilestone(i, timestamp, 'info', body);
      continue;
    }

    if (
      body.includes('Waiting for server to be ready') ||
      body.includes('Waiting for GPU memory to be reclaimed')
    ) {
      stage.serverState = 'starting';
      if (!stage.detail || stage.detail === 'Starting vLLM') {
        stage.detail = body.includes('GPU memory')
          ? 'Waiting for GPU memory'
          : 'Waiting for server';
      }
      addMilestone(i, timestamp, 'info', body);
      continue;
    }

    if (
      body.includes('vLLM server started successfully') ||
      body.includes('is functional and answering requests') ||
      body.startsWith('Local server for quality / Golden Set / evals:')
    ) {
      stage.serverState = 'ready';
      addMilestone(i, timestamp, 'success', body);
      continue;
    }

    if (
      body.includes('Cleaning up local vLLM server') ||
      body.includes('Stopping the local vLLM server')
    ) {
      stage.serverState = null;
      addMilestone(i, timestamp, 'info', body);
      continue;
    }

    // 2. Iteration & Phase Details
    const warmupIter = WARMUP_ITER_RE.exec(body);
    if (warmupIter) {
      stage.pillar = stage.pillar ?? 'serving';
      if (warmupIter[1]) stage.modality = 'mm';
      stage.detail = `Warmup ${warmupIter[2]}/${warmupIter[3]}`;
      addMilestone(i, timestamp, 'info', body);
      continue;
    }

    const benchIter = BENCH_ITER_RE.exec(body);
    if (benchIter) {
      stage.pillar = stage.pillar ?? 'serving';
      if (benchIter[1]) stage.modality = 'mm';
      stage.detail = `Measured ${benchIter[2]}/${benchIter[3]}`;
      stage.sampleProgress = null;
      addMilestone(i, timestamp, 'info', body);
      continue;
    }

    const iterDone = ITER_DONE_RE.exec(body);
    if (iterDone) {
      addMilestone(i, timestamp, 'success', body);
      continue;
    }

    if (stage.pillar === 'throughput') {
      const tpIter = TP_ITER_RE.exec(body);
      if (tpIter) {
        if (tpIter[1]) stage.modality = 'mm';
        stage.detail = `Iter ${tpIter[2]}/${tpIter[3]}`;
        addMilestone(i, timestamp, 'info', body);
        continue;
      }
    }

    const stressRepMatch = STRESS_REP_RE.exec(body);
    if (stressRepMatch) {
      stage.pillar = 'stress';
      const repStr = `${stressRepMatch[1]}/${stressRepMatch[2]}`;
      stage.detail = `Sweep rep ${repStr}`;
      metrics.stressRep = repStr;
      addMilestone(i, timestamp, 'info', body);
      continue;
    }

    if (body.includes('Certifying the median')) {
      stage.pillar = 'stress';
      stage.detail = 'Certifying';
      addMilestone(i, timestamp, 'info', body);
      continue;
    }

    if (body.startsWith('Stress preflight:')) {
      stage.pillar = 'stress';
      stage.detail = 'Preflight';
      addMilestone(i, timestamp, 'info', body);
      continue;
    }

    // 3. Evals / Pool / Golden / Quality details & completed suites
    const poolStart = POOL_STARTED_RE.exec(body);
    if (poolStart) {
      enterCapabilityPillar('evals');
      inEvalPool = true;
      stage.sampleProgress = null;
      stage.detail = `pool · ${poolStart[1]}`;
      addMilestone(i, timestamp, 'info', body);
      continue;
    }

    const poolFin = POOL_FINISHED_RE.exec(body);
    if (poolFin) {
      enterCapabilityPillar('evals');
      pushSuite(completedSuites, seenSuites, poolFin[1]);
      const exitCode = Number(poolFin[2]);
      const lvl: TelemetryLevel = exitCode === 0 ? 'success' : 'error';
      if (lvl === 'error') {
        errorCount += 1;
        latestError = body;
      }
      addMilestone(i, timestamp, lvl, body);
      continue;
    }

    const evalRun = EVAL_RUNNING_RE.exec(body);
    if (evalRun && !inEvalPool) {
      enterCapabilityPillar('evals');
      stage.detail = evalRun[1];
      stage.sampleProgress = null;
      addMilestone(i, timestamp, 'info', body);
      continue;
    }

    const savedTraces = SAVED_EVAL_TRACES_RE.exec(body);
    if (savedTraces) {
      pushSuite(completedSuites, seenSuites, savedTraces[1]);
      addMilestone(i, timestamp, 'success', body);
      continue;
    }

    const completedEval = COMPLETED_EVAL_RE.exec(body);
    if (completedEval) {
      pushSuite(completedSuites, seenSuites, completedEval[1]);
      addMilestone(i, timestamp, 'success', body);
      continue;
    }

    const reusedEval = REUSED_EVAL_RE.exec(body);
    if (reusedEval) {
      pushSuite(completedSuites, seenSuites, reusedEval[1]);
      continue;
    }

    const goldenDone = GOLDEN_DONE_RE.exec(body);
    if (goldenDone) {
      enterCapabilityPillar('golden');
      stage.detail = goldenDone[1];
      const verdict = goldenDone[1];
      if (verdict === 'ERRORED') {
        errorCount += 1;
        latestError = body;
        addMilestone(i, timestamp, 'error', body);
      } else if (verdict === 'FAIL') {
        warnCount += 1;
        addMilestone(i, timestamp, 'warn', body);
      } else {
        addMilestone(i, timestamp, 'success', body);
      }
      continue;
    }

    if (body.includes('Performing quality runner preflight')) {
      enterCapabilityPillar('quality');
      stage.detail = 'Preflight';
      addMilestone(i, timestamp, 'info', body);
      continue;
    }
    if (body.includes('Setting up gemmaclaw')) {
      enterCapabilityPillar('quality');
      stage.detail = 'Setting up GemmaClaw';
      addMilestone(i, timestamp, 'info', body);
      continue;
    }
    if (body.includes('Building the quality image')) {
      enterCapabilityPillar('quality');
      stage.detail = 'Building image';
      addMilestone(i, timestamp, 'info', body);
      continue;
    }
    if (body.includes('Running gemmaclaw suite')) {
      enterCapabilityPillar('quality');
      stage.detail = 'Running suite';
      addMilestone(i, timestamp, 'info', body);
      continue;
    }
    if (body.includes('QA suite summary:')) {
      enterCapabilityPillar('quality');
      stage.detail = 'Summarizing';
      addMilestone(i, timestamp, 'info', body);
      continue;
    }
    if (QUALITY_DONE_RE.test(body)) {
      enterCapabilityPillar('quality');
      stage.detail = 'Complete';
      const lvl: TelemetryLevel = body.includes('withheld') ? 'warn' : 'success';
      if (lvl === 'warn') warnCount += 1;
      addMilestone(i, timestamp, lvl, body);
      continue;
    }

    // Speculative Decoding / MTP live-log milestones
    if (body.includes('Running Speculative Decoding / MTP benchmark')) {
      enterCapabilityPillar('specdec', true);
      stage.detail = 'Running';
      addMilestone(i, timestamp, 'info', body);
      continue;
    }
    if (body.includes('Running paired autoregressive baseline')) {
      enterCapabilityPillar('specdec');
      stage.detail = 'Paired baseline';
      addMilestone(i, timestamp, 'info', body);
      continue;
    }
    if (body.includes('Launching managed vLLM server for specdec')) {
      enterCapabilityPillar('specdec');
      stage.detail = 'Starting vLLM server';
      addMilestone(i, timestamp, 'info', 'Launching managed vLLM server for specdec');
      continue;
    }
    const sdAuto = /Auto-detected speculative decoding algorithm '([^']+)'/.exec(body);
    if (sdAuto) {
      enterCapabilityPillar('specdec');
      stage.detail = `Detected ${sdAuto[1]}`;
      addMilestone(i, timestamp, 'info', body);
      continue;
    }
    if (body.includes('Saved specdec results to')) {
      enterCapabilityPillar('specdec');
      stage.detail = 'Complete';
      metrics.completedBlocks += 1;
      addMilestone(i, timestamp, 'success', body);
      continue;
    }

    // 4. Metrics Parsing (strictly real values from stdout/logs)
    const maxConc = MAX_CONCURRENCY_RE.exec(body);
    if (maxConc) {
      const val = parseFinite(maxConc[1]);
      if (val !== null) {
        metrics.concurrency = val;
        metricsContext = formatStageContext(stage);
      }
      continue;
    }

    const reqTput = REQ_THROUGHPUT_RE.exec(body);
    if (reqTput) {
      const val = parseFinite(reqTput[1]);
      if (val !== null) {
        metrics.reqPerSec = val;
        metricsContext = formatStageContext(stage);
      }
      continue;
    }

    const outTput = OUT_THROUGHPUT_RE.exec(body);
    if (outTput) {
      const val = parseFinite(outTput[1]);
      if (val !== null) {
        metrics.outputTokPerSec = val;
        metricsContext = formatStageContext(stage);
      }
      continue;
    }

    const medTtft = MEDIAN_TTFT_RE.exec(body);
    if (medTtft) {
      const val = parseFinite(medTtft[1]);
      if (val !== null) {
        metrics.ttftMedianMs = val;
        metricsContext = formatStageContext(stage);
      }
      continue;
    }

    const p99Ttft = P99_TTFT_RE.exec(body);
    if (p99Ttft) {
      const val = parseFinite(p99Ttft[1]);
      if (val !== null) {
        metrics.ttftP99Ms = val;
        metricsContext = formatStageContext(stage);
      }
      continue;
    }

    const medItl = MEDIAN_ITL_RE.exec(body);
    if (medItl) {
      const val = parseFinite(medItl[1]);
      if (val !== null) {
        metrics.itlMedianMs = val;
        metricsContext = formatStageContext(stage);
      }
      continue;
    }

    const p99Itl = P99_ITL_RE.exec(body);
    if (p99Itl) {
      const val = parseFinite(p99Itl[1]);
      if (val !== null) {
        metrics.itlP99Ms = val;
        metricsContext = formatStageContext(stage);
      }
      continue;
    }

    const medE2el = MEDIAN_E2EL_RE.exec(body);
    if (medE2el) {
      const val = parseFinite(medE2el[1]);
      if (val !== null) {
        metrics.e2elMedianMs = val;
        metricsContext = formatStageContext(stage);
      }
      continue;
    }

    const p99E2el = P99_E2EL_RE.exec(body);
    if (p99E2el) {
      const val = parseFinite(p99E2el[1]);
      if (val !== null) {
        metrics.e2elP99Ms = val;
        metrics.completedBlocks += 1;
        metricsContext = formatStageContext(stage);
        addMilestone(
          i,
          timestamp,
          'success',
          `Serving block complete (${metrics.outputTokPerSec !== null ? `${metrics.outputTokPerSec.toFixed(1)} tok/s` : 'measured'})`,
        );
      }
      continue;
    }

    const srvReqMean = SERVING_REQ_MEAN_RE.exec(body);
    if (srvReqMean) {
      const val = parseFinite(srvReqMean[1]);
      if (val !== null) {
        metrics.reqPerSec = val;
        metricsContext = formatStageContext(stage);
      }
      continue;
    }

    const srvOutMean = SERVING_OUT_MEAN_RE.exec(body);
    if (srvOutMean) {
      const val = parseFinite(srvOutMean[1]);
      if (val !== null) {
        metrics.outputTokPerSec = val;
        metricsContext = formatStageContext(stage);
      }
      continue;
    }

    const srvPooled = SERVING_POOLED_RE.exec(body);
    if (srvPooled) {
      const ttft50 = parseFinite(srvPooled[1]);
      const ttft99 = parseFinite(srvPooled[2]);
      const itl50 = parseFinite(srvPooled[3]);
      const itl99 = parseFinite(srvPooled[4]);
      if (ttft50 !== null) metrics.ttftMedianMs = ttft50;
      if (ttft99 !== null) metrics.ttftP99Ms = ttft99;
      if (itl50 !== null) metrics.itlMedianMs = itl50;
      if (itl99 !== null) metrics.itlP99Ms = itl99;
      metrics.completedBlocks += 1;
      metricsContext = formatStageContext(stage);
      addMilestone(i, timestamp, 'success', body);
      continue;
    }

    const srvResults = SERVING_RESULTS_RE.exec(body);
    if (srvResults) {
      const rps = parseFinite(srvResults[1]);
      if (rps !== null) metrics.reqPerSec = rps;
      metrics.completedBlocks += 1;
      metricsContext = formatStageContext(stage);
      addMilestone(i, timestamp, 'success', body);
      continue;
    }

    const tpResults = TP_RESULTS_RE.exec(body);
    if (tpResults) {
      const rps = parseFinite(tpResults[1]);
      const outTps = parseFinite(tpResults[3]);
      if (rps !== null) metrics.reqPerSec = rps;
      if (outTps !== null) metrics.outputTokPerSec = outTps;
      metrics.completedBlocks += 1;
      metricsContext = formatStageContext(stage);
      addMilestone(i, timestamp, 'success', body);
      continue;
    }

    const vllmTp = VLLM_TP_STDOUT_RE.exec(body);
    if (vllmTp) {
      const rps = parseFinite(vllmTp[1]);
      const outTps = parseFinite(vllmTp[3]);
      if (rps !== null) metrics.reqPerSec = rps;
      if (outTps !== null) metrics.outputTokPerSec = outTps;
      metrics.completedBlocks += 1;
      metricsContext = formatStageContext(stage);
      continue;
    }

    const stressPoint = STRESS_POINT_RE.exec(body);
    if (stressPoint) {
      stage.pillar = 'stress';
      const qps = parseFinite(stressPoint[1]);
      const ach = parseFinite(stressPoint[2]);
      const ttft =
        stressPoint[3] === 'inf' ? null : parseFinite(stressPoint[3]);
      const itlMatch = STRESS_ITL_MS_RE.exec(stressPoint[4]);
      const itl = itlMatch ? parseFinite(itlMatch[1]) : null;
      if (qps !== null) metrics.stressQps = qps;
      if (ach !== null) metrics.reqPerSec = ach;
      if (ttft !== null) metrics.ttftP99Ms = ttft;
      if (itl !== null) metrics.itlP99Ms = itl;
      metrics.completedBlocks += 1;
      metricsContext = formatStageContext(stage);

      const isPass = body.includes('✓ PASSED');
      const isWarn = body.includes('⚠') || body.includes('⚑');
      const lvl: TelemetryLevel = isPass
        ? 'success'
        : isWarn
          ? 'warn'
          : 'info';
      if (isWarn) warnCount += 1;
      addMilestone(i, timestamp, lvl, body);
      continue;
    }

    const stressHeadline = STRESS_HEADLINE_RE.exec(body);
    if (stressHeadline) {
      stage.pillar = 'stress';
      const qps = parseFinite(stressHeadline[1]);
      if (qps !== null) metrics.stressQps = qps;
      metricsContext = formatStageContext(stage);
      addMilestone(i, timestamp, 'success', body);
      continue;
    }

    // 5. Errors, Warnings, and Other Milestones
    const isErrorLine =
      logLevel === 'ERROR' ||
      logLevel === 'CRITICAL' ||
      body.startsWith('ERROR:') ||
      body.startsWith('CRITICAL:') ||
      body.startsWith('RuntimeError:') ||
      body.startsWith('FileNotFoundError:') ||
      body.startsWith('GCS sync error:') ||
      body.includes('MM PREFLIGHT FAILED') ||
      body.includes('Failed to start vLLM server') ||
      body.includes('Failed to stage ');

    if (isErrorLine) {
      errorCount += 1;
      latestError = truncateMilestone(body);
      addMilestone(i, timestamp, 'error', body);
      continue;
    }

    const isWarnLine =
      logLevel === 'WARNING' ||
      logLevel === 'WARN' ||
      body.startsWith('WARNING:') ||
      body.includes('⚠');

    if (isWarnLine) {
      warnCount += 1;
      addMilestone(i, timestamp, 'warn', body);
      continue;
    }

    // Other crisp operational milestones
    if (
      body.startsWith('Benchmarking: ') ||
      body.startsWith('Results directory:') ||
      body.startsWith('Results saved to:') ||
      body.startsWith('GCS sync ') ||
      body.startsWith('Starting GCS staging') ||
      body.startsWith('Successfully uploaded ') ||
      body.startsWith('Remote model ') ||
      body.includes('does not support multimodal') ||
      body.startsWith('GPU memory ready:') ||
      body.startsWith('Dry-run complete')
    ) {
      const lvl: TelemetryLevel =
        body.startsWith('Successfully uploaded') ||
        body.startsWith('Results saved to:') ||
        body.startsWith('GPU memory ready:')
          ? 'success'
          : 'info';
      addMilestone(i, timestamp, lvl, body);
    }
  }

  // Only expose mode if no pillar was parsed yet, without fabricating sub-state
  if (stage.pillar === null && mode && mode !== 'performance') {
    stage.pillar = mode;
  }

  return {
    stage,
    metrics,
    metricsContext,
    completedSuites,
    milestones,
    errorCount,
    warnCount,
    latestError,
  };
}
