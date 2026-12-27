import type {
  CapabilitiesResponse,
  CatalogResponse,
  CompareResponse,
  HardwareResponse,
  JobSpec,
  JobSummary,
  ProbeResult,
  RunDetail,
  RunIndexEntry,
  GcsStatus,
  SyncResponse,
  TracesResponse,
} from '../types/gbench';

// CSRF token is kept strictly in JS module memory (never localStorage/sessionStorage).
let csrfToken: string | null = null;
let unauthorizedHandler: (() => void) | null = null;

export class ApiError extends Error {
  status: number;
  detail: unknown;
  code?: string;
  existingJobId?: string | null;
  existingRunId?: string | null;

  constructor(
    status: number,
    message: string,
    detail?: unknown,
    meta?: {
      code?: string;
      existingJobId?: string | null;
      existingRunId?: string | null;
    },
  ) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
    this.code = meta?.code;
    this.existingJobId = meta?.existingJobId;
    this.existingRunId = meta?.existingRunId;
  }
}

export function setUnauthorizedHandler(handler: (() => void) | null): void {
  unauthorizedHandler = handler;
}

export function hasCsrfToken(): boolean {
  return csrfToken !== null;
}

export function clearMemoryAuth(): void {
  csrfToken = null;
}

async function parseErrorDetail(resp: Response): Promise<{
  message: string;
  detail: unknown;
  code?: string;
  existingJobId?: string | null;
  existingRunId?: string | null;
}> {
  try {
    const data = (await resp.json()) as {
      detail?: unknown;
      code?: unknown;
      existing_job_id?: unknown;
      existing_run_id?: unknown;
    };
    const code = typeof data.code === 'string' ? data.code : undefined;
    const existingJobId =
      typeof data.existing_job_id === 'string' ? data.existing_job_id : null;
    const existingRunId =
      typeof data.existing_run_id === 'string' ? data.existing_run_id : null;

    if (Array.isArray(data.detail)) {
      return {
        message: data.detail
          .map((item) =>
            typeof item === 'string'
              ? item
              : typeof item === 'object' && item !== null && 'msg' in item
                ? String((item as { msg: unknown }).msg)
                : JSON.stringify(item),
          )
          .join('; '),
        detail: data.detail,
        code,
        existingJobId,
        existingRunId,
      };
    }
    if (typeof data.detail === 'string') {
      return {
        message: data.detail,
        detail: code ? data : data.detail,
        code,
        existingJobId,
        existingRunId,
      };
    }
    return {
      message: `HTTP ${resp.status}`,
      detail: data,
      code,
      existingJobId,
      existingRunId,
    };
  } catch {
    return { message: `HTTP ${resp.status} ${resp.statusText}`, detail: null };
  }
}

async function apiFetch<T>(
  path: string,
  init: RequestInit = {},
  options: { skipUnauthorizedCallback?: boolean } = {},
): Promise<T> {
  const method = (init.method ?? 'GET').toUpperCase();
  const headers = new Headers(init.headers);
  if (init.body && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }
  if (method !== 'GET' && method !== 'HEAD') {
    headers.set('X-Requested-With', 'fetch');
    if (csrfToken) {
      headers.set('X-GBench-CSRF', csrfToken);
    }
  }

  const resp = await fetch(path, {
    ...init,
    method,
    headers,
    credentials: 'include',
  });

  if (resp.status === 401) {
    csrfToken = null;
    if (!options.skipUnauthorizedCallback && unauthorizedHandler) {
      unauthorizedHandler();
    }
    const parsed = await parseErrorDetail(resp);
    throw new ApiError(401, parsed.message, parsed.detail, parsed);
  }

  if (!resp.ok) {
    const parsed = await parseErrorDetail(resp);
    throw new ApiError(resp.status, parsed.message, parsed.detail, parsed);
  }

  return (await resp.json()) as T;
}

export async function checkHealth(): Promise<{ status: string }> {
  return apiFetch<{ status: string }>('/api/health', {}, { skipUnauthorizedCallback: true });
}

export async function createAuthSession(token: string): Promise<boolean> {
  const data = await apiFetch<{ authenticated: boolean; csrf_token: string }>(
    '/api/auth/session',
    {
      method: 'POST',
      body: JSON.stringify({ token }),
    },
    { skipUnauthorizedCallback: true },
  );
  csrfToken = data.csrf_token;
  return data.authenticated;
}

export async function restoreAuthSession(): Promise<boolean> {
  try {
    const data = await apiFetch<{ authenticated: boolean; csrf_token: string }>(
      '/api/auth/session',
      { method: 'GET' },
      { skipUnauthorizedCallback: true },
    );
    if (data.authenticated && data.csrf_token) {
      csrfToken = data.csrf_token;
      return true;
    }
    csrfToken = null;
    return false;
  } catch {
    csrfToken = null;
    return false;
  }
}

export async function logoutSession(): Promise<void> {
  try {
    await apiFetch<{ logged_out: boolean }>('/api/auth/logout', {
      method: 'POST',
    });
  } finally {
    csrfToken = null;
  }
}

export function fetchCapabilities(
  options: { skipUnauthorizedCallback?: boolean } = {},
): Promise<CapabilitiesResponse> {
  return apiFetch<CapabilitiesResponse>('/api/capabilities', {}, options);
}

export function fetchCatalog(): Promise<CatalogResponse> {
  return apiFetch<CatalogResponse>('/api/catalog');
}

export function fetchHardware(): Promise<HardwareResponse> {
  return apiFetch<HardwareResponse>('/api/hardware');
}

export function fetchJobs(status?: string): Promise<{
  jobs: JobSummary[];
  leases: HardwareResponse['leases'];
  paused: boolean;
}> {
  const qs = status ? `?status=${encodeURIComponent(status)}` : '';
  return apiFetch(`/api/jobs${qs}`);
}

export function createJob(
  spec: JobSpec,
  priority = 0,
  options: { idempotencyKey?: string; forceRerun?: boolean } = {},
): Promise<JobSummary> {
  const payload: Record<string, unknown> = { spec, priority };
  if (options.idempotencyKey) {
    payload.idempotency_key = options.idempotencyKey;
  }
  if (options.forceRerun) {
    payload.force_rerun = true;
  }
  return apiFetch<JobSummary>('/api/jobs', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function dryRunJob(spec: JobSpec): Promise<ProbeResult> {
  return apiFetch<ProbeResult>('/api/jobs/dry-run', {
    method: 'POST',
    body: JSON.stringify({ spec }),
  });
}

export function preflightJob(spec: JobSpec): Promise<ProbeResult> {
  return apiFetch<ProbeResult>('/api/jobs/preflight', {
    method: 'POST',
    body: JSON.stringify({ spec }),
  });
}

export function cancelJob(jobId: string): Promise<JobSummary> {
  return apiFetch<JobSummary>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
    method: 'POST',
  });
}

export function cloneJobSpec(jobId: string): Promise<{ spec: JobSpec; job: null }> {
  return apiFetch<{ spec: JobSpec; job: null }>(
    `/api/jobs/${encodeURIComponent(jobId)}/clone`,
    {
      method: 'POST',
      body: JSON.stringify({ enqueue: false }),
    },
  );
}

export function cloneAndEnqueueJob(jobId: string): Promise<JobSummary> {
  return apiFetch<JobSummary>(`/api/jobs/${encodeURIComponent(jobId)}/clone`, {
    method: 'POST',
    body: JSON.stringify({ enqueue: true }),
  });
}

export function reorderJobs(jobIds: string[]): Promise<{ queued: JobSummary[] }> {
  return apiFetch<{ queued: JobSummary[] }>('/api/jobs/reorder', {
    method: 'POST',
    body: JSON.stringify({ job_ids: jobIds }),
  });
}

export function pauseQueue(): Promise<{ paused: boolean }> {
  return apiFetch<{ paused: boolean }>('/api/queue/pause', { method: 'POST' });
}

export function resumeQueue(): Promise<{ paused: boolean }> {
  return apiFetch<{ paused: boolean }>('/api/queue/resume', { method: 'POST' });
}

export function fetchRuns(): Promise<{
  runs: RunIndexEntry[];
  gcs: GcsStatus;
  results_dir?: string;
}> {
  return apiFetch('/api/runs');
}

export function fetchRunDetail(
  runId: string,
  options: { signal?: AbortSignal } = {},
): Promise<RunDetail> {
  return apiFetch<RunDetail>(`/api/runs/${encodeURIComponent(runId)}`, {
    signal: options.signal,
  });
}

export function compareRuns(runIds: string[]): Promise<CompareResponse> {
  const joined = runIds.map((r) => r.trim()).filter(Boolean).join(',');
  return apiFetch<CompareResponse>(
    `/api/runs/compare?run_ids=${encodeURIComponent(joined)}`,
  );
}

export function fetchRunTraces(
  runId: string,
  suite: string,
  offset = 0,
  limit = 50,
  model?: string | null,
): Promise<TracesResponse> {
  const params = new URLSearchParams({
    offset: String(offset),
    limit: String(limit),
  });
  if (model) {
    params.set('model', model);
  }
  return apiFetch<TracesResponse>(
    `/api/runs/${encodeURIComponent(runId)}/traces/${encodeURIComponent(suite)}?${params.toString()}`,
  );
}

export function syncRunToGcs(runId: string): Promise<SyncResponse> {
  return apiFetch<SyncResponse>(`/api/runs/${encodeURIComponent(runId)}/sync`, {
    method: 'POST',
  });
}

export const MAX_ARTIFACT_PREVIEW_BYTES = 256 * 1024;

export interface ArtifactPreviewResult {
  content: string;
  truncated: boolean;
  totalBytes: number | null;
  prettyPrintedJson: boolean;
}

export function buildDownloadUrl(runId: string, relPath: string): string {
  const encodedSegs = relPath
    .split('/')
    .filter(Boolean)
    .map((seg) => encodeURIComponent(seg))
    .join('/');
  return `/api/runs/${encodeURIComponent(runId)}/download/${encodedSegs}`;
}

export async function fetchRunArtifactText(
  runId: string,
  relPath: string,
  options: { maxBytes?: number; signal?: AbortSignal } = {},
): Promise<ArtifactPreviewResult> {
  const maxBytes = options.maxBytes ?? MAX_ARTIFACT_PREVIEW_BYTES;
  const resp = await fetch(buildDownloadUrl(runId, relPath), {
    credentials: 'include',
    signal: options.signal,
  });

  if (resp.status === 401) {
    csrfToken = null;
    if (unauthorizedHandler) {
      unauthorizedHandler();
    }
    const { message, detail } = await parseErrorDetail(resp);
    throw new ApiError(401, message, detail);
  }

  if (!resp.ok) {
    const { message, detail } = await parseErrorDetail(resp);
    throw new ApiError(resp.status, message, detail);
  }

  const contentLenHeader = resp.headers.get('Content-Length');
  const headerBytes =
    contentLenHeader && /^\d+$/.test(contentLenHeader)
      ? Number(contentLenHeader)
      : null;

  let rawText = '';
  let truncated = false;
  let readBytes = 0;

  if (resp.body) {
    const reader = resp.body.getReader();
    const decoder = new TextDecoder('utf-8');
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      if (!value || value.byteLength === 0) continue;
      if (readBytes + value.byteLength > maxBytes) {
        const remaining = maxBytes - readBytes;
        if (remaining > 0) {
          rawText += decoder.decode(value.subarray(0, remaining), { stream: true });
        }
        readBytes = maxBytes;
        truncated = true;
        try {
          await reader.cancel();
        } catch {
          // Ignore stream cancellation error once preview cap is reached
        }
        break;
      }
      readBytes += value.byteLength;
      rawText += decoder.decode(value, { stream: true });
    }
    rawText += decoder.decode();
  } else {
    const fullText = await resp.text();
    const encoded = new TextEncoder().encode(fullText);
    readBytes = encoded.byteLength;
    if (encoded.byteLength > maxBytes) {
      rawText = new TextDecoder('utf-8').decode(encoded.subarray(0, maxBytes));
      truncated = true;
    } else {
      rawText = fullText;
    }
  }

  let content = rawText;
  let prettyPrintedJson = false;
  if (!truncated && relPath.toLowerCase().endsWith('.json')) {
    try {
      const parsed: unknown = JSON.parse(rawText);
      content = JSON.stringify(parsed, null, 2);
      prettyPrintedJson = true;
    } catch {
      // Fall back to raw text if file is not valid JSON
    }
  }

  return {
    content,
    truncated,
    totalBytes: headerBytes ?? (truncated ? null : readBytes),
    prettyPrintedJson,
  };
}

const MAX_LOG_STREAM_RETRIES = 5;

function sleepWithAbort(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(new DOMException('Aborted', 'AbortError'));
      return;
    }
    const timer = window.setTimeout(() => {
      signal.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      window.clearTimeout(timer);
      reject(new DOMException('Aborted', 'AbortError'));
    };
    signal.addEventListener('abort', onAbort, { once: true });
  });
}

export async function streamJobLogs(
  jobId: string,
  handlers: {
    onLine: (line: string) => void;
    onEnd?: () => void;
    onError?: (err: Error) => void;
    shouldReconnectOnEnd?: () => boolean;
  },
  signal: AbortSignal,
): Promise<void> {
  let lastEventId: string | null = null;
  let retries = 0;

  streamLoop: while (!signal.aborted) {
    let madeProgress = false;
    try {
      const headers = new Headers();
      if (lastEventId !== null) {
        headers.set('Last-Event-ID', lastEventId);
      }
      const resp = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/logs`, {
        credentials: 'include',
        headers,
        signal,
      });
      if (resp.status === 401) {
        csrfToken = null;
        if (unauthorizedHandler) {
          unauthorizedHandler();
        }
        throw new ApiError(401, 'Session expired');
      }
      if (!resp.ok || !resp.body) {
        throw new ApiError(resp.status, `Log stream failed (${resp.status})`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buffer = '';

      while (true) {
        const { value, done } = await reader.read();
        if (done) {
          break;
        }
        buffer += decoder.decode(value, { stream: true });
        const blocks = buffer.split('\n\n');
        buffer = blocks.pop() ?? '';
        for (const block of blocks) {
          let eventName = 'message';
          let blockId: string | null = null;
          const dataLines: string[] = [];
          for (const rawLine of block.split('\n')) {
            if (rawLine.startsWith('id:')) {
              const idVal = rawLine.startsWith('id: ')
                ? rawLine.slice(4)
                : rawLine.slice(3);
              blockId = idVal.trim();
            } else if (rawLine.startsWith('event:')) {
              eventName = rawLine.slice(6).trim();
            } else if (rawLine.startsWith('data:')) {
              const content = rawLine.startsWith('data: ')
                ? rawLine.slice(6)
                : rawLine.slice(5);
              dataLines.push(content);
            }
          }
          if (blockId !== null && blockId.length > 0) {
            lastEventId = blockId;
            madeProgress = true;
          }
          if (eventName === 'end') {
            if (handlers.shouldReconnectOnEnd?.() && !signal.aborted) {
              if (madeProgress) {
                retries = 0;
              }
              try {
                await reader.cancel().catch(() => {});
                await sleepWithAbort(madeProgress ? 2000 : 3000, signal);
              } catch {
                return;
              }
              continue streamLoop;
            }
            handlers.onEnd?.();
            return;
          }
          if (dataLines.length > 0) {
            madeProgress = true;
            retries = 0;
            handlers.onLine(dataLines.join('\n'));
          }
        }
      }

      // Stream closed cleanly without `event: end` (e.g., Cloud Run 60-min timeout).
      if (handlers.shouldReconnectOnEnd?.() && !signal.aborted) {
        await sleepWithAbort(Math.min(3000, 500 * retries || 1000), signal);
        continue streamLoop;
      }
      if (lastEventId !== null && retries < MAX_LOG_STREAM_RETRIES) {
        retries = madeProgress ? 1 : retries + 1;
        await sleepWithAbort(Math.min(3000, 500 * retries), signal);
        continue streamLoop;
      }
      handlers.onEnd?.();
      return;
    } catch (err) {
      if (signal.aborted) {
        return;
      }
      if (
        err instanceof ApiError &&
        (err.status === 401 || err.status === 403 || err.status === 404)
      ) {
        handlers.onError?.(err);
        return;
      }
      if (retries < MAX_LOG_STREAM_RETRIES) {
        retries = madeProgress ? 1 : retries + 1;
        try {
          await sleepWithAbort(Math.min(3000, 500 * retries), signal);
          continue;
        } catch {
          return;
        }
      }
      handlers.onError?.(err instanceof Error ? err : new Error(String(err)));
      return;
    }
  }
}
