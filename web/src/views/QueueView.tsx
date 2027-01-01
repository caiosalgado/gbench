import { useState } from 'react';
import {
  ArrowDown,
  ArrowUp,
  CopyPlus,
  Cpu,
  ExternalLink,
  Network,
  Pause,
  Play,
  RefreshCw,
  Server,
  Square,
  AlertTriangle,
} from 'lucide-react';
import {
  cancelJob,
  cloneAndEnqueueJob,
  cloneJobSpec,
  pauseQueue,
  reorderJobs,
  resumeQueue,
} from '../api/client';
import { LogViewer } from '../components/LogViewer';
import type { HardwareResponse, JobSpec, JobSummary } from '../types/gbench';

interface QueueViewProps {
  jobs: JobSummary[];
  hardwareData: HardwareResponse | null;
  onRefresh: () => void;
  onCloneToComposer: (spec: JobSpec) => void;
  onOpenRun: (runId: string) => void;
}

function JobStatusBadge({ job }: { job: JobSummary }) {
  switch (job.status) {
    case 'running':
      return (
        <span className="inline-block whitespace-nowrap px-2 py-0.5 rounded text-[10px] font-mono font-semibold bg-[var(--accent-soft)] text-[var(--accent)] border border-[var(--accent)]/40">
          RUNNING
        </span>
      );
    case 'queued':
      return (
        <span className="inline-block whitespace-nowrap px-2 py-0.5 rounded text-[10px] font-mono font-semibold bg-[var(--amber-soft)] text-[var(--amber)] border border-[var(--amber)]/30">
          QUEUED
        </span>
      );
    case 'succeeded':
      return (
        <span className="inline-block whitespace-nowrap px-2 py-0.5 rounded text-[10px] font-mono font-semibold bg-[var(--emerald-soft)] text-[var(--emerald)] border border-[var(--emerald)]/30">
          EXIT 0 · OK
        </span>
      );
    case 'failed':
      return (
        <span className="inline-block whitespace-nowrap px-2 py-0.5 rounded text-[10px] font-mono font-semibold bg-[var(--amber-soft)] text-[var(--amber)] border border-[var(--amber)]/30">
          FINISHED · CHECKS FAILED
        </span>
      );
    case 'harness_error':
      return (
        <span className="inline-block whitespace-nowrap px-2 py-0.5 rounded text-[10px] font-mono font-semibold bg-[var(--crimson-soft)] text-[var(--crimson)] border border-[var(--crimson)]/30">
          FAILED · EXIT {job.exit_code ?? 2} HARNESS ERR
        </span>
      );
    case 'cancelled':
      return (
        <span className="inline-block whitespace-nowrap px-2 py-0.5 rounded text-[10px] font-mono font-semibold panel-elevated text-[var(--ink-secondary)]">
          CANCELED
        </span>
      );
    case 'interrupted':
      return (
        <span className="inline-block whitespace-nowrap px-2 py-0.5 rounded text-[10px] font-mono font-semibold bg-[var(--amber-soft)] text-[var(--amber)]">
          INTERRUPTED
        </span>
      );
  }
}

function JobProgressBlock({ job }: { job: JobSummary }) {
  const progress = job.progress;
  if (!progress) return null;

  const { completed, total, phase, unit } = progress;
  const barTone =
    job.status === 'succeeded'
      ? 'gbench-progress gbench-progress-done'
      : job.status === 'failed' || job.status === 'harness_error'
        ? 'gbench-progress gbench-progress-error'
        : 'gbench-progress';

  if (total != null && total > 0) {
    const clamped = Math.max(0, Math.min(completed, total));
    return (
      <div className="space-y-1 max-w-[260px]">
        <div className="text-[10px] font-mono tabular-nums text-[var(--ink-primary)]">
          {completed} / {total} {unit}
        </div>
        <progress
          value={clamped}
          max={total}
          className={barTone}
          aria-label={`Progress: ${completed} of ${total} ${unit}`}
        />
        {phase && (
          <div
            className="text-[10px] font-mono text-[var(--ink-secondary)] break-words"
            title={phase}
          >
            {phase}
          </div>
        )}
      </div>
    );
  }

  return (
    <div className="space-y-0.5 max-w-[260px]">
      {completed > 0 || !phase ? (
        <div className="text-[10px] font-mono tabular-nums text-[var(--ink-secondary)]">
          {completed} {unit} done
        </div>
      ) : null}
      {phase && (
        <div
          className="inline-block px-1.5 py-0.5 rounded text-[10px] font-mono bg-[var(--accent-soft)] text-[var(--accent)] truncate max-w-full"
          title={phase}
        >
          {phase}
        </div>
      )}
    </div>
  );
}

export function QueueView({
  jobs,
  hardwareData,
  onRefresh,
  onCloneToComposer,
  onOpenRun,
}: QueueViewProps) {
  // The API lists jobs newest first, but workers take the highest priority and
  // then the lowest position. Show queued rows in that order so the arrows match.
  const queuedJobs = jobs
    .filter((j) => j.status === 'queued')
    .sort((a, b) => b.priority - a.priority || a.position - b.position);
  let nextQueued = 0;
  const rows = jobs.map((j) => (j.status === 'queued' ? queuedJobs[nextQueued++] : j));

  const [selectedJobId, setSelectedJobId] = useState<string | null>(
    () => jobs.find((j) => j.status === 'running')?.id ?? rows[0]?.id ?? null,
  );
  const [cancelTarget, setCancelTarget] = useState<JobSummary | null>(null);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  const hw = hardwareData?.hardware;
  const leases = hardwareData?.leases ?? [];
  const paused = hardwareData?.paused ?? false;

  const selectedJob = jobs.find((j) => j.id === selectedJobId) ?? rows[0] ?? null;

  const leasedGpuCount = new Set(leases.flatMap((l) => l.gpu_uuids)).size;
  const leasedPorts = leases
    .map((l) => l.server_port)
    .filter((p): p is number => typeof p === 'number');
  const leasedSubnets = leases.reduce((acc, l) => acc + (l.docker_subnets || 0), 0);

  async function handlePauseToggle() {
    setBusyAction('queue-toggle');
    setActionError(null);
    try {
      if (paused) await resumeQueue();
      else await pauseQueue();
      onRefresh();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Queue toggle failed');
    } finally {
      setBusyAction(null);
    }
  }

  async function handleMoveQueued(jobId: string, dir: -1 | 1) {
    const ids = queuedJobs.map((j) => j.id);
    const idx = ids.indexOf(jobId);
    const swap = idx + dir;
    if (idx < 0 || swap < 0 || swap >= ids.length) return;
    [ids[idx], ids[swap]] = [ids[swap], ids[idx]];
    setBusyAction(`reorder-${jobId}`);
    setActionError(null);
    try {
      await reorderJobs(ids);
      onRefresh();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Reorder failed');
    } finally {
      setBusyAction(null);
    }
  }

  async function handleConfirmCancel() {
    if (!cancelTarget) return;
    const targetId = cancelTarget.id;
    setBusyAction(`cancel-${targetId}`);
    setActionError(null);
    try {
      await cancelJob(targetId);
      setCancelTarget(null);
      onRefresh();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Cancel failed');
    } finally {
      setBusyAction(null);
    }
  }

  async function handleCloneEdit(jobId: string) {
    setBusyAction(`clone-${jobId}`);
    setActionError(null);
    try {
      const res = await cloneJobSpec(jobId);
      onCloneToComposer(res.spec);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Clone failed');
    } finally {
      setBusyAction(null);
    }
  }

  async function handleCloneEnqueue(jobId: string) {
    setBusyAction(`rerun-${jobId}`);
    setActionError(null);
    try {
      const created = await cloneAndEnqueueJob(jobId);
      setSelectedJobId(created.id);
      onRefresh();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Re-enqueue failed');
    } finally {
      setBusyAction(null);
    }
  }

  return (
    <div className="space-y-4">
      {/* Live Hardware & Lease Telemetry Bar */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
        <div className="panel-surface rounded-md p-3.5 flex items-center justify-between gap-3">
          <div className="min-w-0">
            <div className="text-[10px] font-mono uppercase tracking-wider text-[var(--ink-secondary)]">
              GPU Lease Allocation
            </div>
            <div className="text-sm font-mono font-semibold mt-0.5">
              {leasedGpuCount} leased · {hw ? `${hw.gpus_idle}/${hw.gpus} idle` : '—'}
            </div>
          </div>
          <Cpu className="w-5 h-5 text-[var(--accent)] shrink-0" />
        </div>

        <div className="panel-surface rounded-md p-3.5 flex items-center justify-between gap-3">
          <div className="min-w-0">
            <div className="text-[10px] font-mono uppercase tracking-wider text-[var(--ink-secondary)]">
              Active Server Ports (GBENCH_SERVER_PORT)
            </div>
            <div className="text-sm font-mono font-semibold mt-0.5">
              {leasedPorts.length > 0 ? leasedPorts.join(', ') : 'None active'}
            </div>
          </div>
          <Server className="w-5 h-5 text-[var(--accent)] shrink-0" />
        </div>

        <div className="panel-surface rounded-md p-3.5 flex items-center justify-between gap-3">
          <div className="min-w-0">
            <div className="text-[10px] font-mono uppercase tracking-wider text-[var(--ink-secondary)]">
              Docker Network Pool Budget
            </div>
            <div className="text-sm font-mono font-semibold mt-0.5">
              {hw?.docker_networks
                ? `${leasedSubnets} leased · ${hw.docker_networks.free}/${hw.docker_networks.capacity} free`
                : hw?.docker
                  ? `${leasedSubnets} leased`
                  : 'Docker unavailable'}
            </div>
          </div>
          <Network className="w-5 h-5 text-[var(--accent)] shrink-0" />
        </div>
      </div>

      {/* Queue Intake Controls */}
      <div className="panel-surface rounded-md px-4 py-2.5 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-3">
          <span className="text-xs font-semibold">Managed Worker Queue</span>
          <span className="text-[11px] font-mono text-[var(--ink-secondary)]">
            {jobs.length} total · {jobs.filter((j) => j.status === 'running').length} running ·{' '}
            {queuedJobs.length} queued
          </span>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={busyAction === 'queue-toggle'}
            onClick={handlePauseToggle}
            className={`px-3 py-1.5 rounded text-xs font-mono font-medium border flex items-center gap-1.5 cursor-pointer ${
              paused
                ? 'bg-[var(--emerald-soft)] text-[var(--emerald)] border-[var(--emerald)]/40'
                : 'bg-[var(--amber-soft)] text-[var(--amber)] border-[var(--amber)]/40'
            }`}
          >
            {paused ? <Play className="w-3.5 h-3.5" /> : <Pause className="w-3.5 h-3.5" />}
            <span>{paused ? 'Resume Intake' : 'Pause Intake'}</span>
          </button>
          <button
            type="button"
            onClick={onRefresh}
            className="px-2.5 py-1.5 rounded text-xs font-mono panel-elevated hover:border-[var(--border-strong)] flex items-center gap-1 cursor-pointer"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            <span>Refresh</span>
          </button>
        </div>
      </div>

      {actionError && (
        <div className="p-2.5 rounded bg-[var(--crimson-soft)] border border-[var(--crimson)]/30 text-xs font-mono text-[var(--crimson)]">
          {actionError}
        </div>
      )}

      {/* Jobs Table + Live Telemetry Split */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-start">
        <div className="xl:col-span-7 min-w-0 panel-surface rounded-md overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-xs border-collapse">
              <thead>
                <tr className="border-b border-[var(--border-hairline)] text-[10px] font-mono uppercase text-[var(--ink-secondary)] bg-[var(--bg-elevated)]/40">
                  <th className="text-left py-2.5 px-3">Job / Target</th>
                  <th className="text-left py-2.5 px-2">Mode</th>
                  <th className="text-left py-2.5 px-2">Status</th>
                  <th className="text-left py-2.5 px-2">Lease</th>
                  <th className="text-right py-2.5 px-3">Actions</th>
                </tr>
              </thead>
              <tbody>
                {jobs.length === 0 ? (
                  <tr>
                    <td
                      colSpan={5}
                      className="py-10 text-center text-xs font-mono text-[var(--ink-secondary)]"
                    >
                      No jobs in queue. Compose a benchmark run in the Composer tab.
                    </td>
                  </tr>
                ) : (
                  rows.map((job) => {
                    const selected = selectedJob?.id === job.id;
                    const qIdx = queuedJobs.findIndex((q) => q.id === job.id);
                    return (
                      <tr
                        key={job.id}
                        onClick={() => setSelectedJobId(job.id)}
                        className={`border-b border-[var(--border-hairline)]/60 cursor-pointer transition-colors ${
                          selected
                            ? 'bg-[var(--accent-soft)]/60'
                            : 'hover:bg-[var(--bg-elevated)]/40'
                        }`}
                      >
                        <td className="py-2.5 px-3">
                          <div className="max-w-[220px]">
                            <div className="font-mono font-semibold text-[11px] truncate">
                              {job.id}
                            </div>
                            <div className="font-mono text-[11px] text-[var(--ink-secondary)] truncate">
                              {job.spec.models.join(', ') || job.spec.remote_endpoint || 'auto'}
                            </div>
                            {job.error && (
                              <div className="text-[10px] font-mono text-[var(--rose)] truncate mt-0.5">
                                {job.error}
                              </div>
                            )}
                          </div>
                        </td>
                        <td className="py-2.5 px-2 font-mono text-[11px]">{job.mode}</td>
                        <td className="py-2.5 px-2 space-y-1">
                          <JobStatusBadge job={job} />
                          <JobProgressBlock job={job} />
                          {job.gcs_status && job.gcs_status !== 'none' && (
                            <div
                              className={`text-[10px] font-mono max-w-[260px] truncate ${
                                job.gcs_error ? 'text-[var(--rose)]' : 'text-[var(--ink-secondary)]'
                              }`}
                              title={job.gcs_error ?? job.gcs_uri ?? undefined}
                            >
                              GCS: {job.gcs_status}
                              {job.gcs_error ? ` (${job.gcs_error})` : ''}
                            </div>
                          )}
                        </td>
                        <td className="py-2.5 px-2 font-mono text-[10px] text-[var(--ink-secondary)] whitespace-nowrap">
                          {job.lease ? (
                            <div>
                              <div>
                                {job.lease.gpu_uuids.length > 0
                                  ? `${job.lease.gpu_uuids.length} GPU`
                                  : 'remote'}
                              </div>
                              {job.lease.server_port && <div>:{job.lease.server_port}</div>}
                            </div>
                          ) : (
                            '—'
                          )}
                        </td>
                        <td
                          className="py-2.5 px-3 text-right"
                          onClick={(e) => e.stopPropagation()}
                        >
                          <div className="inline-flex items-center gap-1">
                            {job.status === 'queued' && (
                              <>
                                <button
                                  type="button"
                                  disabled={qIdx <= 0}
                                  onClick={() => handleMoveQueued(job.id, -1)}
                                  className="p-1 rounded panel-elevated disabled:opacity-30 cursor-pointer"
                                  title="Move up in queue"
                                  aria-label="Move job up"
                                >
                                  <ArrowUp className="w-3 h-3" />
                                </button>
                                <button
                                  type="button"
                                  disabled={qIdx === -1 || qIdx >= queuedJobs.length - 1}
                                  onClick={() => handleMoveQueued(job.id, 1)}
                                  className="p-1 rounded panel-elevated disabled:opacity-30 cursor-pointer"
                                  title="Move down in queue"
                                  aria-label="Move job down"
                                >
                                  <ArrowDown className="w-3 h-3" />
                                </button>
                              </>
                            )}
                            {(job.status === 'queued' || job.status === 'running') && (
                              <button
                                type="button"
                                onClick={() => setCancelTarget(job)}
                                className="p-1 rounded panel-elevated text-[var(--rose)] hover:border-[var(--rose)] cursor-pointer"
                                title="Cancel job"
                                aria-label="Cancel job"
                              >
                                <Square className="w-3 h-3 fill-current" />
                              </button>
                            )}
                            <button
                              type="button"
                              onClick={() => handleCloneEdit(job.id)}
                              className="px-1.5 py-1 rounded text-[10px] font-mono panel-elevated hover:border-[var(--border-strong)] cursor-pointer"
                              title="Clone parameters into Composer"
                            >
                              Edit
                            </button>
                            <button
                              type="button"
                              onClick={() => handleCloneEnqueue(job.id)}
                              className="p-1 rounded panel-elevated hover:border-[var(--border-strong)] cursor-pointer"
                              title="Clone & immediately re-enqueue"
                              aria-label="Clone and enqueue"
                            >
                              <CopyPlus className="w-3 h-3" />
                            </button>
                            {job.run_id && (
                              <button
                                type="button"
                                onClick={() => onOpenRun(job.run_id!)}
                                className="px-2 py-1 rounded text-[10px] font-mono panel-elevated border border-[var(--border-hairline)] text-[var(--ink-primary)] hover:border-[var(--accent)] hover:text-[var(--accent)] inline-flex items-center gap-1 cursor-pointer transition-colors"
                                title={`Open run ${job.run_id}`}
                              >
                                <span>Results</span>
                                <ExternalLink className="w-3 h-3" />
                              </button>
                            )}
                          </div>
                        </td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>
        </div>

        <div className="xl:col-span-5 min-w-0">
          <LogViewer job={selectedJob} onOpenRun={onOpenRun} />
        </div>
      </div>

      {/* Modal Confirmation for Cancel (never window.confirm) */}
      {cancelTarget && (
        <div
          className="fixed inset-0 z-50 bg-black/60 flex items-center justify-center p-4"
          role="dialog"
          aria-modal="true"
          aria-labelledby="cancel-dialog-title"
        >
          <div className="panel-surface rounded-md max-w-md w-full max-h-[90vh] overflow-y-auto p-5 space-y-4 shadow-xl">
            <div className="flex items-start gap-3">
              <AlertTriangle className="w-5 h-5 text-[var(--rose)] shrink-0 mt-0.5" />
              <div className="min-w-0">
                <h3 id="cancel-dialog-title" className="text-sm font-semibold">
                  Cancel {cancelTarget.status === 'running' ? 'Running' : 'Queued'} Job?
                </h3>
                <p className="text-xs text-[var(--ink-secondary)] mt-1">
                  Job <code className="font-mono text-[var(--ink-primary)] break-all">{cancelTarget.id}</code>{' '}
                  {cancelTarget.status === 'running'
                    ? 'will receive SIGTERM (and SIGKILL after grace period) across its process group, and its GPU/port leases will be released.'
                    : 'will be removed from the pending queue.'}
                </p>
              </div>
            </div>
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setCancelTarget(null)}
                className="px-3 py-1.5 rounded text-xs panel-elevated cursor-pointer"
              >
                Keep Job
              </button>
              <button
                type="button"
                disabled={busyAction === `cancel-${cancelTarget.id}`}
                onClick={handleConfirmCancel}
                className="px-3 py-1.5 rounded text-xs font-semibold bg-[var(--crimson)] text-white hover:opacity-90 disabled:opacity-50 cursor-pointer"
              >
                {busyAction === `cancel-${cancelTarget.id}`
                  ? 'Cancelling…'
                  : 'Confirm Cancel'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
