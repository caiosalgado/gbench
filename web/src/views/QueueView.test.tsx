// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import * as client from '../api/client';
import type { JobSummary } from '../types/gbench';
import { QueueView } from './QueueView';

vi.mock('../api/client', () => ({
  cancelJob: vi.fn(),
  cloneAndEnqueueJob: vi.fn(),
  cloneJobSpec: vi.fn(),
  pauseQueue: vi.fn(),
  reorderJobs: vi.fn().mockResolvedValue({ queued: [] }),
  resumeQueue: vi.fn(),
}));

vi.mock('../components/LogViewer', () => ({
  LogViewer: ({ job }: { job: JobSummary | null }) => <div data-testid="log-job">{job?.id}</div>,
}));

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

function makeJob(id: string, overrides: Partial<JobSummary> = {}): JobSummary {
  return {
    id,
    status: 'queued',
    priority: 0,
    position: 1,
    mode: 'evals',
    spec: { models: ['m'] },
    error: null,
    run_id: null,
    gcs_status: null,
    lease: null,
    progress: null,
    ...overrides,
  } as JobSummary;
}

function renderQueue(jobs: JobSummary[]) {
  render(
    <QueueView
      jobs={jobs}
      hardwareData={null}
      onRefresh={vi.fn()}
      onCloneToComposer={vi.fn()}
      onOpenRun={vi.fn()}
    />,
  );
}

function rowOf(id: string): HTMLElement {
  return within(screen.getByRole('table')).getByText(id).closest('tr')!;
}

function shownIds(): string[] {
  return within(screen.getByRole('table'))
    .getAllByText(/^job-/)
    .map((el) => el.textContent ?? '');
}

// GET /api/jobs returns newest first, while workers take the lowest position.
const newestFirst = [
  makeJob('job-c', { position: 4 }),
  makeJob('job-b', { position: 3 }),
  makeJob('job-a', { position: 2 }),
  makeJob('job-running', { status: 'running', position: 1 }),
];

describe('QueueView reordering', () => {
  it('lists queued jobs in the order they will run and leaves other rows in place', () => {
    renderQueue(newestFirst);
    expect(shownIds()).toEqual(['job-a', 'job-b', 'job-c', 'job-running']);
  });

  it('sorts by priority before position', () => {
    renderQueue([
      makeJob('job-b', { position: 2, priority: 5 }),
      makeJob('job-c', { position: 3 }),
      makeJob('job-a', { position: 1 }),
    ]);
    expect(shownIds()).toEqual(['job-b', 'job-a', 'job-c']);
  });

  it('moves a job one place earlier or later in the run order', async () => {
    renderQueue(newestFirst);
    fireEvent.click(within(rowOf('job-b')).getByRole('button', { name: 'Move job up' }));
    await waitFor(() => {
      expect(client.reorderJobs).toHaveBeenLastCalledWith(['job-b', 'job-a', 'job-c']);
    });

    fireEvent.click(within(rowOf('job-b')).getByRole('button', { name: 'Move job down' }));
    await waitFor(() => {
      expect(client.reorderJobs).toHaveBeenLastCalledWith(['job-a', 'job-c', 'job-b']);
    });
  });

  it('disables moving up for the next job to run and down for the last', () => {
    renderQueue(newestFirst);
    const up = (id: string) =>
      within(rowOf(id)).getByRole('button', { name: 'Move job up' }) as HTMLButtonElement;
    const down = (id: string) =>
      within(rowOf(id)).getByRole('button', { name: 'Move job down' }) as HTMLButtonElement;
    expect(up('job-a').disabled).toBe(true);
    expect(down('job-a').disabled).toBe(false);
    expect(up('job-c').disabled).toBe(false);
    expect(down('job-c').disabled).toBe(true);
  });

  it('opens the log of the next job to run when nothing is running', () => {
    renderQueue(newestFirst.slice(0, 3));
    expect(screen.getByTestId('log-job').textContent).toBe('job-a');
  });
});
