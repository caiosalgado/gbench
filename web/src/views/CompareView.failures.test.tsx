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

import { cleanup, isInaccessible, render, screen, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { compareRuns } from '../api/client';
import type { FailureDetail, RunDetail } from '../types/gbench';
import { CompareView } from './CompareView';

vi.mock('../api/client', () => ({ compareRuns: vi.fn() }));

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

function run(id: string): RunDetail {
  return {
    run_id: id, source: 'local', local_path: null, gcs_prefix: null, host: null,
    started_at: '2026-01-01T00:00:00Z', gbench_commit: null, models: ['M'],
    tags: [], benchmark_mode: null, metadata: null, results: [], files: [], summary: null,
  };
}

async function showFailures(
  format: string | null,
  failures: Record<string, FailureDetail>,
  model: string | null = 'M',
) {
  const runs = [run('first'), run('second')];
  vi.mocked(compareRuns).mockResolvedValue({
    runs, comparable: false, scaffold_ids: [], divergences: ['failed_record'],
    failure_diffs: [{
      benchmark_type: 'eval', eval_name: 'arc_easy', model, format,
      statuses: { first: failures.first ? 'failed' : 'completed', second: 'failed' },
      failures,
    }],
  });
  render(
    <CompareView
      availableRuns={runs}
      selectedRunIds={runs.map((r) => r.run_id)}
      onChangeRunIds={vi.fn()}
      onOpenRun={vi.fn()}
    />,
  );

  const heading = await screen.findByText('Configuration failures:');
  return within(heading.parentElement!);
}

describe('CompareView configuration failures', () => {
  it.each([
    ['remote-endpoint', 'M', 'hf', 'M (hf) · '],
    ['hf', 'M', 'hf', ''],
    ['remote-endpoint', 'N', 'hf', 'N (hf) · '],
    [null, 'M', 'hf', 'M (hf) · '],
    ['hf', 'M', null, ''],
    ['hf', 'N', null, 'N · '],
    ['hf', null, 'remote-endpoint', 'remote-endpoint · '],
    ['hf', null, null, ''],
  ] as const)('compares M (%s) with %s (%s)', async (header, model, format, label) => {
    const error = 'Server did not start';
    const panel = await showFailures(header, { second: { model, format, status: 'error', error } });
    expect(screen.getByRole('button', { name: 'second' })).toBeTruthy();
    expect(panel.getByText(`arc_easy · M${header ? ` (${header})` : ''}`)).toBeTruthy();
    expect(panel.getByText('second: failed')).toBeTruthy();
    const detail = panel.getByText(`second (error): ${label}${error}`);
    expect(isInaccessible(detail)).toBe(false);
  });

  it('shows the format when the header has no model label', async () => {
    const panel = await showFailures('hf', {
      second: { format: 'hf', status: 'error', error: 'Startup failed' },
    }, null);
    expect(panel.getByText('second (error): hf · Startup failed')).toBeTruthy();
  });

  it.each([
    ['hf', 'remote-endpoint'],
    ['remote-endpoint', 'hf'],
  ])('identifies both failures with %s first', async (first, second) => {
    const panel = await showFailures(first, {
      first: { model: 'M', format: first, status: 'error', error: 'First error' },
      second: { model: 'M', format: second, status: 'error', error: 'Second error' },
    });
    expect(panel.getByText('first (error): First error')).toBeTruthy();
    expect(panel.getByText(`second (error): M (${second}) · Second error`)).toBeTruthy();
  });
});
