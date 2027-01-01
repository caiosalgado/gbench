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

import { cleanup, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { compareRuns } from '../api/client';
import type { RunDetail, SummaryRecord } from '../types/gbench';
import { CompareView } from './CompareView';

vi.mock('../api/client', () => ({ compareRuns: vi.fn() }));

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

function run(id: string, models: SummaryRecord[], failures: SummaryRecord[] = []): RunDetail {
  return {
    run_id: id, source: 'local', local_path: null, gcs_prefix: null, host: null,
    started_at: '2026-01-01T00:00:00Z', gbench_commit: null, models: ['M'],
    tags: [], benchmark_mode: null, metadata: null, results: [], files: [],
    summary: { models, failures },
  };
}

function throughput(inputLength: number, tps: number, extra: SummaryRecord = {}): SummaryRecord {
  return {
    benchmark_type: 'throughput', model_short: 'M', batch_size: 'N/A',
    input_length: inputLength, output_length: 512, output_tokens_per_second_mean: tps,
    ...extra,
  };
}

function serving(batchSize: number, tps: number, extra: SummaryRecord = {}): SummaryRecord {
  return {
    benchmark_type: 'serving', model_short: 'M', batch_size: batchSize,
    output_throughput_mean: tps, ...extra,
  };
}

/** The [configuration, first run, second run] text of every performance row. */
async function perfRows(first: RunDetail, second: RunDetail): Promise<string[][]> {
  const runs = [first, second];
  vi.mocked(compareRuns).mockResolvedValue({
    runs, comparable: true, scaffold_ids: [], divergences: [],
  });
  render(
    <CompareView
      availableRuns={runs}
      selectedRunIds={runs.map((r) => r.run_id)}
      onChangeRunIds={vi.fn()}
      onOpenRun={vi.fn()}
    />,
  );
  const title = await screen.findByText('Serving & Throughput Comparison');
  const rows = title.closest('.panel-surface')!.querySelectorAll('tbody tr');
  return Array.from(rows, (row) => {
    const [config, ...cells] = Array.from(row.children);
    return [
      config.lastElementChild!.textContent!,
      ...cells.map((cell) => (cell.firstElementChild ?? cell).textContent!),
    ];
  });
}

describe('CompareView performance rows', () => {
  it('compares each throughput length on its own row, shortest first', async () => {
    expect(await perfRows(
      run('first', [throughput(2048, 900), throughput(128, 5000)]),
      run('second', [throughput(2048, 600), throughput(128, 5100)]),
    )).toEqual([
      ['M · in128 / out512', '5000.0 tok/s', '5100.0 tok/s(+100.0)'],
      ['M · in2048 / out512', '900.0 tok/s', '600.0 tok/s(-300.0)'],
    ]);
  });

  it('separates throughput rows that differ only in output length', async () => {
    const records = [throughput(128, 5000), throughput(128, 4000, { output_length: 1024 })];
    expect((await perfRows(run('first', records), run('second', records))).map((r) => r[0]))
      .toEqual(['M · in128 / out512', 'M · in128 / out1024']);
  });

  it('shows a failed throughput length next to the result it is compared with', async () => {
    expect(await perfRows(
      run('first', [throughput(128, 5000), throughput(2048, 900)]),
      run('second', [throughput(2048, 600)], [{
        benchmark_type: 'throughput', model_short: 'M', batch_size: 1,
        input_length: 128, output_length: 512, failed: true, error: 'Out of memory',
      }]),
    )).toEqual([
      ['M · in128 / out512', '5000.0 tok/s', 'FAILED'],
      ['M · in2048 / out512', '900.0 tok/s', '600.0 tok/s(-300.0)'],
    ]);
  });

  it('matches multimodal throughput by nominal input length', async () => {
    const mm = { benchmark_type: 'throughput_multimodal', multimodal: true };
    expect(await perfRows(
      run('first', [throughput(1152, 700, { ...mm, input_length_nominal: 128 })]),
      run('second', [], [{
        ...mm, model_short: 'M', batch_size: 1, input_length: 128, output_length: 512,
        failed: true, error: 'Out of memory',
      }]),
    )).toEqual([['M · in128 / out512', '700.0 tok/s', 'FAILED']]);
  });

  it('keeps matching serving by batch size, in numeric order', async () => {
    const mm = { benchmark_type: 'serving_multimodal', multimodal: true };
    const lengths = { input_length: 1152, input_length_nominal: 128, output_length: 512 };
    expect(await perfRows(
      run('first', [serving(16, 200, { ...mm, ...lengths }), serving(8, 100, { ...mm, ...lengths })]),
      run('second', [serving(8, 110, { ...mm, ...lengths })], [{
        ...mm, model_short: 'M', batch_size: 16, failed: true, error: 'Out of memory',
      }]),
    )).toEqual([
      ['M · batch 8', '100.0 tok/s', '110.0 tok/s(+10.0)'],
      ['M · batch 16', '200.0 tok/s', 'FAILED'],
    ]);
  });
});
