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

import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import * as client from '../api/client';
import type { JobSummary } from '../types/gbench';
import { LogViewer } from './LogViewer';

vi.mock('../api/client', () => ({
  fetchRunDetail: vi.fn(),
  streamJobLogs: vi.fn(),
}));

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

function makeJob(overrides: Partial<JobSummary> = {}): JobSummary {
  return {
    id: 'job-1',
    run_id: null,
    mode: 'evals',
    status: 'running',
    progress: null,
    ...overrides,
  } as JobSummary;
}

describe('LogViewer streaming reconnect & container prefix pills', () => {
  it('passes dynamic shouldReconnectOnEnd ref without clearing lines on status transition', async () => {
    vi.mocked(client.streamJobLogs).mockResolvedValue(undefined);

    const { rerender } = render(<LogViewer job={makeJob({ status: 'queued' })} />);
    expect(client.streamJobLogs).toHaveBeenCalledTimes(1);
    const capturedHandlers = vi.mocked(client.streamJobLogs).mock.calls[0][1];
    expect(capturedHandlers.shouldReconnectOnEnd?.()).toBe(true);

    act(() => {
      capturedHandlers.onLine('[worker-0] hello');
    });

    rerender(<LogViewer job={makeJob({ status: 'running' })} />);
    expect(client.streamJobLogs).toHaveBeenCalledTimes(1);
    expect(capturedHandlers.shouldReconnectOnEnd?.()).toBe(true);

    rerender(<LogViewer job={makeJob({ status: 'succeeded' })} />);
    expect(client.streamJobLogs).toHaveBeenCalledTimes(1);
    expect(capturedHandlers.shouldReconnectOnEnd?.()).toBe(false);

    fireEvent.click(screen.getByRole('tab', { name: /Raw Logs/i }));
    await waitFor(() => {
      expect(screen.getByText(/\[worker-0\] hello/)).toBeTruthy();
    });
  });

  it('auto-detects [prefix] pills when >=2 prefixes exist, composites with text filter, and resets on job switch', async () => {
    const callbacks: Array<(line: string) => void> = [];
    vi.mocked(client.streamJobLogs).mockImplementation(async (_id, handlers) => {
      callbacks.push(handlers.onLine);
    });

    const { rerender } = render(<LogViewer job={makeJob({ id: 'job-a' })} />);
    fireEvent.click(screen.getByRole('tab', { name: /Raw Logs/i }));

    act(() => {
      callbacks[0]('[gbench-shard] starting');
      callbacks[0]('[gbench-shard] error: timeout');
      callbacks[0]('[sidecar] ready');
      callbacks[0]('unprefixed line');
    });

    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'All (4)' })).toBeTruthy();
    });
    expect(screen.getByRole('button', { name: 'gbench-shard (2)' })).toBeTruthy();
    expect(screen.getByRole('button', { name: 'sidecar (1)' })).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: 'gbench-shard (2)' }));
    const pre = document.querySelector('pre');
    expect(pre?.textContent).toContain('[gbench-shard] starting');
    expect(pre?.textContent).toContain('[gbench-shard] error: timeout');
    expect(pre?.textContent).not.toContain('[sidecar] ready');
    expect(pre?.textContent).not.toContain('unprefixed line');

    fireEvent.change(screen.getByPlaceholderText('Filter log…'), {
      target: { value: 'error' },
    });
    expect(pre?.textContent).toContain('[gbench-shard] error: timeout');
    expect(pre?.textContent).not.toContain('[gbench-shard] starting');

    // Switching jobs aborts old stream, resets lines, and resets selected prefix pill.
    rerender(<LogViewer job={makeJob({ id: 'job-b' })} />);
    act(() => {
      callbacks[1]('[alpha] line1');
      callbacks[1]('[beta] line2');
    });
    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'All (2)' }).getAttribute('aria-pressed')).toBe('true');
    });
  });

  it('hides prefix pills when fewer than 2 distinct prefixes exist', async () => {
    let onLine: ((line: string) => void) | null = null;
    vi.mocked(client.streamJobLogs).mockImplementation(async (_id, handlers) => {
      onLine = handlers.onLine;
    });

    render(<LogViewer job={makeJob()} />);
    fireEvent.click(screen.getByRole('tab', { name: /Raw Logs/i }));
    act(() => {
      onLine?.('[only-one] hello');
      onLine?.('[only-one] world');
    });

    await waitFor(() => {
      expect(document.querySelector('pre')?.textContent).toContain('[only-one] hello');
    });
    expect(screen.queryByRole('button', { name: /^All \(/ })).toBeNull();
  });
});
