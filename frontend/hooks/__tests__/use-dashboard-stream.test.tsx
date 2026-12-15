import { act, render, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { LiveSurface } from '@/components/dashboards/tiles/live-surface'
import { TableView } from '@/components/dashboards/tiles/table-view'
import { parseDashboardSSEFrames, useDashboardStream } from '@/hooks/use-dashboard-stream'
import { PAGES_CATALOG_ID } from '@/lib/a2ui/catalog-id'
import type { DataMessage, PageMessage } from '@/lib/dashboards/types'

vi.mock('@/lib/api-client', () => ({
  apiClient: {
    getBaseUrl: () => 'http://localhost:8000',
    getAuthHeaders: vi.fn(async () => ({
      Authorization: 'Bearer test-jwt',
      'X-Workspace-Id': 'ws-test-1',
    })),
  },
}))

function makeFakeStream() {
  const encoder = new TextEncoder()
  let ctrl!: ReadableStreamDefaultController<Uint8Array>
  const stream = new ReadableStream<Uint8Array>({
    start(c) {
      ctrl = c
    },
  })
  return {
    stream,
    emit(chunk: string) {
      ctrl.enqueue(encoder.encode(chunk))
    },
    close() {
      ctrl.close()
    },
  }
}

describe('parseDashboardSSEFrames', () => {
  it('extracts id, event, JSON data, ignores keepalives, and preserves partial tail', () => {
    const raw =
      ': keepalive\r\n\r\n' +
      'id: 42\r\nevent: updateDataModel\r\ndata: {"seq":42,"messages":[{"version":"1.0"}]}\r\n\r\n' +
      'id: 43\nevent: updateDataModel\ndata: {"par'
    const { frames, rest } = parseDashboardSSEFrames(raw)
    expect(frames).toHaveLength(1)
    expect(frames[0].id).toBe('42')
    expect(frames[0].event).toBe('updateDataModel')
    expect(frames[0].data).toEqual({ seq: 42, messages: [{ version: '1.0' }] })
    expect(rest).toBe('id: 43\nevent: updateDataModel\ndata: {"par')
  })
})

describe('useDashboardStream', () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('connects with fetch auth headers, receives updateDataModel frames, and stops on revoked', async () => {
    const fake = makeFakeStream()
    const fetchMock = vi.fn(async () => new Response(fake.stream, { status: 200 }))
    vi.stubGlobal('fetch', fetchMock)

    const received: DataMessage[] = []
    const { result } = renderHook(() =>
      useDashboardStream('dash-1', true, (msg) => {
        received.push(msg)
      }),
    )

    await waitFor(() => expect(result.current.connected).toBe(true))
    expect(fetchMock).toHaveBeenCalledWith(
      'http://localhost:8000/api/dashboards/dash-1/stream',
      expect.objectContaining({
        method: 'GET',
        headers: expect.objectContaining({
          Authorization: 'Bearer test-jwt',
          'X-Workspace-Id': 'ws-test-1',
          Accept: 'text/event-stream',
        }),
      }),
    )

    act(() => {
      fake.emit(
        'id: 7\nevent: updateDataModel\ndata: {"seq":7,"messages":[{"version":"1.0","updateDataModel":{"surfaceId":"dashboard_1","path":"/feeds/cpu","value":{"status":"ok","data":{"value":0.42}}}}]}\n\n',
      )
    })

    await waitFor(() => expect(received).toHaveLength(1))
    expect(result.current.lastSeq).toBe('7')

    act(() => {
      fake.emit('event: revoked\ndata: {"reason":"access_revoked"}\n\n')
    })

    await waitFor(() => expect(result.current.revoked).toBe(true))
    expect(result.current.connected).toBe(false)
  })

  it('falls back to polling when streaming fails repeatedly', async () => {
    vi.useFakeTimers()
    const fetchMock = vi.fn(async () => new Response(null, { status: 502 }))
    vi.stubGlobal('fetch', fetchMock)

    const { result } = renderHook(() => useDashboardStream('dash-2', true))
    await act(async () => {
      await Promise.resolve()
      await Promise.resolve()
    })
    await act(async () => {
      vi.advanceTimersByTime(1100)
      await Promise.resolve()
      await Promise.resolve()
    })
    expect(result.current.fallbackToPolling).toBe(true)
    vi.useRealTimers()
  })
})

describe('TableView log presentation & PageSurface live soak', () => {
  it('renders compact monospace log rows with severity pill badges', () => {
    const { container } = render(
      <TableView
        columns={[
          { key: 'timestamp', label: 'Time' },
          { key: 'level', label: 'Level' },
          { key: 'message', label: 'Message' },
        ]}
        rows={[
          { timestamp: '2026-12-15T00:00:01Z', level: 'error', message: 'db pool exhausted' },
          { timestamp: '2026-12-15T00:00:00Z', level: 'warn', message: 'high latency' },
        ]}
        data={{ rows: [], total: 2 }}
        presentation="log"
        showsFigures={true}
      />,
    )
    expect(container.querySelector('[data-presentation="log"]')).not.toBeNull()
    expect(container.textContent).toContain('db pool exhausted')
    expect(container.textContent).toContain('error')
  })

  it('applies 60 live updateDataModel frames in-place without remounting PageSurface', async () => {
    const surfaceId = 'dashboard_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
    const makeFeedState = (val: number) => ({
      status: 'ok' as const,
      source: { kind: 'datasource' as const, connection_id: 'conn-1', engine: 'prometheus', name: 'Prom' },
      fetched_at: '2026-12-15T00:00:00Z',
      every: 10,
      error: null,
      data: { value: val },
      took_ms: 5,
      tried_at: '2026-12-15T00:00:00Z',
      describe: { asks: [], shows: 'Value.' },
    })
    const baseMsg: PageMessage = {
      version: '1.0',
      createSurface: {
        surfaceId,
        catalogId: PAGES_CATALOG_ID,
        components: [
          { id: 'root', component: 'Stack', children: ['cpu_stat'] },
          {
            id: 'cpu_stat',
            component: 'Stat',
            label: 'CPU Load',
            value: { '@path': '/feeds/cpu/data/value' },
            feed: 'cpu',
          },
        ],
        dataModel: {
          feeds: {
            cpu: makeFeedState(1),
          },
        },
      },
    }

    const tileCtx = {
      canManage: false,
      refreshing: false,
      changedIds: new Set<string>(),
      selectedId: null,
    }
    const { container, rerender } = render(
      <LiveSurface messages={[baseMsg]} data={null} tile={tileCtx} />,
    )
    await waitFor(() => expect(container.textContent).toContain('1'))
    const rootEl = container.firstElementChild
    for (let i = 2; i <= 61; i += 1) {
      const delta: DataMessage = {
        version: '1.0',
        updateDataModel: {
          surfaceId,
          path: '/feeds/cpu',
          value: makeFeedState(i),
        },
      }
      rerender(<LiveSurface messages={[baseMsg]} data={delta} tile={tileCtx} />)
    }
    expect(container.firstElementChild).toBe(rootEl)
    await waitFor(() => expect(container.textContent).toContain('61'))
  })
})
