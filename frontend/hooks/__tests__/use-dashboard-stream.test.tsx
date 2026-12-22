import { act, render, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { LiveSurface } from '@/components/dashboards/tiles/live-surface'
import { TableView } from '@/components/dashboards/tiles/table-view'
import { mergeStreamFeeds, mergedDataMessage, refreshedAtOf } from '@/hooks/use-dashboard'
import { extractUpdateMessage, parseDashboardSSEFrames, useDashboardStream } from '@/hooks/use-dashboard-stream'
import { PAGES_CATALOG_ID } from '@/lib/a2ui/catalog-id'
import { hasFigures } from '@/lib/dashboards/tile-state'
import type { DataMessage, FeedStates, PageMessage } from '@/lib/dashboards/types'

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

function makeFeedState(val: number) {
  return {
    status: 'ok' as const,
    source: { kind: 'datasource' as const, connection_id: 'conn-1', engine: 'prometheus', name: 'Prom' },
    fetched_at: '2026-12-15T00:00:00Z',
    every: 10,
    error: null,
    data: { value: val },
    took_ms: 5,
    tried_at: '2026-12-15T00:00:00Z',
    describe: { asks: [], shows: 'Value.' },
  }
}

describe('refreshedAtOf', () => {
  it('takes the latest fetched_at of the tool and datasource feeds, so a snapshot of stored figures is not fresh', () => {
    const older = { ...makeFeedState(1), fetched_at: '2026-12-15T00:00:00Z' }
    const newer = { ...makeFeedState(2), fetched_at: '2026-12-15T00:05:00Z' }
    const core = {
      ...makeFeedState(3),
      source: { kind: 'automatos' as const, read: 'board.stats', name: 'Board' },
      fetched_at: '2026-12-22T09:00:00Z',
    }
    const snapshot: DataMessage = {
      version: '1.0',
      updateDataModel: { surfaceId: 's', path: '/feeds', value: { cpu: older, mem: newer } },
    }
    const merged = mergeStreamFeeds({ board: core }, snapshot)

    expect(refreshedAtOf(merged)).toBe('2026-12-15T00:05:00Z')
    expect(refreshedAtOf({ board: core })).toBeNull()
    expect(refreshedAtOf({ cpu: { ...older, fetched_at: null } })).toBeNull()
  })
})

describe('parseDashboardSSEFrames & validation', () => {
  it('extracts id, event, JSON data, ignores keepalives, preserves events after comment lines, and keeps partial tail', () => {
    const raw =
      ': keepalive\r\n\r\n' +
      ': comment before event\r\nid: 42\r\nevent: updateDataModel\r\ndata: {"seq":42,"messages":[{"version":"1.0"}]}\r\n\r\n' +
      'id: 43\nevent: updateDataModel\ndata: {"par'
    const { frames, rest } = parseDashboardSSEFrames(raw)
    expect(frames).toHaveLength(1)
    expect(frames[0].id).toBe('42')
    expect(frames[0].event).toBe('updateDataModel')
    expect(frames[0].data).toEqual({ seq: 42, messages: [{ version: '1.0' }] })
    expect(rest).toBe('id: 43\nevent: updateDataModel\ndata: {"par')
  })

  it('rejects malformed updateDataModel payloads and prototype-polluting feed keys', () => {
    expect(extractUpdateMessage({ messages: [{ updateDataModel: null }] })).toBeNull()
    expect(extractUpdateMessage({ version: '1.0', updateDataModel: { surfaceId: 's', path: '/other', value: {} } })).toBeNull()
    expect(extractUpdateMessage({ version: '1.0', updateDataModel: { surfaceId: 's', path: '/feeds/cpu', value: 'bad' } })).toBeNull()

    const base: FeedStates = { cpu: makeFeedState(1) }
    const badProto: DataMessage = {
      version: '1.0',
      updateDataModel: { surfaceId: 's', path: '/feeds/__proto__', value: makeFeedState(99) },
    }
    const badNested: DataMessage = {
      version: '1.0',
      updateDataModel: { surfaceId: 's', path: '/feeds/a/b', value: makeFeedState(99) },
    }
    expect(mergeStreamFeeds(base, badProto)).toBe(base)
    expect(mergeStreamFeeds(base, badNested)).toBe(base)
  })

  it('treats Prometheus series payloads as valid figures in hasFigures', () => {
    expect(hasFigures({ series: [{ label: 'api', points: [{ x: '00:00', y: 12 }] }] })).toBe(true)
    expect(hasFigures({ series: [] })).toBe(false)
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
      }, 'ws-test-1'),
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

  it('falls back to polling when streaming fails repeatedly and resets state on dashboard switch', async () => {
    vi.useFakeTimers()
    const fetchMock = vi.fn(async () => new Response(null, { status: 502 }))
    vi.stubGlobal('fetch', fetchMock)

    const { result, rerender } = renderHook(
      ({ id }) => useDashboardStream(id, true, undefined, 'ws-1'),
      { initialProps: { id: 'dash-2' } },
    )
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

    rerender({ id: 'dash-3' })
    expect(result.current.fallbackToPolling).toBe(false)
    expect(result.current.revoked).toBe(false)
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

  it('applies 180 live frames and multi-feed bursts in-place without remounting or clobbering sibling tool feeds', async () => {
    const surfaceId = 'dashboard_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
    const toolFeed = {
      status: 'ok' as const,
      source: { kind: 'tool' as const, app: 'Shop', name: 'Orders' },
      fetched_at: '2026-12-15T00:00:00Z',
      every: 3600,
      error: null,
      data: { value: 999 },
      took_ms: 40,
      tried_at: '2026-12-15T00:00:00Z',
      describe: { asks: [], shows: 'Orders.' },
    }
    const initialFeeds: FeedStates = {
      cpu: makeFeedState(1),
      mem: makeFeedState(10),
      orders: toolFeed,
    }
    const baseMsg: PageMessage = {
      version: '1.0',
      createSurface: {
        surfaceId,
        catalogId: PAGES_CATALOG_ID,
        components: [
          { id: 'root', component: 'Stack', children: ['cpu_stat', 'mem_stat', 'orders_stat'] },
          { id: 'cpu_stat', component: 'Stat', label: 'CPU Load', value: { '@path': '/feeds/cpu/data/value' }, feed: 'cpu' },
          { id: 'mem_stat', component: 'Stat', label: 'Memory', value: { '@path': '/feeds/mem/data/value' }, feed: 'mem' },
          { id: 'orders_stat', component: 'Stat', label: 'Orders', value: { '@path': '/feeds/orders/data/value' }, feed: 'orders' },
        ],
        dataModel: { feeds: initialFeeds },
      },
    }

    const tileCtx = {
      canManage: false,
      refreshing: false,
      changedIds: new Set<string>(),
      selectedId: null,
    }
    const { container, rerender } = render(<LiveSurface messages={[baseMsg]} data={null} tile={tileCtx} />)
    await waitFor(() => expect(container.textContent).toContain('999'))
    const rootEl = container.firstElementChild

    let accumulated: FeedStates = initialFeeds
    for (let i = 2; i <= 181; i += 1) {
      const cpuDelta: DataMessage = {
        version: '1.0',
        updateDataModel: { surfaceId, path: '/feeds/cpu', value: makeFeedState(i) },
      }
      const memDelta: DataMessage = {
        version: '1.0',
        updateDataModel: { surfaceId, path: '/feeds/mem', value: makeFeedState(i + 1000) },
      }
      accumulated = mergeStreamFeeds(accumulated, cpuDelta)
      accumulated = mergeStreamFeeds(accumulated, memDelta)
      const merged = mergedDataMessage(surfaceId, accumulated)
      rerender(<LiveSurface messages={[baseMsg]} data={merged} tile={tileCtx} />)
    }

    expect(container.firstElementChild).toBe(rootEl)
    await waitFor(() => {
      expect(container.textContent).toContain('181')
      expect(container.textContent).toContain('1,181')
      expect(container.textContent).toContain('999')
    })
  })
})
