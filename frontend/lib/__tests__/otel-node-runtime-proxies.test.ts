// @vitest-environment node
/**
 * #1094: the chat and workflow-stream proxy routes run on the Node runtime with
 * dynamic rendering disabled so OpenTelemetry (`lib/otel/node.ts`) traces them
 * and propagates `traceparent` to the API while streaming responses stay intact.
 */
import { createServer, type Server } from 'node:http'
import type { AddressInfo } from 'node:net'

import { trace, type ProxyTracerProvider } from '@opentelemetry/api'
import { InMemorySpanExporter, type NodeTracerProvider } from '@opentelemetry/sdk-trace-node'
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi, type Mock } from 'vitest'

import { startTracing, stopTracing } from '@/lib/otel/node'

const STREAM_HEADERS = {
  'content-type': 'text/plain; charset=utf-8',
  'cache-control': 'no-cache, no-store, must-revalidate',
  'x-accel-buffering': 'no',
  'x-vercel-ai-data-stream': 'v1',
}

type FetchMock = Mock<(url: string, init?: RequestInit) => Promise<Response>>

function chunkedStream(chunks: string[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder()
  return new ReadableStream({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(encoder.encode(chunk))
      }
      controller.close()
    },
  })
}

async function readChunks(body: ReadableStream<Uint8Array> | null): Promise<string[]> {
  expect(body).not.toBeNull()
  const reader = body!.getReader()
  const decoder = new TextDecoder()
  const chunks: string[] = []
  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    chunks.push(decoder.decode(value, { stream: true }))
  }
  const tail = decoder.decode()
  if (tail) chunks.push(tail)
  return chunks
}

function lowerHeaders(headers: HeadersInit | undefined): Record<string, string> {
  if (!headers) return {}
  if (headers instanceof Headers) return Object.fromEntries(headers.entries())
  const entries = Array.isArray(headers) ? headers : Object.entries(headers)
  return Object.fromEntries(entries.map(([key, value]) => [key.toLowerCase(), String(value)]))
}

describe('proxy route runtime config and forwarding (#1094)', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
    vi.unstubAllEnvs()
    vi.restoreAllMocks()
  })

  it('exports nodejs runtime and force-dynamic from /api/chat', async () => {
    const route = await import('@/app/api/chat/route')
    expect(route.runtime).toBe('nodejs')
    expect(route.dynamic).toBe('force-dynamic')
  })

  it('exports nodejs runtime and force-dynamic from /api/workflows/stream', async () => {
    const route = await import('@/app/api/workflows/stream/route')
    expect(route.runtime).toBe('nodejs')
    expect(route.dynamic).toBe('force-dynamic')
  })

  it('streams /api/chat POST body and forwards request and routing headers', async () => {
    const chunks = ['0:"hello "\n', '0:"world"\n']
    const payload = JSON.stringify({ messages: [] })
    const fetchMock: FetchMock = vi.fn(async () =>
      new Response(chunkedStream(chunks), {
        status: 200,
        headers: {
          'x-routing-agent-id': 'agent-1',
          'x-routing-confidence': '0.92',
          'x-routing-type': 'direct',
          'x-routing-reasoning': 'matched',
          'x-routing-request-id': 'req-42',
        },
      }),
    )
    vi.stubGlobal('fetch', fetchMock)

    const { POST } = await import('@/app/api/chat/route')
    const response = await POST(
      new Request('http://localhost:3000/api/chat', {
        method: 'POST',
        body: payload,
        headers: {
          'Content-Type': 'application/json',
          Authorization: 'Bearer test-jwt',
          'x-api-key': 'test-key',
          'x-workspace-id': 'ws-9',
        },
      }) as never,
    )

    expect(fetchMock).toHaveBeenCalledTimes(1)
    const [targetUrl, init] = fetchMock.mock.calls[0]
    expect(String(targetUrl)).toMatch(/\/api\/chat$/)
    expect(init?.method).toBe('POST')
    expect(init?.body).toBe(payload)
    expect(lowerHeaders(init?.headers)).toMatchObject({
      'content-type': 'application/json',
      accept: 'text/plain',
      authorization: 'Bearer test-jwt',
      'x-api-key': 'test-key',
      'x-workspace-id': 'ws-9',
    })

    expect(response.status).toBe(200)
    for (const [name, value] of Object.entries(STREAM_HEADERS)) {
      expect(response.headers.get(name)).toBe(value)
    }
    // chat/route.ts leaves out the hop-by-hop Connection header: on a streamed answer it ended in ECONNRESET (#2038).
    expect(response.headers.get('connection')).toBeNull()
    expect(response.headers.get('x-routing-agent-id')).toBe('agent-1')
    expect(response.headers.get('x-routing-confidence')).toBe('0.92')
    expect(response.headers.get('x-routing-type')).toBe('direct')
    expect(response.headers.get('x-routing-reasoning')).toBe('matched')
    expect(response.headers.get('x-routing-request-id')).toBe('req-42')
    expect(await readChunks(response.body)).toEqual(chunks)
  })

  it('forwards /api/chat PATCH request and returns streamed body with hardcoded application/json content-type', async () => {
    const requestPayload = JSON.stringify({ vote: 'up' })
    const responsePayload = '{"ok":true}'
    const fetchMock: FetchMock = vi.fn(async () =>
      new Response(chunkedStream([responsePayload]), {
        status: 200,
        headers: { 'Content-Type': 'text/plain' },
      }),
    )
    vi.stubGlobal('fetch', fetchMock)

    const { PATCH } = await import('@/app/api/chat/route')
    const response = await PATCH(
      new Request('http://localhost:3000/api/chat', {
        method: 'PATCH',
        body: requestPayload,
        headers: {
          'Content-Type': 'application/json',
          Authorization: 'Bearer test-jwt',
          'x-api-key': 'test-key',
          'x-workspace-id': 'ws-9',
        },
      }) as never,
    )

    expect(fetchMock).toHaveBeenCalledTimes(1)
    const [targetUrl, init] = fetchMock.mock.calls[0]
    expect(String(targetUrl)).toMatch(/\/api\/chat$/)
    expect(init?.method).toBe('PATCH')
    expect(init?.body).toBe(requestPayload)
    expect(lowerHeaders(init?.headers)).toMatchObject({
      'content-type': 'application/json',
      authorization: 'Bearer test-jwt',
      'x-api-key': 'test-key',
      'x-workspace-id': 'ws-9',
    })

    expect(response.status).toBe(200)
    // chat/route.ts intentionally sets content-type to application/json on PATCH responses.
    expect(response.headers.get('content-type')).toBe('application/json')
    expect(await readChunks(response.body)).toEqual([responsePayload])
  })

  it.each(['POST', 'GET'] as const)(
    'forwards /api/workflows/stream %s and streams response with streaming headers',
    async (method) => {
      const chunks = ['0:"step-1"\n', '0:"step-2"\n']
      const fetchMock: FetchMock = vi.fn(async () => new Response(chunkedStream(chunks), { status: 200 }))
      vi.stubGlobal('fetch', fetchMock)

      const { GET, POST } = await import('@/app/api/workflows/stream/route')
      const request =
        method === 'POST'
          ? new Request('http://localhost:3000/api/workflows/stream', {
              method: 'POST',
              body: JSON.stringify({ executionId: 7 }),
              headers: {
                'Content-Type': 'application/json',
                Authorization: 'Bearer test-jwt',
                'x-api-key': 'test-key',
                'x-workspace-id': 'ws-9',
              },
            })
          : new Request('http://localhost:3000/api/workflows/stream?executionId=7', {
              headers: {
                Authorization: 'Bearer test-jwt',
                'x-api-key': 'test-key',
                'x-workspace-id': 'ws-9',
              },
            })

      const response = await (method === 'POST' ? POST : GET)(request as never)

      expect(fetchMock).toHaveBeenCalledTimes(1)
      const [targetUrl, init] = fetchMock.mock.calls[0]
      expect(String(targetUrl)).toMatch(/\/api\/workflows\/executions\/7\/stream\/aisdk$/)
      expect(init?.method).toBe('GET')
      expect(lowerHeaders(init?.headers)).toMatchObject({
        accept: 'text/plain',
        'cache-control': 'no-cache',
        authorization: 'Bearer test-jwt',
        'x-api-key': 'test-key',
        'x-workspace-id': 'ws-9',
      })

      expect(response.status).toBe(200)
      for (const [name, value] of Object.entries(STREAM_HEADERS)) {
        expect(response.headers.get(name)).toBe(value)
      }
      expect(response.headers.get('connection')).toBe('keep-alive')
      expect(await readChunks(response.body)).toEqual(chunks)
    },
  )
})

describe('loopback tracing and incremental streaming (#1094)', () => {
  const memory = new InMemorySpanExporter()
  const received: { method: string | undefined; url: string | undefined; traceparent: string | undefined }[] = []
  let server: Server
  let base = ''
  let releaseSecondChunk: (() => void) | null = null

  beforeAll(async () => {
    server = createServer((req, res) => {
      received.push({
        method: req.method,
        url: req.url,
        traceparent: req.headers.traceparent as string | undefined,
      })
      req.resume()
      res.writeHead(200, { 'Content-Type': 'text/plain; charset=utf-8' })
      res.flushHeaders()
      res.write('0:"first"\n')
      const done = new Promise<void>((resolve) => {
        releaseSecondChunk = resolve
      })
      done.then(() => {
        if (!res.destroyed) {
          res.write('0:"second"\n')
          res.end()
        }
      })
    })
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve))
    base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`
    vi.stubEnv('BACKEND_INTERNAL_URL', base)
    vi.stubEnv('NEXT_PUBLIC_API_URL', base)
    expect(startTracing({ BACKEND_INTERNAL_URL: base, NEXT_PUBLIC_API_URL: base }, memory)).toBe(true)
    vi.resetModules()
  })

  beforeEach(() => {
    memory.reset()
    received.length = 0
    releaseSecondChunk = null
  })

  afterEach(() => {
    releaseSecondChunk?.()
    releaseSecondChunk = null
  })

  afterAll(async () => {
    await stopTracing()
    trace.disable()
    vi.unstubAllEnvs()
    vi.resetModules()
    await new Promise<void>((resolve) => server.close(() => resolve()))
  })

  async function flushSpans() {
    const provider = (trace.getTracerProvider() as ProxyTracerProvider).getDelegate() as NodeTracerProvider
    await provider.forceFlush()
    return memory.getFinishedSpans()
  }

  it('propagates traceparent, streams incrementally, and leaks no auth/cookie on /api/chat POST', async () => {
    const { POST } = await import('@/app/api/chat/route')
    const tracer = trace.getTracer('t')
    const decoder = new TextDecoder()

    const traceId = await tracer.startActiveSpan('POST /api/chat', async (span) => {
      try {
        const response = await POST(
          new Request(`${base}/api/chat`, {
            method: 'POST',
            body: JSON.stringify({ messages: [] }),
            headers: {
              'Content-Type': 'application/json',
              Authorization: 'Bearer SECRET_TOKEN',
              'x-api-key': 'SECRET_KEY',
              cookie: 'session=SECRET_COOKIE',
              'x-workspace-id': 'ws-1',
            },
          }) as never,
        )
        expect(response.status).toBe(200)
        const reader = response.body!.getReader()
        // Read before releasing the second chunk to prove unbuffered incremental streaming.
        const first = await reader.read()
        expect(first.done).toBe(false)
        expect(decoder.decode(first.value)).toBe('0:"first"\n')
        releaseSecondChunk?.()
        const second = await reader.read()
        expect(second.done).toBe(false)
        expect(decoder.decode(second.value)).toBe('0:"second"\n')
        expect((await reader.read()).done).toBe(true)
        return span.spanContext().traceId
      } finally {
        releaseSecondChunk?.()
        span.end()
      }
    })

    expect(received).toHaveLength(1)
    expect(received[0].method).toBe('POST')
    expect(received[0].url).toBe('/api/chat')
    expect(received[0].traceparent?.split('-')[1]).toBe(traceId)

    const spans = await flushSpans()
    const client = spans.find((s) => s.attributes['url.full'] === `${base}/api/chat`)
    expect(client?.spanContext().traceId).toBe(traceId)
    const serialized = JSON.stringify(spans.map((s) => [s.name, s.attributes, s.events]))
    expect(serialized).not.toContain('SECRET_TOKEN')
    expect(serialized).not.toContain('SECRET_KEY')
    expect(serialized).not.toContain('SECRET_COOKIE')
  })

  it('propagates traceparent, streams incrementally, redacts query values, and leaks no auth/cookie on /api/workflows/stream GET', async () => {
    const { GET } = await import('@/app/api/workflows/stream/route')
    const tracer = trace.getTracer('t')
    const decoder = new TextDecoder()

    const traceId = await tracer.startActiveSpan(
      'GET /api/workflows/stream?executionId=7&token=SECRET_QUERY',
      async (span) => {
        try {
          const response = await GET(
            new Request(`${base}/api/workflows/stream?executionId=7&token=SECRET_QUERY`, {
              headers: {
                Authorization: 'Bearer SECRET_TOKEN',
                'x-api-key': 'SECRET_KEY',
                cookie: 'session=SECRET_COOKIE',
                'x-workspace-id': 'ws-1',
              },
            }) as never,
          )
          expect(response.status).toBe(200)
          const reader = response.body!.getReader()
          // Read before releasing the second chunk to prove unbuffered incremental streaming.
          const first = await reader.read()
          expect(first.done).toBe(false)
          expect(decoder.decode(first.value)).toBe('0:"first"\n')
          releaseSecondChunk?.()
          const second = await reader.read()
          expect(second.done).toBe(false)
          expect(decoder.decode(second.value)).toBe('0:"second"\n')
          expect((await reader.read()).done).toBe(true)
          return span.spanContext().traceId
        } finally {
          releaseSecondChunk?.()
          span.end()
        }
      },
    )

    expect(received).toHaveLength(1)
    expect(received[0].method).toBe('GET')
    expect(received[0].url).toBe('/api/workflows/executions/7/stream/aisdk')
    expect(received[0].traceparent?.split('-')[1]).toBe(traceId)

    const spans = await flushSpans()
    const serverSpan = spans.find((s) => s.name.startsWith('GET /api/workflows/stream?'))
    expect(serverSpan?.name).toBe('GET /api/workflows/stream?executionId=REDACTED&token=REDACTED')
    const client = spans.find(
      (s) => s.attributes['url.full'] === `${base}/api/workflows/executions/7/stream/aisdk`,
    )
    expect(client?.spanContext().traceId).toBe(traceId)
    const serialized = JSON.stringify(spans.map((s) => [s.name, s.attributes, s.events]))
    expect(serialized).not.toContain('SECRET_TOKEN')
    expect(serialized).not.toContain('SECRET_KEY')
    expect(serialized).not.toContain('SECRET_COOKIE')
    expect(serialized).not.toContain('SECRET_QUERY')
  })
})
