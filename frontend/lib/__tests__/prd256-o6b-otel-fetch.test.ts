// @vitest-environment node
/**
 * PRD-256 O6b (#847) & #1113: a request the web app's server makes with `fetch`
 * (a Node-runtime route proxying to the API) carries `traceparent` ONLY to the
 * configured API / allowlisted host, while non-allowlisted hosts never receive
 * `traceparent` or `tracestate` (their local CLIENT span is still exported).
 */
import { createServer, type Server } from 'node:http'
import type { AddressInfo } from 'node:net'

import { afterAll, beforeAll, expect, it } from 'vitest'
import { trace, type ProxyTracerProvider } from '@opentelemetry/api'
import { InMemorySpanExporter, type NodeTracerProvider } from '@opentelemetry/sdk-trace-node'

import { startTracing, stopTracing } from '../otel/node'

type SeenHeaders = { traceparent?: string; tracestate?: string }

const memory = new InMemorySpanExporter()
const apiReceived: SeenHeaders[] = []
const externalReceived: SeenHeaders[] = []
let apiServer: Server
let externalServer: Server
let apiBase = ''
let externalBase = ''

beforeAll(async () => {
  apiServer = createServer((request, response) => {
    apiReceived.push({
      traceparent: request.headers.traceparent as string | undefined,
      tracestate: request.headers.tracestate as string | undefined,
    })
    response.end('{}')
  })
  externalServer = createServer((request, response) => {
    externalReceived.push({
      traceparent: request.headers.traceparent as string | undefined,
      tracestate: request.headers.tracestate as string | undefined,
    })
    response.end('{}')
  })
  await new Promise<void>((resolve) => apiServer.listen(0, '127.0.0.1', resolve))
  await new Promise<void>((resolve) => externalServer.listen(0, '127.0.0.1', resolve))
  apiBase = `http://127.0.0.1:${(apiServer.address() as AddressInfo).port}`
  externalBase = `http://127.0.0.1:${(externalServer.address() as AddressInfo).port}`
  expect(startTracing({ BACKEND_INTERNAL_URL: apiBase }, memory)).toBe(true)
})

afterAll(async () => {
  await stopTracing()
  trace.disable()
  apiServer.close()
  externalServer.close()
})

it('sends traceparent to BACKEND_INTERNAL_URL, strips it for other hosts, and records both CLIENT spans', async () => {
  const tracer = trace.getTracer('t')
  const traceId = await tracer.startActiveSpan('GET /api/generated-images/[id]', async (span) => {
    await (await fetch(`${apiBase}/api/generated-images/1?token=SECRET`)).text()
    await (await fetch(`${externalBase}/v1/messages?key=SECRET`, {
      headers: { tracestate: 'vendor=secret' },
    })).text()
    span.end()
    return span.spanContext().traceId
  })

  expect(apiReceived).toHaveLength(1)
  expect(apiReceived[0].traceparent?.split('-')[1]).toBe(traceId)

  expect(externalReceived).toHaveLength(1)
  expect(externalReceived[0].traceparent).toBeUndefined()
  expect(externalReceived[0].tracestate).toBeUndefined()

  const installed = (trace.getTracerProvider() as ProxyTracerProvider).getDelegate() as NodeTracerProvider
  await installed.forceFlush()
  const finished = memory.getFinishedSpans()
  const apiClient = finished.find((span) => String(span.attributes['url.full'] ?? '').startsWith(apiBase))
  const externalClient = finished.find((span) => String(span.attributes['url.full'] ?? '').startsWith(externalBase))

  expect(apiClient?.spanContext().traceId).toBe(traceId)
  expect(apiClient?.attributes['url.full']).toBe(`${apiBase}/api/generated-images/1?token=REDACTED`)
  expect(externalClient?.spanContext().traceId).toBe(traceId)
  expect(externalClient?.attributes['url.full']).toBe(`${externalBase}/v1/messages?key=REDACTED`)
  expect(JSON.stringify(finished.map((span) => [span.name, span.attributes]))).not.toContain('SECRET')
})
