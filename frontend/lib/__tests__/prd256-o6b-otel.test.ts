// @vitest-environment node
/**
 * PRD-256 O6b (#847): the web app's server-side spans.
 *
 * Off (the default) or in the Edge runtime, register() loads nothing from
 * OpenTelemetry. On, the provider names the web app, follows a sampled caller,
 * keeps new traces by OTEL_TRACES_SAMPLER_RATIO, and never exports a query value, or an
 * error's text: an error leaves as its type (#1107).
 * Spans go to an in-memory exporter here.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { InMemorySpanExporter } from '@opentelemetry/sdk-trace-node'
import { context, SpanStatusCode, trace, TraceFlags, type Span } from '@opentelemetry/api'

import {
  otelEnabled,
  propagatedHosts,
  redactQuery,
  redactedAttributes,
  samplerRatio,
  shouldPropagateTraceparent,
} from '../otel/settings'
import { buildProvider, blockTraceHeaders, RedactingExporter } from '../otel/node'

const { startTracing } = vi.hoisted(() => ({ startTracing: vi.fn() }))
vi.mock('../otel/node', async (importOriginal) => ({ ...(await importOriginal<object>()), startTracing }))

afterEach(() => {
  vi.unstubAllEnvs()
  startTracing.mockClear()
})

describe('settings, read as the API reads them', () => {
  it.each([
    ['true', true], ['1', true], [' YES ', true], ['on', true],
    ['false', false], ['0', false], ['', false], [undefined, false],
  ])('OTEL_ENABLED=%s is %s', (raw, expected) => {
    expect(otelEnabled(raw)).toBe(expected)
  })

  it.each([
    ['0.25', 0.25], [' 1 ', 1], ['0', 0], ['5', 1], ['-1', 0], ['abc', 1], ['', 1], [undefined, 1],
  ])('OTEL_TRACES_SAMPLER_RATIO=%s is %s, and never throws', (raw, expected) => {
    expect(samplerRatio(raw)).toBe(expected)
  })

  it.each([
    ['http://h/x?code=abc&token=t%20u&page=2', 'http://h/x?code=REDACTED&token=REDACTED&page=REDACTED'],
    ['/x?flag&code=abc#frag', '/x?flag&code=REDACTED#frag'],
    ['/x', '/x'],
    ['/x?', '/x?'],
  ])('a query value never leaves on a URL: %s', (url, expected) => {
    expect(redactQuery(url)).toBe(expected)
  })

  it('redacts every URL attribute and leaves the rest', () => {
    const attributes = { 'http.target': '/chat?id=SECRET', 'url.query': 'q=SECRET&p=1', 'next.route': '/chat', n: 3 }
    expect(redactedAttributes(attributes)).toEqual({
      'http.target': '/chat?id=REDACTED', 'url.query': 'q=REDACTED&p=REDACTED', 'next.route': '/chat', n: 3,
    })
    expect(attributes['http.target']).toBe('/chat?id=SECRET')   // a copy, never the span's own
  })

  it('scopes traceparent propagation to internal URLs and OTEL_PROPAGATE_TO_HOSTS (#1113)', () => {
    const allowed = propagatedHosts({
      BACKEND_INTERNAL_URL: 'http://API.Internal:8000',
      NEXT_PUBLIC_API_URL: 'https://api.automatos.app.',
      OTEL_PROPAGATE_TO_HOSTS: 'partner.internal:9443, [::1]:8081, extra.svc, exact-https.internal:443, exact-http.internal:80',
    })
    expect(shouldPropagateTraceparent('http://api.internal:8000/api/chat', allowed)).toBe(true)
    expect(shouldPropagateTraceparent('https://api.automatos.app/api/health', allowed)).toBe(true)
    expect(shouldPropagateTraceparent('https://api.automatos.app./api/health', allowed)).toBe(true)
    expect(shouldPropagateTraceparent('https://partner.internal:9443/hook', allowed)).toBe(true)
    expect(shouldPropagateTraceparent('https://partner.internal:443/hook', allowed)).toBe(false)
    expect(shouldPropagateTraceparent('https://exact-https.internal:443/hook', allowed)).toBe(true)
    expect(shouldPropagateTraceparent('https://exact-https.internal:8443/hook', allowed)).toBe(false)
    expect(shouldPropagateTraceparent('http://exact-http.internal:80/hook', allowed)).toBe(true)
    expect(shouldPropagateTraceparent('http://exact-http.internal:8080/hook', allowed)).toBe(false)
    expect(shouldPropagateTraceparent('http://[::1]:8081/x', allowed)).toBe(true)
    expect(shouldPropagateTraceparent('http://[::1]:9999/x', allowed)).toBe(false)
    expect(shouldPropagateTraceparent('http://extra.svc:1234/x', allowed)).toBe(true)
    expect(shouldPropagateTraceparent('https://api.anthropic.com/v1/messages', allowed)).toBe(false)
    expect(shouldPropagateTraceparent('https://api.openai.com/v1/chat/completions', allowed)).toBe(false)
    expect(shouldPropagateTraceparent('http://evil-api.internal/api/chat', allowed)).toBe(false)
    expect(shouldPropagateTraceparent('http://api.internal.evil.com/api/chat', allowed)).toBe(false)
    expect(shouldPropagateTraceparent('http://evil.com\\@api.internal/', allowed)).toBe(false)
    expect(shouldPropagateTraceparent('http://api.internal\r\nX-Inject: 1', allowed)).toBe(false)
    expect(shouldPropagateTraceparent('not a url :// :::', allowed)).toBe(false)
    expect(shouldPropagateTraceparent('http://api.internal/x', new Set())).toBe(false)
  })

  it('rejects relative paths and empty-authority URLs as allowlist entries', () => {
    const allowed = propagatedHosts({
      BACKEND_INTERNAL_URL: '/api',
      NEXT_PUBLIC_API_URL: 'http:///api',
      OTEL_PROPAGATE_TO_HOSTS: 'http://///evil.com, /relative',
    })
    expect(allowed.size).toBe(0)
    expect(shouldPropagateTraceparent('http://api/x', allowed)).toBe(false)
    expect(shouldPropagateTraceparent('http://evil.com/x', allowed)).toBe(false)
  })

  it('keeps default port on loopback service URLs so unrelated local ports do not get traceparent', () => {
    const withPort = propagatedHosts({ BACKEND_INTERNAL_URL: 'http://127.0.0.1:8000' })
    expect(shouldPropagateTraceparent('http://127.0.0.1:8000/api/chat', withPort)).toBe(true)
    expect(shouldPropagateTraceparent('http://127.0.0.1:11434/api/generate', withPort)).toBe(false)

    const defaultHttp = propagatedHosts({ BACKEND_INTERNAL_URL: 'http://127.0.0.1' })
    expect(shouldPropagateTraceparent('http://127.0.0.1:80/api/chat', defaultHttp)).toBe(true)
    expect(shouldPropagateTraceparent('http://127.0.0.1:11434/api/generate', defaultHttp)).toBe(false)

    const defaultHttps = propagatedHosts({ BACKEND_INTERNAL_URL: 'https://localhost' })
    expect(shouldPropagateTraceparent('https://localhost/api/chat', defaultHttps)).toBe(true)
    expect(shouldPropagateTraceparent('http://localhost:8080/api/chat', defaultHttps)).toBe(false)

    const explicitDefaultPort = propagatedHosts({ BACKEND_INTERNAL_URL: 'http://127.0.0.1:80' })
    expect(shouldPropagateTraceparent('http://127.0.0.1/api/chat', explicitDefaultPort)).toBe(true)
    expect(shouldPropagateTraceparent('http://127.0.0.1:8080/api/chat', explicitDefaultPort)).toBe(false)
  })

  it('blockTraceHeaders strips and blocks trace headers across addHeader, array, and string shapes', () => {
    const origAddHeader = vi.fn(() => 'ignored')
    const withAddHeader = { addHeader: origAddHeader, headers: ['x-keep', '1', 'Traceparent', 'old'] }
    blockTraceHeaders(withAddHeader)
    expect(withAddHeader.addHeader('TRACEPARENT', '00-a-b-01')).toBe(withAddHeader)
    expect(withAddHeader.addHeader('tracestate', 'v=1')).toBe(withAddHeader)
    expect(withAddHeader.addHeader('x-custom', 'ok')).toBe(withAddHeader)
    expect(origAddHeader).toHaveBeenCalledOnce()
    expect(origAddHeader).toHaveBeenCalledWith('x-custom', 'ok')
    expect(withAddHeader.headers).toEqual(['x-keep', '1'])

    const withArray = { headers: ['x-a', '1', 'tracestate', 'drop'] }
    blockTraceHeaders(withArray)
    withArray.headers.push('traceparent', '00-a-b-01')
    withArray.headers.push('x-b', '2')
    withArray.headers.push('x-odd')
    expect([...withArray.headers]).toEqual(['x-a', '1', 'x-b', '2', 'x-odd'])

    const withString: { headers: string; addHeader?: (name: string, value: string) => unknown } = {
      headers: 'host: example.com\r\n traceparent : 00-a-b-01\r\n',
    }
    blockTraceHeaders(withString)
    expect(withString.addHeader?.('traceparent', '00-c-d-01')).toBe(withString)
    expect(withString.addHeader?.('tracestate', 'v=1')).toBe(withString)
    expect(withString.addHeader?.('x-ok', 'yes')).toBe(withString)
    expect(withString.headers).toBe('host: example.com\r\nx-ok: yes\r\n')
  })
})

describe('the provider', () => {
  async function exported(env: Record<string, string>, start: (tracer: ReturnType<typeof trace.getTracer>) => Span) {
    const memory = new InMemorySpanExporter()
    const provider = buildProvider(env, memory)
    start(provider.getTracer('t')).end()
    await provider.forceFlush()
    const spans = memory.getFinishedSpans()   // before shutdown, which clears the in-memory exporter
    await provider.shutdown()
    return spans
  }

  it('names the web app and joins OTEL_RESOURCE_ATTRIBUTES', async () => {
    vi.stubEnv('OTEL_RESOURCE_ATTRIBUTES', 'k8s.pod.name=web-0,k8s.namespace.name=automatos')
    const [span] = await exported({}, (tracer) => tracer.startSpan('GET /chat'))
    expect(span.resource.attributes['service.name']).toBe('automatos-web')
    expect(span.resource.attributes['k8s.pod.name']).toBe('web-0')
    const [named] = await exported({ OTEL_SERVICE_NAME: 'web-eu' }, (tracer) => tracer.startSpan('GET /chat'))
    expect(named.resource.attributes['service.name']).toBe('web-eu')
  })

  it('exports no query value, and the span still answers for its context', async () => {
    // As Next.js names its request span (seen live): the full target, query and all.
    const [span] = await exported({}, (tracer) =>
      tracer.startSpan('POST /api/chat?id=SECRET&page=2', { attributes: {
        'next.span_name': 'POST /api/chat?id=SECRET&page=2', 'http.target': '/api/chat?id=SECRET&page=2',
        'next.route': '/api/chat',
      } }))
    expect(span.name).toBe('POST /api/chat?id=REDACTED&page=REDACTED')
    expect(span.attributes['next.span_name']).toBe('POST /api/chat?id=REDACTED&page=REDACTED')
    expect(span.attributes['http.target']).toBe('/api/chat?id=REDACTED&page=REDACTED')
    expect(span.attributes['next.route']).toBe('/api/chat')
    expect(span.spanContext().traceId).toMatch(/^[0-9a-f]{32}$/)
    expect(JSON.stringify(span.attributes)).not.toContain('SECRET')
  })

  it('exports a failure as its type: no message or stack trace (#1107)', async () => {
    // As Next.js records a failed request (recordException, then an ERROR status).
    const failure = new TypeError('fetch failed: http://backend:8000/api/chat?token=SECRET for SECRET@bank.example')
    const [span] = await exported({}, (tracer) => {
      const failing = tracer.startSpan('POST /api/chat')
      failing.recordException(failure)
      failing.setStatus({ code: SpanStatusCode.ERROR, message: failure.message })
      return failing
    })
    expect(span.status).toEqual({ code: SpanStatusCode.ERROR, message: 'TypeError' })
    const [exception] = span.events
    expect(exception.name).toBe('exception')
    expect(exception.attributes).toEqual({ 'exception.type': 'TypeError' })
    expect(JSON.stringify([span.status, span.events])).not.toContain('SECRET')
  })

  it("keeps a status that names the span's error.type and other events; drops any other status", async () => {
    const [named] = await exported({}, (tracer) => {
      const span = tracer.startSpan('GET /chat', { attributes: { 'error.type': 'agent_error' } })
      span.addEvent('retry', { attempt: 2 })
      span.setStatus({ code: SpanStatusCode.ERROR, message: 'agent_error' })
      return span
    })
    expect(named.status).toEqual({ code: SpanStatusCode.ERROR, message: 'agent_error' })
    expect(named.events.map((event) => [event.name, event.attributes])).toEqual([['retry', { attempt: 2 }]])
    const [free] = await exported({}, (tracer) =>
      tracer.startSpan('GET /chat').setStatus({ code: SpanStatusCode.ERROR, message: 'no account for SECRET@bank.example' }))
    expect(free.status).toEqual({ code: SpanStatusCode.ERROR })
    const [lookalike] = await exported({}, (tracer) =>
      tracer.startSpan('GET /files').setStatus({ code: SpanStatusCode.ERROR, message: 'SECRET_report.xlsx' }))
    expect(lookalike.status).toEqual({ code: SpanStatusCode.ERROR })
  })

  it('keeps only the type on an exception event, whatever else was recorded with it', async () => {
    const [span] = await exported({}, (tracer) => tracer.startSpan('POST /api/chat').addEvent('exception', {
      'exception.type': 'TypeError', 'exception.escaped': false, 'exception.message': 'SECRET', detail: 'SECRET',
    }))
    expect(span.events[0].attributes).toEqual({ 'exception.type': 'TypeError', 'exception.escaped': false })
  })

  it('drops a span it cannot redact, never sends it as it was, and still sends the rest', async () => {
    const [good] = await exported({}, (tracer) => tracer.startSpan('GET /chat'))
    const memory = new InMemorySpanExporter()
    const broken = {
      events: [], attributes: {}, status: { code: SpanStatusCode.UNSET },
      get name(): string { throw new Error('unreadable') },   // the redaction itself fails, nothing earlier
    } as unknown as typeof good
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const result = await new Promise((done) => new RedactingExporter(memory).export([broken, good], done))
    expect(result).toEqual({ code: 0 })
    expect(memory.getFinishedSpans().map((span) => span.name)).toEqual(['GET /chat'])
    expect(warn).toHaveBeenCalledOnce()
    warn.mockRestore()
  })

  it('keeps no new trace at ratio 0, but follows a sampled caller', async () => {
    const ratioZero = { OTEL_TRACES_SAMPLER_RATIO: '0' }
    expect(await exported(ratioZero, (tracer) => tracer.startSpan('GET /chat'))).toHaveLength(0)
    const caller = trace.setSpanContext(context.active(), {
      traceId: '0af7651916cd43dd8448eb211c80319c', spanId: 'b7ad6b7169203331', traceFlags: TraceFlags.SAMPLED,
    })
    const [span] = await exported(ratioZero, (tracer) => tracer.startSpan('GET /chat', {}, caller))
    expect(span.spanContext().traceId).toBe('0af7651916cd43dd8448eb211c80319c')
  })
})

describe('register() (instrumentation.ts)', () => {
  async function registered(env: Record<string, string>) {
    for (const [key, value] of Object.entries(env)) vi.stubEnv(key, value)
    const { register } = await import('../../instrumentation')
    await register()
  }

  it('starts nothing when OTEL_ENABLED is off', async () => {
    await registered({ NEXT_RUNTIME: 'nodejs', OTEL_ENABLED: '' })
    expect(startTracing).not.toHaveBeenCalled()
  })

  it('starts nothing in the Edge runtime', async () => {
    await registered({ NEXT_RUNTIME: 'edge', OTEL_ENABLED: 'true' })
    expect(startTracing).not.toHaveBeenCalled()
  })

  it('starts tracing once in the Node runtime with OTEL_ENABLED on', async () => {
    await registered({ NEXT_RUNTIME: 'nodejs', OTEL_ENABLED: 'true' })
    expect(startTracing).toHaveBeenCalledTimes(1)
  })
})
