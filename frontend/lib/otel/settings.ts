/**
 * PRD-256 O6b (#847): the web app's OpenTelemetry settings, read the way the API
 * reads them (orchestrator/core/observability/otel.py), with no OpenTelemetry
 * import here: `instrumentation.ts` checks these before it loads anything.
 */

export const DEFAULT_SERVICE_NAME = 'automatos-web'
export const DEFAULT_SAMPLER_RATIO = 1.0
export const REDACTED = 'REDACTED'

/** URL-shaped span attributes whose query values never leave (Principle 5). Next.js
 * also names its request span after the full target ("POST /api/chat?x=1"), and puts
 * that name in `next.span_name`, so the name and that attribute are redacted too. */
export const URL_ATTRIBUTES = ['http.url', 'http.target', 'url.full', 'url.query', 'next.span_name'] as const

const ON = new Set(['true', '1', 'yes', 'on'])

/** `OTEL_ENABLED`: true for true/1/yes/on (any case), as config.py reads it. */
export function otelEnabled(raw: string | undefined): boolean {
  return ON.has((raw ?? '').trim().toLowerCase())
}

/** `OTEL_TRACES_SAMPLER_RATIO`: a share in [0, 1]; anything else keeps every trace, never throws. */
export function samplerRatio(raw: string | undefined): number {
  const text = (raw ?? '').trim()
  const ratio = text === '' ? NaN : Number(text)
  if (!Number.isFinite(ratio)) return DEFAULT_SAMPLER_RATIO
  return Math.min(Math.max(ratio, 0), 1)
}

/** The URL with every query value replaced, keys kept: `?code=REDACTED&page=REDACTED`. */
export function redactQuery(url: string): string {
  const start = url.indexOf('?')
  if (start === -1) return url
  const hash = url.indexOf('#', start)
  const end = hash === -1 ? url.length : hash
  const query = url
    .slice(start + 1, end)
    .split('&')
    .map((pair) => (pair.includes('=') ? `${pair.slice(0, pair.indexOf('='))}=${REDACTED}` : pair))
    .join('&')
  return `${url.slice(0, start + 1)}${query}${url.slice(end)}`
}

/** All an exception event keeps on an exported span (#1107): its type, never its text,
 * nor anything else recorded with it. Next.js still writes the error to the web app's log. */
export const EXCEPTION_KEPT = ['exception.type', 'exception.escaped'] as const

/** W3C trace propagation headers sent ONLY to internal / explicitly allowlisted hosts (#1113). */
export const TRACE_PROPAGATION_HEADERS = ['traceparent', 'tracestate'] as const
const TRACE_HEADER_SET = new Set<string>(TRACE_PROPAGATION_HEADERS)
const LOOPBACK_HOSTS = new Set(['localhost', '127.0.0.1', '::1'])

function formatHostPort(hostname: string, port: string): string {
  return hostname.includes(':') ? `[${hostname}]:${port}` : `${hostname}:${port}`
}

function extractExplicitPort(authority: string): string {
  const hostPart = authority.slice(authority.lastIndexOf('@') + 1)
  if (hostPart.startsWith('[')) {
    const close = hostPart.indexOf(']')
    if (close === -1) return ''
    const rest = hostPart.slice(close + 1)
    return rest.startsWith(':') && /^\d+$/.test(rest.slice(1)) ? rest.slice(1) : ''
  }
  const colon = hostPart.lastIndexOf(':')
  if (colon === -1) return ''
  const port = hostPart.slice(colon + 1)
  return /^\d+$/.test(port) ? port : ''
}

function parseUrlParts(raw: string): { hostname: string; port: string; hasExplicitPort: boolean } | undefined {
  if (/[\\\r\n]/.test(raw)) return undefined
  const trimmed = raw.trim()
  if (!trimmed || trimmed.startsWith('/')) return undefined
  let candidate = trimmed
  let authorityRaw = ''
  const schemeIdx = candidate.indexOf('://')
  if (schemeIdx !== -1) {
    authorityRaw = candidate.slice(schemeIdx + 3).split(/[/?#]/, 1)[0]
    if (!authorityRaw) return undefined
  } else {
    authorityRaw = candidate.split(/[/?#]/, 1)[0]
    if (!authorityRaw) return undefined
    const colonCount = (authorityRaw.match(/:/g) ?? []).length
    candidate = colonCount >= 2 && !authorityRaw.startsWith('[')
      ? `http://[${authorityRaw}]${candidate.slice(authorityRaw.length)}`
      : `http://${candidate}`
  }
  let parsed: URL
  try {
    parsed = new URL(candidate)
  } catch {
    return undefined
  }
  if (!parsed.hostname) return undefined
  // Node's URL.hostname wraps IPv6 literals in brackets; strip them and trailing DNS dots.
  const hostname = parsed.hostname.replace(/^\[|\]$/g, '').replace(/\.+$/, '').toLowerCase()
  if (!hostname) return undefined
  const explicitPort = parsed.port || extractExplicitPort(authorityRaw)
  const defaultPort = parsed.protocol === 'https:' ? '443' : parsed.protocol === 'http:' ? '80' : ''
  return { hostname, port: explicitPort || defaultPort, hasExplicitPort: explicitPort !== '' }
}

function normalizeHostEntry(raw: string | undefined, keepPortForLoopbackOnly = false): string | undefined {
  if (!raw) return undefined
  const parts = parseUrlParts(raw)
  if (!parts) return undefined
  const isLoopback = LOOPBACK_HOSTS.has(parts.hostname)
  const keepPort = parts.hasExplicitPort
    ? (!keepPortForLoopbackOnly || isLoopback)
    : (keepPortForLoopbackOnly && isLoopback)
  if (keepPort && parts.port) return formatHostPort(parts.hostname, parts.port)
  return parts.hostname
}

/** Normalized lowercase hostnames (and `host:port` for loopback URLs or explicit
 * `OTEL_PROPAGATE_TO_HOSTS` entries) allowed to receive `traceparent`/`tracestate` (#1113). */
export function propagatedHosts(env: Record<string, string | undefined>): ReadonlySet<string> {
  const hosts = new Set<string>()
  for (const raw of [env.BACKEND_INTERNAL_URL, env.NEXT_PUBLIC_API_URL]) {
    const entry = normalizeHostEntry(raw, true)
    if (entry) hosts.add(entry)
  }
  for (const part of (env.OTEL_PROPAGATE_TO_HOSTS ?? '').split(',')) {
    const entry = normalizeHostEntry(part)
    if (entry) hosts.add(entry)
  }
  return hosts
}

/** Exact lowercase hostname or exact `host:port` match (IPv6 bracket-safe, never suffix/prefix). */
export function shouldPropagateTraceparent(urlOrHost: string, allowedHosts: ReadonlySet<string>): boolean {
  if (allowedHosts.size === 0) return false
  const parts = parseUrlParts(urlOrHost)
  if (!parts) return false
  if (allowedHosts.has(parts.hostname)) return true
  return parts.port !== '' && allowedHosts.has(formatHostPort(parts.hostname, parts.port))
}

/** True when `name` is a W3C trace propagation header (case-insensitive). */
export function isTracePropagationHeader(name: string): boolean {
  return TRACE_HEADER_SET.has(name.toLowerCase())
}

/** A span's attributes with the query values on its URL attributes redacted. */
export function redactedAttributes<T extends Record<string, unknown>>(attributes: T): T {
  const copy: Record<string, unknown> = { ...attributes }
  for (const key of URL_ATTRIBUTES) {
    const value = copy[key]
    if (typeof value === 'string') copy[key] = key === 'url.query' ? redactQuery(`?${value}`).slice(1) : redactQuery(value)
  }
  return copy as T
}
