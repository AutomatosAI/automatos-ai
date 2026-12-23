import type { Page, Route } from '@playwright/test'
import { fulfillBackendJson } from '../backend-route'

// PRD-315 section 6: how the page-length spec gives a page its sample data. Only the reads that make
// a page long are answered here; the session, the menu and the settings come from the real backend.

const OK = 200
/** Sent by the page itself (GET) or by the browser before it (OPTIONS, the cross-origin preflight). */
const READS: ReadonlySet<string> = new Set(['GET', 'OPTIONS'])

export type JsonObject = Readonly<Record<string, unknown>>
/** A fixed answer, or one worked out from the address asked (its filters and its page). */
export type Answer = JsonObject | readonly unknown[] | ((url: URL) => unknown)

function isObject(value: unknown): value is JsonObject {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

/** `/api/agents/` and `/api/agents` are one route. A pattern stands for a path that holds an id. */
function isPath(path: string | RegExp): (url: URL) => boolean {
  return (url) => {
    const asked = url.pathname.replace(/\/$/, '')
    return typeof path === 'string' ? asked === path : path.test(asked)
  }
}

/** Answers GET `path` with sample data. Any other method goes on to the real backend. */
export async function answerRead(page: Page, path: string | RegExp, answer: Answer): Promise<void> {
  await page.route(isPath(path), async (route: Route) => {
    const request = route.request()
    if (!READS.has(request.method())) return route.fallback()
    const body = typeof answer === 'function' ? answer(new URL(request.url())) : answer
    return fulfillBackendJson(route, OK, body)
  })
}

/**
 * Lets the real backend answer GET `path`, then changes the answer: for a shape that is long or
 * that the backend works out itself. A refusal, or an answer that is not an object, is passed on as
 * it came, so the page shows it.
 */
export async function changeRead(page: Page, path: string, change: (answer: JsonObject) => JsonObject): Promise<void> {
  await page.route(isPath(path), async (route: Route) => {
    if (route.request().method() !== 'GET') return route.fallback()
    const response = await route.fetch()
    if (!response.ok()) return route.fulfill({ response })
    const answer: unknown = await response.json()
    return isObject(answer) ? route.fulfill({ response, json: change(answer) }) : route.fulfill({ response })
  })
}

/** The object under `key`, or an empty one. */
export function objectAt(answer: JsonObject, key: string): JsonObject {
  const value = answer[key]
  return isObject(value) ? value : {}
}

/** The objects of the list under `key`. */
export function objectsAt(answer: JsonObject, key: string): readonly JsonObject[] {
  const value = answer[key]
  return Array.isArray(value) ? value.filter(isObject) : []
}
