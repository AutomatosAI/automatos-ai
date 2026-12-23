/**
 * PRD-293 US-404, US-214 (PRD-268 §6.9, FR-13) — Proactive Auto's settings in the Auto section, end to end through
 * `hooks/use-proactive-settings.ts`, against a small fake of the settings route: a read answers the state and its
 * mode (the platform's where the switch is on, else off); a write applies its body and answers with no mode, as
 * api/proactive.py does.
 *
 * - A flip of the switch shows at once (the mode line it made unknown goes at once too); once it lands the open
 *   suggestions and the day's brief are asked for again and the mode is read again. A refused flip puts back what
 *   was there, says why, and refreshes nothing.
 * - One line says what Auto is doing here, for an owner and a reader alike.
 * - The caps edit within the bounds the route accepts; after Save they show the server's answer, not what was
 *   typed; a refused save keeps what was typed, to fix, and says why.
 * - Caps stored wrong, put back to their defaults, show the platform's values.
 */
import { QueryClient } from '@tanstack/react-query'
import { act, cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), put: vi.fn(), post: vi.fn(), request: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/lib/settings/auto-settings', () => ({
  AUTO_SETTINGS_PATH: '/api/workspaces/current/orchestrator',
  isStored: (facts: { stored: readonly string[] }, path: string) => facts.stored.includes(path),
  resetAutoSetting: (path: string) => api.post('/api/workspaces/current/orchestrator/reset', { path }),
}))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/auto',
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspaceOptional: () => ({ workspace: { id: 'ws-1' } }) }))
vi.mock('@/hooks/use-model-policy', () => ({ useModelPolicy: () => ({ locked: false }) }))
vi.mock('@/components/settings/what-auto-depends-on', () => import('./depends-on-double'))
vi.mock('@/components/models/model-field', () => ({ ModelField: () => null }))

import { SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import { briefQueryKeys } from '@/hooks/use-brief'
import { suggestionQueryKeys } from '@/hooks/use-suggestions'
import type { CapName } from '@/lib/proactive/settings'
import { CAP_COPY, MODE_LINES, RESET_CAPS, WORKSPACE_SWITCH_LABEL } from '../copy'
import { PROACTIVE_ROUTE, asked, proactiveAnswer, renderAuto, serve } from './auto-fixture'

type Mode = 'off' | 'shadow' | 'live'
type Caps = Readonly<Record<string, number>>

interface FakeRoute {
  platform: Mode
  enabled: boolean
  caps: Caps
  storedWrong: boolean
}

interface WriteBody {
  readonly enabled?: boolean
  readonly caps?: Readonly<Record<string, number | null>>
}

const PLATFORM_CAPS = proactiveAnswer().platform_caps as Caps
let route: FakeRoute

function refusal(status: number, code: string, detail: string): Error {
  return Object.assign(new Error(detail), { status, body: { code, detail } })
}

function deferred<T>() {
  let resolve: (value: T) => void = () => undefined
  let reject: (reason: unknown) => void = () => undefined
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

/** What the route answers now; a write answers no mode. */
function routeAnswer(withMode: boolean) {
  const answer = proactiveAnswer({ enabled: route.enabled, caps: route.caps })
  if (withMode) return { ...answer, effective_mode: route.enabled ? route.platform : 'off' }
  return Object.fromEntries(Object.entries(answer).filter(([key]) => key !== 'effective_mode'))
}

/** A PUT as the route takes it: applied, then answered without a mode. */
function write(body: WriteBody) {
  const asked = Object.entries(body.caps ?? {}).map(([name, value]) => [name, value ?? PLATFORM_CAPS[name]])
  route = { ...route, storedWrong: false, enabled: body.enabled ?? route.enabled, caps: { ...route.caps, ...Object.fromEntries(asked) } }
  return routeAnswer(false)
}

/** The fixture's server, with the settings route replaced by the fake; `put` may hold or refuse a write. */
function serveRoute(put: (body: WriteBody) => Promise<unknown> = async (body) => write(body)) {
  serve(api)
  const served = { request: api.request.getMockImplementation(), put: api.put.getMockImplementation() }
  api.request.mockImplementation((path: string, init?: unknown) => {
    if (path !== PROACTIVE_ROUTE) return served.request?.(path, init)
    if (route.storedWrong) return Promise.reject(refusal(409, 'caps_stored_wrong', 'The saved limits do not fit this install.'))
    return Promise.resolve(routeAnswer(true))
  })
  api.put.mockImplementation((path: string, body: WriteBody) => (path === PROACTIVE_ROUTE ? put(body) : served.put?.(path, body)))
}

/** Spies on every query client's invalidations: which keys were asked for again. */
function spyRefreshes() {
  const invalidate = vi.spyOn(QueryClient.prototype, 'invalidateQueries')
  return (key: readonly unknown[]) =>
    invalidate.mock.calls.some(([filters]) => JSON.stringify(filters) === JSON.stringify({ queryKey: key }))
}

async function actingCard() {
  fireEvent.click(await screen.findByRole('button', { name: 'Open all' }))
  return within(await screen.findByTestId('auto-card-acting'))
}

const capLabel = (name: CapName) => CAP_COPY[name].label
const saveBar = () => screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)
const typeInto = (input: HTMLElement, value: string) => fireEvent.change(input, { target: { value } })

async function pressSave() {
  await act(async () => { fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })) })
}

function expectOnly(card: ReturnType<typeof within>, line: string | null) {
  Object.values(MODE_LINES).filter((other) => other !== line).forEach((other) => expect(card.queryByText(other)).toBeNull())
}

beforeEach(() => {
  window.localStorage.clear()
  Object.values(api).forEach((mock) => mock.mockReset())
  route = { platform: 'off', enabled: false, caps: proactiveAnswer().caps as Caps, storedWrong: false }
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('the workspace switch', () => {
  it('switches on at once; once it lands, the suggestions and brief refresh and the mode is read again', async () => {
    route.platform = 'shadow'
    const gate = deferred<void>()
    serveRoute(async (body) => {
      await gate.promise
      return write(body)
    })
    const refreshed = spyRefreshes()
    renderAuto(false)
    const card = await actingCard()
    const toggle = await card.findByRole('switch', { name: WORKSPACE_SWITCH_LABEL })
    expect(toggle).toHaveAttribute('aria-checked', 'false')
    expectOnly(card, null)

    await act(async () => { fireEvent.click(toggle) })
    await waitFor(() => expect(api.put).toHaveBeenCalledWith(PROACTIVE_ROUTE, { enabled: true }))
    expect(toggle).toHaveAttribute('aria-checked', 'true')
    expect(refreshed(suggestionQueryKeys.all)).toBe(false)

    await act(async () => { gate.resolve() })
    await waitFor(() => expect(refreshed(suggestionQueryKeys.all)).toBe(true))
    expect(refreshed(briefQueryKeys.all)).toBe(true)
    expect(await card.findByText(MODE_LINES.shadow)).toBeInTheDocument()
    expectOnly(card, MODE_LINES.shadow)
    expect(asked(api, 'request').filter((path) => path === PROACTIVE_ROUTE).length).toBeGreaterThan(1)
    expect(card.getByRole('switch', { name: WORKSPACE_SWITCH_LABEL })).toHaveAttribute('aria-checked', 'true')
  })

  it('a refused switch goes back to what it was, with the server’s sentence, and refreshes nothing', async () => {
    const sentence = 'The check-in settings could not be saved right now. Try again in a minute.'
    route = { ...route, enabled: true, platform: 'live' }
    const put = deferred<unknown>()
    serveRoute(() => put.promise)
    const refreshed = spyRefreshes()
    renderAuto(false)
    const card = await actingCard()
    expect(await card.findByText(MODE_LINES.live)).toBeInTheDocument()

    await act(async () => { fireEvent.click(card.getByRole('switch', { name: WORKSPACE_SWITCH_LABEL })) })
    expect(card.getByRole('switch', { name: WORKSPACE_SWITCH_LABEL })).toHaveAttribute('aria-checked', 'false')
    await waitFor(() => expect(card.queryByText(MODE_LINES.live)).toBeNull())

    await act(async () => { put.reject(refusal(503, 'settings_unavailable', sentence)) })
    expect(await card.findByRole('alert')).toHaveTextContent(sentence)
    await waitFor(() => expect(card.getByRole('switch', { name: WORKSPACE_SWITCH_LABEL })).toHaveAttribute('aria-checked', 'true'))
    expect(await card.findByText(MODE_LINES.live)).toBeInTheDocument()
    expect(refreshed(suggestionQueryKeys.all)).toBe(false)
  })
})

describe('the line on what Auto is doing here', () => {
  const CASES: readonly (readonly [Mode, boolean, string | null])[] = [
    ['live', true, MODE_LINES.live],
    ['shadow', true, MODE_LINES.shadow],
    ['off', true, MODE_LINES.offButSwitchedOn],
    ['live', false, null],
    ['off', false, null],
  ]
  const WHO = [['an owner', false], ['a viewer', true]] as const

  it.each(WHO.flatMap(([who, readOnly]) => CASES.map(([platform, enabled, line]) => [who, readOnly, platform, enabled, line] as const)))(
    '%s (read-only: %s), the platform %s and the switch on: %s, reads: %s',
    async (_who, readOnly, platform, enabled, line) => {
      route = { ...route, platform, enabled }
      serveRoute()
      renderAuto(readOnly)
      const card = await actingCard()
      await card.findByTestId('proactive-cap-max_model_runs_per_day')
      if (line !== null) expect(await card.findByText(line)).toBeInTheDocument()
      expectOnly(card, line)
    },
  )
})

describe('the caps', () => {
  it('edit within the bounds the route accepts; after Save they show the server’s answer', async () => {
    serveRoute(async (body) => {
      write(body)
      route = { ...route, caps: { ...route.caps, max_model_runs_per_day: 11 } }
      return routeAnswer(false)
    })
    renderAuto(false)
    const card = await actingCard()
    const runs = await card.findByLabelText(capLabel('max_model_runs_per_day'))
    const shortest = card.getByLabelText(capLabel('min_interval_minutes'))
    const longest = card.getByLabelText(capLabel('max_interval_minutes'))

    typeInto(runs, '60')
    expect(card.getByText('Enter a whole number from 0 to 48.')).toBeInTheDocument()
    expect(runs).toHaveAttribute('aria-invalid', 'true')
    typeInto(runs, '12')
    expect(runs).not.toHaveAttribute('aria-invalid', 'true')

    typeInto(shortest, '10')
    expect(card.getByText('Enter a whole number from 15 to 240.')).toBeInTheDocument()
    typeInto(shortest, '90')
    typeInto(longest, '60')
    expect(card.getByText('Enter a whole number from 15 to 60.')).toBeInTheDocument()
    expect(card.getByText('Enter a whole number from 90 to 1440.')).toBeInTheDocument()
    typeInto(longest, '600')

    await pressSave()
    expect(api.put).toHaveBeenCalledWith(PROACTIVE_ROUTE, {
      caps: { max_model_runs_per_day: 12, min_interval_minutes: 90, max_interval_minutes: 600 },
    })
    await waitFor(() => expect(card.getByLabelText(capLabel('max_model_runs_per_day'))).toHaveValue(11))
    expect(card.getByLabelText(capLabel('max_interval_minutes'))).toHaveValue(600)
    await waitFor(() => expect(saveBar()).toBeNull())
  })

  it('a refused save says why and keeps what was typed, to fix', async () => {
    const sentence = "A workspace can only tighten the platform's caps: none above the platform's. Nothing was saved."
    serveRoute(() => Promise.reject(refusal(422, 'caps_looser', sentence)))
    renderAuto(false)
    const card = await actingCard()
    typeInto(await card.findByLabelText(capLabel('max_model_runs_per_day')), '12')
    await pressSave()

    expect(within(saveBar() as HTMLElement).getByRole('alert')).toHaveTextContent(sentence)
    expect(card.getByLabelText(capLabel('max_model_runs_per_day'))).toHaveValue(12)
    expect(saveBar()).not.toBeNull()
  })

  it('caps stored wrong, put back to their defaults, show the platform’s values', async () => {
    route.storedWrong = true
    serveRoute()
    renderAuto(false)
    const card = await actingCard()
    fireEvent.click(await card.findByRole('button', { name: RESET_CAPS }))
    expect(await card.findByLabelText(capLabel('max_model_runs_per_day'))).toHaveValue(PLATFORM_CAPS.max_model_runs_per_day)
    expect(card.getByLabelText(capLabel('max_open_per_person'))).toHaveValue(PLATFORM_CAPS.max_open_per_person)
  })
})
