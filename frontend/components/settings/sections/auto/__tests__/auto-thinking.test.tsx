/**
 * PRD-293 US-205, US-404, D26 — Auto's thinking dial in the Auto section, as the thinking branch built it: Off, Low,
 * Medium and High; open only when the catalogue says the level reaches Auto's model; locked at Off with its sentence
 * while the answer is read, when the read failed (with Retry, which reads again), when the provider takes no level,
 * and while no model is chosen (with no read at all). A save made while the answer is unknown sends no level; a save
 * on a model that takes none sends Off; an open dial sends the level chosen. The dial's rules (`thinkingSupport`,
 * `shownThinkingLevel`, `savedThinkingLevel`) are checked on their own at the end.
 */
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

import { CATALOG_PATH } from '@/components/models/catalog-query'
import type { CatalogAnswer, CatalogModel } from '@/components/models/model-types'
import { SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import {
  THINKING_CHECKING, THINKING_HELP, THINKING_NO_MODEL, THINKING_READ_FAILED, THINKING_UNSUPPORTED, savedThinkingLevel,
  shownThinkingLevel,
} from '@/components/settings/orchestrator-settings-config'
import { thinkingSupport } from '../use-thinking-support'
import { ROUTE, autoRead, catalogueAnswer, renderAuto, serve } from './auto-fixture'
import { MODEL, PROVIDER } from './auto-read-fixture'

const NO_MODEL = { provider: '', model_id: '', temperature: 0.4, max_tokens: 4000 }

function thinkingRow() {
  return within(screen.getByTestId('auto-row-thinking_level'))
}

function level(name: string) {
  return thinkingRow().getByRole('radio', { name })
}

async function openAll() {
  fireEvent.click(await screen.findByRole('button', { name: 'Open all' }))
}

function catalogueReads(): number {
  return api.get.mock.calls.filter(([path]) => String(path).startsWith(CATALOG_PATH)).length
}

/** Edits the temperature (so there is something to save) and saves; answers what the save sent. */
async function saveAnEdit(): Promise<Record<string, unknown>> {
  fireEvent.change(screen.getByLabelText('Temperature'), { target: { value: '0.9' } })
  const bar = screen.getByTestId(SECTION_SAVE_BAR_TEST_ID)
  await act(async () => { fireEvent.click(within(bar).getByRole('button', { name: 'Save' })) })
  const put = api.put.mock.calls.find(([path]) => path === ROUTE)
  return put?.[1] as Record<string, unknown>
}

beforeEach(() => {
  window.localStorage.clear()
  Object.values(api).forEach((mock) => mock.mockReset())
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe("Auto's thinking dial", () => {
  it('opens on a model the level reaches, offers Off, Low, Medium and High, and saves the level chosen', async () => {
    serve(api)
    renderAuto(false)
    await openAll()
    await waitFor(() => expect(level('High')).not.toBeDisabled())
    expect(['Off', 'Low', 'Medium', 'High'].map((name) => level(name).getAttribute('aria-checked'))).toEqual(['true', 'false', 'false', 'false'])
    expect(thinkingRow().getByText(THINKING_HELP)).toBeInTheDocument()
    fireEvent.click(level('High'))
    const bar = screen.getByTestId(SECTION_SAVE_BAR_TEST_ID)
    await act(async () => { fireEvent.click(within(bar).getByRole('button', { name: 'Save' })) })
    expect(api.put).toHaveBeenCalledWith(ROUTE, { thinking_level: 'high' })
  })

  it("asks the catalogue about Auto's own model, on its provider", async () => {
    serve(api)
    renderAuto(false)
    await openAll()
    await waitFor(() => expect(catalogueReads()).toBeGreaterThan(0))
    const path = api.get.mock.calls.map(([called]) => String(called)).find((called) => called.startsWith(CATALOG_PATH))
    const params = new URL(`http://core.test${path}`).searchParams
    expect(params.get('purpose')).toBe('list')
    expect(params.get('search')).toBe(MODEL)
    expect(params.get('provider')).toBe(PROVIDER)
  })

  it('is locked at Off while the catalogue is read, and a save then sends no level', async () => {
    serve(api, { read: autoRead({ thinking_level: 'medium' }), catalogue: new Promise(() => undefined) })
    renderAuto(false)
    await openAll()
    expect(level('Off')).toBeDisabled()
    expect(level('Off')).toHaveAttribute('aria-checked', 'true')
    expect(thinkingRow().getByTestId('setting-row-locked')).toHaveTextContent(THINKING_CHECKING)
    expect(await saveAnEdit()).toEqual({ llm: { temperature: 0.9 } })
  })

  it('is locked with its reason on a model whose provider takes no level, and a save sends Off', async () => {
    serve(api, { read: autoRead({ thinking_level: 'medium' }), catalogue: catalogueAnswer(false) })
    renderAuto(false)
    await openAll()
    await waitFor(() => expect(thinkingRow().getByTestId('setting-row-locked')).toHaveTextContent(THINKING_UNSUPPORTED))
    expect(level('Medium')).toBeDisabled()
    expect(await saveAnEdit()).toEqual({ llm: { temperature: 0.9 }, thinking_level: 'off' })
  })

  it('says a failed read, stays locked, sends no level, and reads again on Retry', async () => {
    serve(api, { read: autoRead({ thinking_level: 'medium' }), catalogue: new Error('offline') })
    renderAuto(false)
    await openAll()
    await waitFor(() => expect(thinkingRow().getByTestId('setting-row-locked')).toHaveTextContent(THINKING_READ_FAILED))
    expect(level('High')).toBeDisabled()
    const reads = catalogueReads()
    serve(api, { read: autoRead({ thinking_level: 'medium' }), catalogue: catalogueAnswer(true) })
    fireEvent.click(thinkingRow().getByRole('button', { name: 'Retry' }))
    await waitFor(() => expect(level('Medium')).not.toBeDisabled())
    expect(catalogueReads()).toBeGreaterThan(reads)
    expect(level('Medium')).toHaveAttribute('aria-checked', 'true')
    expect(thinkingRow().queryByRole('button', { name: 'Retry' })).toBeNull()
  })

  it('sends no level when Save is pressed after the catalogue read failed', async () => {
    serve(api, { read: autoRead({ thinking_level: 'medium' }), catalogue: new Error('offline') })
    renderAuto(false)
    await openAll()
    await waitFor(() => expect(thinkingRow().getByTestId('setting-row-locked')).toHaveTextContent(THINKING_READ_FAILED))
    expect(await saveAnEdit()).toEqual({ llm: { temperature: 0.9 } })
  })

  it.each([
    ['a model the catalogue marks as reasoning, whose provider the server sends no level', {
      models: [{ model_id: MODEL, serving_provider: PROVIDER, supports_reasoning: true, takes_thinking_level: false }],
      total: 1,
      provider_groups: [],
    }],
    ['a model the catalogue does not list', { models: [], total: 0, provider_groups: [] }],
  ])('is locked at Off with its reason on %s', async (_case, catalogue) => {
    serve(api, { read: autoRead({ thinking_level: 'medium' }), catalogue })
    renderAuto(false)
    await openAll()
    await waitFor(() => expect(thinkingRow().getByTestId('setting-row-locked')).toHaveTextContent(THINKING_UNSUPPORTED))
    expect(level('Medium')).toBeDisabled()
    expect(level('Off')).toHaveAttribute('aria-checked', 'true')
  })

  it('is locked with no read while no model is chosen, and a save sends no level', async () => {
    serve(api, { read: autoRead({ llm: NO_MODEL, thinking_level: 'medium' }) })
    renderAuto(false)
    await openAll()
    expect(thinkingRow().getByTestId('setting-row-locked')).toHaveTextContent(THINKING_NO_MODEL)
    expect(level('Off')).toBeDisabled()
    expect(catalogueReads()).toBe(0)
    expect(await saveAnEdit()).toEqual({ llm: { temperature: 0.9 } })
  })
})

/** A catalogue row for Auto's model: marked or not, and whether the server sends it a level. */
function catalogueModel(supportsReasoning: boolean | null, takes: boolean = supportsReasoning === true): CatalogModel {
  return {
    model_id: MODEL, serving_provider: PROVIDER, supports_reasoning: supportsReasoning, takes_thinking_level: takes,
  } as CatalogModel
}

function answerOf(models: CatalogModel[], total = models.length): CatalogAnswer {
  return { models, total, provider_groups: [] }
}

describe("the dial's rules", () => {
  it('reads one catalogue answer', () => {
    expect(thinkingSupport(answerOf([catalogueModel(true)]), MODEL)).toBe('supported')
    expect(thinkingSupport(answerOf([catalogueModel(true, false)]), MODEL)).toBe('unsupported')
    expect(thinkingSupport(answerOf([catalogueModel(null)]), MODEL)).toBe('unsupported')
    expect(thinkingSupport(answerOf([]), MODEL)).toBe('unsupported')
    expect(thinkingSupport(answerOf([], 500), MODEL)).toBe('unknown')
    expect(thinkingSupport(undefined, MODEL)).toBe('unknown')
    expect(thinkingSupport(answerOf([catalogueModel(true)]), '')).toBe('unknown')
  })

  it('shows the stored level only on an open dial, else Off', () => {
    expect(shownThinkingLevel('high', 'supported')).toBe('high')
    expect(shownThinkingLevel('high', 'unknown')).toBe('off')
    expect(shownThinkingLevel('high', 'failed')).toBe('off')
    expect(shownThinkingLevel('high', 'unsupported')).toBe('off')
    expect(shownThinkingLevel('minimal', 'supported')).toBe('off')
    expect(shownThinkingLevel(undefined, 'supported')).toBe('off')
  })

  it('saves Off only for a model that takes no level, and nothing while the answer is unknown', () => {
    expect(savedThinkingLevel('high', 'supported')).toBe('high')
    expect(savedThinkingLevel('high', 'unsupported')).toBe('off')
    expect(savedThinkingLevel('high', 'unknown')).toBeUndefined()
    expect(savedThinkingLevel('high', 'failed')).toBeUndefined()
    expect(savedThinkingLevel('high', 'no-model')).toBeUndefined()
  })
})
