/**
 * PRD-293 US-205: Auto's thinking dial offers Off, Low, Medium and High, and shows Off when nothing
 * is stored. It asks the catalogue about Auto's model, and the answer carries the server's own rule
 * (`takes_thinking_level`): the dial is open only when the level reaches the model. It is locked while
 * the answer is read, locked with Retry when the read failed, and locked with the reason when the
 * model's provider takes no level, and locked with no read while no model is chosen. A locked dial shows
 * Off. The tab's saves send Off only when the catalogue answered that the model takes no level; while the
 * answer is unknown they send no level, so the stored one stays.
 */
import React from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'

const api = vi.hoisted(() => ({ get: vi.fn(), request: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('@/components/models/model-field', async () => ({ ModelField: (await import('./model-field-stub')).ModelFieldStub }))
vi.mock('../harness-settings-section', () => ({ HarnessSettingsSection: () => null }))
vi.mock('../orchestrator-heartbeat-section', () => ({ OrchestratorHeartbeatSection: () => null }))
vi.mock('../orchestrator-soul-section', () => ({ OrchestratorSoulSection: () => null }))

interface MockSelectProps {
  value?: string
  onValueChange: (value: string) => void
  disabled?: boolean
  children?: React.ReactNode
}

vi.mock('@/components/ui/select', () => ({
  Select: ({ value, onValueChange, disabled, children }: MockSelectProps) => (
    <select data-testid="thinking-level" value={value} disabled={disabled} onChange={(e) => onValueChange(e.target.value)}>
      {children}
    </select>
  ),
  SelectTrigger: ({ children }: { children?: React.ReactNode }) => <>{children}</>,
  SelectValue: () => null,
  SelectContent: ({ children }: { children?: React.ReactNode }) => <>{children}</>,
  SelectItem: ({ value, children }: { value: string; children?: React.ReactNode }) => <option value={value}>{children}</option>,
}))

import { CATALOG_PATH } from '@/components/models/catalog-query'
import type { CatalogAnswer, CatalogModel } from '@/components/models/model-types'
import { resetModelPolicyCache } from '@/hooks/use-model-policy'
import SystemLLMSettingsTab from '../SystemLLMSettingsTab'
import { OrchestratorLLMSection, thinkingSupport } from '../orchestrator-llm-section'
import {
  THINKING_CHECKING, THINKING_HELP, THINKING_NO_MODEL, THINKING_READ_FAILED, THINKING_UNSUPPORTED,
  fallbackOrchestratorConfig, savedThinkingLevel, shownThinkingLevel,
} from '../orchestrator-settings-config'
import type { OrchestratorConfig } from '../orchestrator-settings-config'

const MODEL = 'openai/gpt-6'
const PROVIDER = 'openrouter'
const ROUTE = '/api/workspaces/current/orchestrator'

/** A catalogue row for Auto's model: marked or not, and whether the server sends it a level. */
function model(supportsReasoning: boolean | null, takes: boolean = supportsReasoning === true): CatalogModel {
  return {
    model_id: MODEL, serving_provider: PROVIDER, supports_reasoning: supportsReasoning, takes_thinking_level: takes,
  } as CatalogModel
}

function answer(models: CatalogModel[], total = models.length): CatalogAnswer {
  return { models, total, provider_groups: [] }
}

function config(level?: string): OrchestratorConfig {
  const base = fallbackOrchestratorConfig()
  return {
    ...base,
    thinking_level: level ?? base.thinking_level,
    llm: { provider: PROVIDER, model_id: MODEL, temperature: 0.7, max_tokens: 4000 },
  }
}

type Reply = CatalogAnswer | Error | Promise<never>

/** The catalogue answers each read in turn with the next reply; the last one repeats. */
function catalogue(...replies: Reply[]) {
  const left = [...replies]
  api.get.mockImplementation(async (path: string) => {
    if (!path.startsWith(CATALOG_PATH)) throw new Error(`unmocked ${path}`)
    const reply = left.length > 1 ? left.shift()! : left[0]
    if (reply instanceof Error) throw reply
    return reply
  })
}

function draw(orchConfig: OrchestratorConfig, onOrchChange = vi.fn()) {
  render(
    <OrchestratorLLMSection
      orchConfig={orchConfig}
      saving={false}
      onLLMChange={vi.fn()}
      onLLMPatch={vi.fn()}
      onOrchChange={onOrchChange}
      onSave={vi.fn()}
      onReset={vi.fn()}
    />,
  )
  return onOrchChange
}

function dial(): HTMLSelectElement {
  return screen.getByTestId('thinking-level') as HTMLSelectElement
}

function note(): HTMLElement {
  return screen.getByTestId('thinking-level-note')
}

/** The tab's load answers `orchConfig`; a save answers nothing. */
function served(orchConfig: OrchestratorConfig) {
  api.request.mockImplementation(async (route: string, init?: { method?: string }) => {
    if (route === ROUTE && !init) return orchConfig
    if (route === ROUTE) return {}
    throw new Error(`unmocked ${route}`)
  })
}

/** What the save behind `button` sent, as JSON, once the button can be pressed. */
async function saved(button: RegExp = /Save Orchestrator Settings/): Promise<Record<string, unknown>> {
  await waitFor(() => expect(screen.getByRole('button', { name: button })).not.toBeDisabled())
  fireEvent.click(screen.getByRole('button', { name: button }))
  await waitFor(() => expect(api.request).toHaveBeenCalledWith(ROUTE, expect.objectContaining({ method: 'PUT' })))
  const put = api.request.mock.calls.find(([route, init]) => route === ROUTE && init?.method === 'PUT')
  return JSON.parse(put![1].body)
}

beforeEach(() => {
  api.get.mockReset()
  api.request.mockReset()
  resetModelPolicyCache()
})

afterEach(cleanup)

describe("Auto's thinking dial", () => {
  it('offers Off, Low, Medium and High, and shows Off for a new workspace', async () => {
    catalogue(answer([model(true)]))
    draw(config())

    await waitFor(() => expect(dial().disabled).toBe(false))
    expect(Array.from(dial().options).map((option) => option.textContent)).toEqual(['Off', 'Low', 'Medium', 'High'])
    expect(dial().value).toBe('off')
    expect(note()).toHaveTextContent(THINKING_HELP)
  })

  it('asks the catalogue about Auto\'s own model, on its provider', async () => {
    catalogue(answer([model(true)]))
    draw(config())

    await waitFor(() => expect(api.get).toHaveBeenCalledWith(expect.stringContaining(CATALOG_PATH)))
    const path = api.get.mock.calls.map(([called]) => String(called)).find((called) => called.startsWith(CATALOG_PATH))
    const params = new URL(`http://x${path}`).searchParams
    expect(params.get('purpose')).toBe('list')
    expect(params.get('search')).toBe(MODEL)
    expect(params.get('provider')).toBe(PROVIDER)
  })

  it('saves the level chosen on a model the level reaches', async () => {
    catalogue(answer([model(true)]))
    const onOrchChange = draw(config('medium'))

    await waitFor(() => expect(dial().value).toBe('medium'))
    expect(dial().disabled).toBe(false)
    fireEvent.change(dial(), { target: { value: 'high' } })
    expect(onOrchChange).toHaveBeenCalledWith('thinking_level', 'high')
  })

  it('is locked at Off while the catalogue is read', async () => {
    catalogue(new Promise<never>(() => undefined))   // never answers
    draw(config('high'))

    await waitFor(() => expect(api.get).toHaveBeenCalledWith(expect.stringContaining(CATALOG_PATH)))
    expect(dial().disabled).toBe(true)
    expect(dial().value).toBe('off')
    expect(note()).toHaveTextContent(THINKING_CHECKING)
  })

  it('is locked, with the reason, on a model the catalogue does not mark', async () => {
    catalogue(answer([model(false)]))
    draw(config('high'))

    await waitFor(() => expect(note()).toHaveTextContent(THINKING_UNSUPPORTED))
    expect(dial().disabled).toBe(true)
    expect(dial().value).toBe('off')
  })

  it('is locked on a marked model whose provider the server sends no level', async () => {
    catalogue(answer([model(true, false)]))
    draw(config('high'))

    await waitFor(() => expect(note()).toHaveTextContent(THINKING_UNSUPPORTED))
    expect(dial().disabled).toBe(true)
  })

  it('is locked on a model the catalogue does not list', async () => {
    catalogue(answer([]))
    draw(config('low'))

    await waitFor(() => expect(screen.getByText(THINKING_UNSUPPORTED)).toBeInTheDocument())
    expect(dial().disabled).toBe(true)
  })

  it('says a failed read, stays locked, and reads again on Retry', async () => {
    catalogue(new Error('503'), answer([model(true)]))
    draw(config('low'))

    await waitFor(() => expect(note()).toHaveTextContent(THINKING_READ_FAILED))
    expect(dial().disabled).toBe(true)
    expect(dial().value).toBe('off')

    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))

    await waitFor(() => expect(dial().disabled).toBe(false))
    expect(dial().value).toBe('low')
    expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull()
  })
})

describe('The tab saves the level the dial shows', () => {
  it('sends Off for a stored level once the catalogue says the model takes none', async () => {
    served(config('high'))
    catalogue(answer([model(false)]))
    render(<SystemLLMSettingsTab />)

    await waitFor(() => expect(note()).toHaveTextContent(THINKING_UNSUPPORTED))
    expect((await saved()).thinking_level).toBe('off')
  })

  it('sends the stored level when the dial is open', async () => {
    served(config('high'))
    catalogue(answer([model(true)]))
    render(<SystemLLMSettingsTab />)

    await waitFor(() => expect(dial().disabled).toBe(false))
    expect((await saved()).thinking_level).toBe('high')
  })

  it('sends no level while the catalogue is read, from either save', async () => {
    served(config('high'))
    catalogue(new Promise<never>(() => undefined))   // never answers
    render(<SystemLLMSettingsTab />)

    await waitFor(() => expect(note()).toHaveTextContent(THINKING_CHECKING))
    expect(await saved()).not.toHaveProperty('thinking_level')
    api.request.mockClear()
    expect(await saved(/Save LLM Settings/)).not.toHaveProperty('thinking_level')
  })

  it('sends no level after the catalogue read failed', async () => {
    served(config('high'))
    catalogue(new Error('503'))
    render(<SystemLLMSettingsTab />)

    await waitFor(() => expect(note()).toHaveTextContent(THINKING_READ_FAILED))
    expect(await saved()).not.toHaveProperty('thinking_level')
  })
})

describe('With no model chosen', () => {
  const noModel = (): OrchestratorConfig => ({ ...config('high'), llm: { ...config().llm!, model_id: '' } })

  it('locks the dial at Off, says a model must be chosen first, and reads no catalogue', async () => {
    catalogue(answer([model(true)]))
    draw(noModel())

    await waitFor(() => expect(note()).toHaveTextContent(THINKING_NO_MODEL))
    expect(dial().disabled).toBe(true)
    expect(dial().value).toBe('off')
    expect(api.get).not.toHaveBeenCalledWith(expect.stringContaining(CATALOG_PATH))
  })

  it('saves no level', async () => {
    served(noModel())
    catalogue(answer([model(true)]))
    render(<SystemLLMSettingsTab />)

    await waitFor(() => expect(api.request).toHaveBeenCalledWith(ROUTE))
    expect(note()).toHaveTextContent(THINKING_NO_MODEL)
    expect(await saved()).not.toHaveProperty('thinking_level')
  })
})

describe('thinkingSupport and shownThinkingLevel', () => {
  it('reads one catalogue answer', () => {
    expect(thinkingSupport(answer([model(true)]), MODEL)).toBe('supported')
    expect(thinkingSupport(answer([model(true, false)]), MODEL)).toBe('unsupported')
    expect(thinkingSupport(answer([model(null)]), MODEL)).toBe('unsupported')
    expect(thinkingSupport(answer([]), MODEL)).toBe('unsupported')
    expect(thinkingSupport(answer([], 500), MODEL)).toBe('unknown')
    expect(thinkingSupport(undefined, MODEL)).toBe('unknown')
    expect(thinkingSupport(answer([model(true)]), '')).toBe('unknown')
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
