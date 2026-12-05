/**
 * PRD-293 US-205: Auto's thinking dial offers Off, Low, Medium and High, and shows Off when nothing
 * is stored. It asks the catalogue about Auto's model: a model the catalogue marks as one that reasons
 * leaves the dial open; a model it marks otherwise, or does not list, locks the dial with the reason.
 * A catalogue read that fails leaves the dial open (the server still decides what is sent).
 */
import React from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'

const api = vi.hoisted(() => ({ get: vi.fn(), request: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/models/model-field', async () => ({ ModelField: (await import('./model-field-stub')).ModelFieldStub }))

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
import { OrchestratorLLMSection, thinkingSupport } from '../orchestrator-llm-section'
import {
  THINKING_HELP, THINKING_UNSUPPORTED, fallbackOrchestratorConfig, shownThinkingLevel,
} from '../orchestrator-settings-config'
import type { OrchestratorConfig } from '../orchestrator-settings-config'

const MODEL = 'openai/gpt-6'
const PROVIDER = 'openrouter'

function model(supportsReasoning: boolean | null): CatalogModel {
  return { model_id: MODEL, serving_provider: PROVIDER, supports_reasoning: supportsReasoning } as CatalogModel
}

function answer(models: CatalogModel[], total = models.length): CatalogAnswer {
  return { models, total, provider_groups: [] }
}

function config(level?: string): OrchestratorConfig {
  const base = fallbackOrchestratorConfig()
  return {
    ...base,
    thinking_level: level ?? base.thinking_level,
    llm: { provider: PROVIDER, model_id: MODEL, temperature: 0.7, max_tokens: 4000, top_p: 1, frequency_penalty: 0, presence_penalty: 0 },
  }
}

function catalogue(reply: CatalogAnswer | Error) {
  api.get.mockImplementation(async (path: string) => {
    if (!path.startsWith(CATALOG_PATH)) throw new Error(`unmocked ${path}`)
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

    await waitFor(() => expect(api.get).toHaveBeenCalledWith(expect.stringContaining(CATALOG_PATH)))
    expect(Array.from(dial().options).map((option) => option.textContent)).toEqual(['Off', 'Low', 'Medium', 'High'])
    expect(dial().value).toBe('off')
    expect(dial().disabled).toBe(false)
    expect(screen.getByTestId('thinking-level-note')).toHaveTextContent(THINKING_HELP)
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

  it('saves the level chosen on a model that reasons', async () => {
    catalogue(answer([model(true)]))
    const onOrchChange = draw(config('medium'))

    await waitFor(() => expect(api.get).toHaveBeenCalled())
    expect(dial().value).toBe('medium')
    fireEvent.change(dial(), { target: { value: 'high' } })
    expect(onOrchChange).toHaveBeenCalledWith('thinking_level', 'high')
  })

  it('is locked, with the reason, on a model the catalogue does not mark', async () => {
    catalogue(answer([model(false)]))
    draw(config('high'))

    await waitFor(() => expect(dial().disabled).toBe(true))
    expect(dial().value).toBe('off')
    expect(screen.getByTestId('thinking-level-note')).toHaveTextContent(THINKING_UNSUPPORTED)
  })

  it('is locked on a model the catalogue does not list', async () => {
    catalogue(answer([]))
    draw(config('low'))

    await waitFor(() => expect(dial().disabled).toBe(true))
    expect(screen.getByText(THINKING_UNSUPPORTED)).toBeInTheDocument()
  })

  it('stays open when the catalogue cannot be read', async () => {
    catalogue(new Error('503'))
    draw(config('low'))

    await waitFor(() => expect(api.get).toHaveBeenCalledWith(expect.stringContaining(CATALOG_PATH)))
    expect(dial().disabled).toBe(false)
    expect(dial().value).toBe('low')
    expect(screen.queryByText(THINKING_UNSUPPORTED)).toBeNull()
  })
})

describe('thinkingSupport and shownThinkingLevel', () => {
  it('reads one catalogue answer', () => {
    expect(thinkingSupport(answer([model(true)]), MODEL)).toBe('supported')
    expect(thinkingSupport(answer([model(null)]), MODEL)).toBe('unsupported')
    expect(thinkingSupport(answer([]), MODEL)).toBe('unsupported')
    expect(thinkingSupport(answer([], 500), MODEL)).toBe('unknown')
    expect(thinkingSupport(undefined, MODEL)).toBe('unknown')
    expect(thinkingSupport(answer([model(true)]), '')).toBe('unknown')
  })

  it('shows the stored level the dial offers, else Off', () => {
    expect(shownThinkingLevel('high', 'supported')).toBe('high')
    expect(shownThinkingLevel('high', 'unknown')).toBe('high')
    expect(shownThinkingLevel('high', 'unsupported')).toBe('off')
    expect(shownThinkingLevel('minimal', 'supported')).toBe('off')
    expect(shownThinkingLevel(undefined, 'supported')).toBe('off')
  })
})
