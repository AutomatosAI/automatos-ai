/**
 * PRD-291 — the Model tab inside a stand-in for the agent page, for the tab's tests and the moved tests of
 * the Runtime section's parts (runtime profile, a lean agent's allowed models, memory profile, session tools).
 *
 * The page's two contexts are stand-ins: `useAgentPage()` answers the agent's id, its saved session gaps and
 * whether the person may edit; `useSettingsDraft()` holds the settings form in React state, with the form it
 * started from as the saved one, and records every `setRuntimeField` and `setModelConfig`. "save" reads what
 * the page's Save would send for these fields:
 * `runtimeConfiguration(normalizeRuntimeFields(form.runtime_fields))`, the fragment the settings draft's
 * `agentUpdatePayload` spreads into `configuration`, and the model_config whole.
 *
 * Each load resets the module registry and mocks `apiClient` with the test's own `request`, so the shared
 * lazy import (`lazy-api-client.ts`) hands every read that mock. Session mode is a stand-in too unless the
 * test asks for the real read (`realSessionMode`). The closed model field, the slider and the help mark are
 * stand-ins: they have their own tests, and the slider needs a layout jsdom does not have. So is the catalogue's
 * answer on whether the model takes a thinking level (`useThinkingSupport`, tested with Settings → Auto): the
 * test says it (`thinkingSupport`, 'unsupported' unless given), and the form's `thinking_level` is written
 * through `setField`. The page's own read of the agent (`useAgent`, which the profile fields and the session
 * tools share) is one `request` of `/api/agents/{id}` when the tab is drawn, with no react-query around it.
 *
 * PRD-315 6.5: most of the tab's cards start closed. A test that reads what is in them has them open, as a person
 * who pressed "Open all" before (`cards`, 'open' unless given); `cards: 'start'` draws the tab as it is first seen.
 */
import { useEffect, useState, type ComponentType, type ReactNode } from 'react'
import { render } from '@testing-library/react'
import { vi } from 'vitest'

import type { ThinkingSupport } from '@/components/settings/orchestrator-settings-config'

export type Detail = Record<string, unknown>
export type ApiRequest = (path: string, init?: unknown) => Promise<unknown>

export interface SessionModeStandIn {
  on: boolean | null
  failed: boolean
}

export interface Stand {
  agentPage: unknown
  draft: unknown
  sessionMode: SessionModeStandIn
  thinking: { support: ThinkingSupport; retry: () => void }
}

export interface LoadOptions {
  /** Use the real `useSessionMode` (the shared `/health` query) instead of the stand-in. */
  readonly realSessionMode?: boolean
}

type RuntimeModule = typeof import('@/components/agents/runtime-section')

export interface LoadedModelTab {
  readonly ModelTab: ComponentType
  readonly runtime: RuntimeModule
  readonly stand: Stand
}

const MOCKED = [
  '@/lib/api-client',
  '@/components/agents/page/agent-page-context',
  '@/components/agents/page/draft/settings-draft',
  '@/components/agents/use-session-mode',
  '@/hooks/use-agent-api',
  '@/components/models/model-field',
  '@/components/ui/slider',
  '@/components/ui/help-tooltip',
  '@/components/settings/sections/auto/use-thinking-support',
]

interface AgentRead {
  readonly data?: unknown
  readonly error?: unknown
}

/** `useAgent` over the test's `request`: the agent is read once, whoever asks, and a failed read is its error. */
function agentReadOver(request: ApiRequest) {
  const asked = new Map<string, Promise<unknown>>()
  const readOnce = (agentId: string) => {
    const reading = asked.get(agentId) ?? request(`/api/agents/${agentId}`)
    asked.set(agentId, reading)
    return reading
  }
  return function useAgent(agentId: string): AgentRead {
    const [read, setRead] = useState<AgentRead>({})
    useEffect(() => {
      let live = true
      readOnce(agentId).then(
        (data) => { if (live) setRead({ data }) },
        (error: unknown) => { if (live) setRead({ error }) },
      )
      return () => { live = false }
    }, [agentId])
    return read
  }
}

function mockStandIns(stand: Stand, request: ApiRequest, options: LoadOptions) {
  const useAgent = agentReadOver(request)
  vi.doMock('@/lib/api-client', () => ({ apiClient: { request } }))
  vi.doMock('@/components/agents/page/agent-page-context', () => ({ useAgentPage: () => stand.agentPage }))
  vi.doMock('@/components/agents/page/draft/settings-draft', () => ({ useSettingsDraft: () => stand.draft }))
  vi.doMock('@/hooks/use-agent-api', () => ({ useAgent }))
  if (!options.realSessionMode) {
    vi.doMock('@/components/agents/use-session-mode', () => ({
      useSessionMode: () => stand.sessionMode,
      useSessionModeOn: () => stand.sessionMode.on,
    }))
  }
  vi.doMock('@/components/models/model-field', () => ({
    ModelField: (props: { value: { model_id?: string | null }; disabled?: boolean; onChange: (m: string, p: string) => void }) => (
      <div data-testid="model-field" data-disabled={String(Boolean(props.disabled))}>
        <span data-testid="model-field-value">{props.value.model_id}</span>
        {!props.disabled && <button type="button" onClick={() => props.onChange('picked-model', 'openrouter')}>pick a model</button>}
      </div>
    ),
  }))
  // A plain field with the slider's role: jsdom rounds a range input's value to its step in floating point.
  vi.doMock('@/components/ui/slider', () => ({
    Slider: (props: { 'aria-label'?: string; value: number[]; onValueChange: (v: number[]) => void }) => (
      <input
        role="slider" aria-label={props['aria-label']} aria-valuenow={props.value[0]} value={String(props.value[0])}
        onChange={(e) => props.onValueChange([Number(e.target.value)])}
      />
    ),
  }))
  vi.doMock('@/components/ui/help-tooltip', () => ({ InlineHelp: () => null }))
  vi.doMock('@/components/settings/sections/auto/use-thinking-support', () => ({ useThinkingSupport: () => stand.thinking }))
}

/** The Model tab and the runtime helpers, loaded afresh over the stand-ins. */
export async function loadModelTab(request: ApiRequest, options: LoadOptions = {}): Promise<LoadedModelTab> {
  vi.resetModules()
  const stand: Stand = {
    agentPage: null, draft: null, sessionMode: { on: true, failed: false },
    thinking: { support: 'unsupported', retry: vi.fn() },
  }
  mockStandIns(stand, request, options)
  const { default: ModelTab } = await import('@/components/agents/page/tabs/model-tab')
  const runtime = await import('@/components/agents/runtime-section')
  return { ModelTab, runtime, stand }
}

/** Undo every stand-in; call from `afterEach`. */
export function unloadModelTab() {
  for (const path of MOCKED) vi.doUnmock(path)
  vi.resetModules()
}

export interface RenderOptions {
  readonly agentId?: number
  /** The agent's stored `configuration`. */
  readonly configuration?: Detail
  /** The agent's stored model_config. */
  readonly modelConfig?: Detail
  readonly sessionToolGaps?: readonly unknown[] | null
  readonly canEdit?: boolean
  readonly systemAgent?: boolean
  /** The stand-in's answer for session mode (ignored with `realSessionMode`). */
  readonly sessionMode?: SessionModeStandIn
  /** Whether the model shown takes a thinking level, as the catalogue would answer ('unsupported' unless given). */
  readonly thinkingSupport?: ThinkingSupport
  /** Which cards are open: all of them (unless given), as a first visit has them, or as this browser kept them. */
  readonly cards?: 'open' | 'start' | 'kept'
  /** Wraps the page, e.g. in a QueryClientProvider for the real session mode read. */
  readonly wrapper?: ComponentType<{ children: ReactNode }>
}

export interface RenderedModelTab {
  readonly setRuntimeField: ReturnType<typeof vi.fn>
  readonly setModelConfig: ReturnType<typeof vi.fn>
  /** Every `setField` (the thinking level). */
  readonly setField: ReturnType<typeof vi.fn>
  /** What the page's Save would send: the configuration fragment and the model_config. */
  readonly onSave: ReturnType<typeof vi.fn>
}

export const DEFAULT_AGENT_ID = 7

/** Where this browser keeps which of the tab's cards are open. */
export const KEPT_CARDS_KEY = 'automatos-open-cards.agent.model'
const CARD_IDS = ['runtime', 'folder', 'profiles', 'temperature', 'max_tokens', 'advanced', 'session-tools']

function setCards(cards: RenderOptions['cards'] = 'open') {
  if (cards === 'start') window.localStorage.removeItem(KEPT_CARDS_KEY)
  if (cards === 'open') window.localStorage.setItem(KEPT_CARDS_KEY, JSON.stringify(Object.fromEntries(CARD_IDS.map((id) => [id, true]))))
}

type FormRuntimeFields = ReturnType<RuntimeModule['runtimeFieldsFromConfiguration']>

interface StandInForm {
  readonly model_config: Detail
  readonly runtime_fields: FormRuntimeFields
  readonly thinking_level: string
}

interface PageProps {
  readonly loaded: LoadedModelTab
  readonly options: RenderOptions
  readonly spies: RenderedModelTab
}

function Page({ loaded, options, spies }: PageProps) {
  const { ModelTab, runtime, stand } = loaded
  const [saved] = useState<StandInForm>(() => ({
    model_config: { ...(options.modelConfig ?? {}) },
    runtime_fields: runtime.runtimeFieldsFromConfiguration(options.configuration ?? {}),
    thinking_level: typeof options.configuration?.thinking_level === 'string' ? options.configuration.thinking_level : 'off',
  }))
  const [form, setForm] = useState<StandInForm>(saved)
  stand.agentPage = {
    agentId: options.agentId ?? DEFAULT_AGENT_ID,
    agent: {
      session_tool_gaps: options.sessionToolGaps ?? null,
      configuration: options.configuration ?? {},
      is_system_agent: options.systemAgent ?? false,
    },
    canEdit: options.canEdit ?? true,
  }
  stand.draft = {
    form,
    saved,
    setField: (key: string, value: unknown) => {
      spies.setField(key, value)
      setForm((prev) => ({ ...prev, [key]: value }))
    },
    setRuntimeField: (key: string, value: unknown) => {
      spies.setRuntimeField(key, value)
      setForm((prev) => ({ ...prev, runtime_fields: { ...prev.runtime_fields, [key]: value } as FormRuntimeFields }))
    },
    setModelConfig: (key: string, value: unknown) => {
      spies.setModelConfig(key, value)
      setForm((prev) => ({ ...prev, model_config: { ...prev.model_config, [key]: value } }))
    },
  }
  const save = () => spies.onSave({
    configuration: runtime.runtimeConfiguration(runtime.normalizeRuntimeFields(form.runtime_fields)),
    model_config: form.model_config,
  })
  return (
    <>
      <ModelTab />
      <button type="button" onClick={save}>save</button>
    </>
  )
}

/** Draws the Model tab of a saved agent in the page stand-in. */
export function renderModelTab(loaded: LoadedModelTab, options: RenderOptions = {}): RenderedModelTab {
  const spies: RenderedModelTab = { setRuntimeField: vi.fn(), setModelConfig: vi.fn(), setField: vi.fn(), onSave: vi.fn() }
  loaded.stand.sessionMode = options.sessionMode ?? { on: true, failed: false }
  loaded.stand.thinking = { support: options.thinkingSupport ?? 'unsupported', retry: vi.fn() }
  setCards(options.cards)
  render(<Page loaded={loaded} options={options} spies={spies} />, options.wrapper ? { wrapper: options.wrapper } : undefined)
  return spies
}

/** The configuration fragment the last "save" sent. */
export function lastSavedConfiguration(rendered: RenderedModelTab): Detail {
  const calls = rendered.onSave.mock.calls
  return calls[calls.length - 1][0].configuration
}
