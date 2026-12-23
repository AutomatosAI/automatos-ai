/**
 * PRD-293 US-404 (PRD-284, PRD-285 US-303) — the install's lock notice on Auto's model card, drawn by the real
 * notice: its sentence names the install's own model server and its host when the lock is on one, and the card
 * still draws Auto's closed field on the stored pair, with no provider list, no free tier and no Local Model.
 * In its own file: the other model tests replace the notice with a stand-in.
 */
import { cleanup, fireEvent, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ModelPolicy } from '@/lib/api/model-policy'

const api = vi.hoisted(() => ({ get: vi.fn(), put: vi.fn(), post: vi.fn(), request: vi.fn() }))
const HOST = 'http://10.0.0.5:8000'
const policy = vi.hoisted((): { current: ModelPolicy | null } => ({ current: null }))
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
vi.mock('@/hooks/use-model-policy', () => ({ useModelPolicy: () => policy.current }))
vi.mock('@/components/settings/what-auto-depends-on', () => import('./depends-on-double'))
vi.mock('@/components/models/model-field', () => ({
  ModelField: (props: { purpose: string; value: { model_id?: string; provider?: string } }) => (
    <span data-testid="model-field" data-purpose={props.purpose}>
      <span data-testid="model-field-value">{`${props.value.model_id}|${props.value.provider}`}</span>
    </span>
  ),
}))

import { MODEL_POLICY_LOCKED_NOTICE } from '@/lib/api/model-policy'
import { autoRead } from './auto-read-fixture'
import { renderAuto, serve } from './auto-fixture'

/** A lock on the install's own model server, as `/api/models/policy` answers it (PRD-285 §5.9). */
const OWN_SERVER_POLICY: ModelPolicy = {
  locked: true, provider: 'own_server', allowed_models: ['llama-3.3-70b-instruct'],
  default_model: 'llama-3.3-70b-instruct', system_model: null, embedding_model: null,
  provider_label: 'Your own model server', host: HOST,
}
const OWN_SERVER_LLM = { provider: 'own_server', model_id: 'llama-3.3-70b-instruct', temperature: 0.7, max_tokens: 4000 }

/** Auto's own model row: the Model card also holds the model for dashboards (PRD-300), drawn with the same field. */
function autoModelRow(card: ReturnType<typeof within>) {
  return within(card.getByTestId('auto-row-llm.model_id'))
}

beforeEach(() => {
  window.localStorage.clear()
  policy.current = OWN_SERVER_POLICY
  Object.values(api).forEach((mock) => mock.mockReset())
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe("Auto's model under the install's lock", () => {
  it('names the own model server and its host, and draws the closed field on the stored pair', async () => {
    serve(api, { read: autoRead({ llm: OWN_SERVER_LLM }) })
    renderAuto(false)
    fireEvent.click(await screen.findByRole('button', { name: 'Open all' }))
    const card = within(await screen.findByTestId('auto-card-model'))
    expect(card.getByTestId('model-policy-locked-notice').textContent).toBe(
      `${MODEL_POLICY_LOCKED_NOTICE}: Your own model server at ${HOST}`,
    )
    expect(autoModelRow(card).getByTestId('model-field')).toHaveAttribute('data-purpose', 'auto')
    expect(autoModelRow(card).getByTestId('model-field-value')).toHaveTextContent('llama-3.3-70b-instruct|own_server')
    for (const gone of [/free tier/i, /Local Model/, /LLM Provider/, /LLM Model/]) {
      expect(screen.queryAllByText(gone)).toHaveLength(0)
    }
  })

  it('says the plain sentence under a lock that names no server', async () => {
    policy.current = { ...OWN_SERVER_POLICY, provider: 'bedrock', provider_label: null, host: null }
    serve(api)
    renderAuto(false)
    const card = within(await screen.findByTestId('auto-card-model'))
    expect(card.getByTestId('model-policy-locked-notice').textContent).toBe(MODEL_POLICY_LOCKED_NOTICE)
  })
})
