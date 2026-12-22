/**
 * PRD-293 US-404 (PRD-287 US-303, PRD-236 US-302, D18) — Auto's model in the Auto section: the closed model field for
 * Auto with the stored pair, saying when Auto follows the install's default; the install's lock notice above it when
 * the policy locks models; a pick saved as the pair, and the save's answer put in place; Reset on a chosen model
 * returning Auto to the install's default; and none of the fields that never reached Auto (Top P, the penalties,
 * stop sequences, request timeout, retries, concurrency, cache) nor the old provider and model lists.
 */
import { act, cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), put: vi.fn(), post: vi.fn(), request: vi.fn() }))
const policy = vi.hoisted(() => ({ locked: true }))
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
vi.mock('@/hooks/use-model-policy', () => ({ useModelPolicy: () => policy }))
vi.mock('@/components/settings/ModelPolicyNotice', () => ({
  ModelPolicyNotice: ({ locked }: { locked: boolean }) => (locked ? <p data-testid="policy-notice" /> : null),
}))
vi.mock('@/components/settings/what-auto-depends-on', () => import('./depends-on-double'))
vi.mock('@/components/models/model-field', () => ({
  ModelField: (props: {
    purpose: string
    followsInstallDefault?: boolean
    value: { model_id?: string; provider?: string }
    onChange: (modelId: string, provider: string) => void
  }) => (
    <span data-testid="model-field" data-purpose={props.purpose} data-follows={String(Boolean(props.followsInstallDefault))}>
      <span data-testid="model-field-value">{`${props.value.model_id}|${props.value.provider}`}</span>
      <button type="button" onClick={() => props.onChange('amazon.nova-lite-v1:0', 'Bedrock')}>Pick a model</button>
    </span>
  ),
}))

import { SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import { MODEL, PROVIDER, autoRead } from './auto-read-fixture'
import { RESET_ROUTE, ROUTE, renderAuto, serve } from './auto-fixture'

const GONE = [
  /\bTop P\b/i, /Frequency Penalty/i, /Presence Penalty/i, /Stop Sequences/i, /Request Timeout/i, /Retry Attempts/i,
  /Concurrent Requests/i, /Cache TTL/i, /Local Model/, /LLM Provider/, /LLM Model/, /free tier/i,
]
const FOLLOWING = { provider: PROVIDER, model_id: MODEL, temperature: 0.4, max_tokens: 4000, follows_install_default: true }
const INSTALL_DEFAULT = { provider: 'anthropic', model_id: 'claude-sonnet-5-5', temperature: 0.4, max_tokens: 4000, follows_install_default: true }

async function modelCard() {
  fireEvent.click(await screen.findByRole('button', { name: 'Open all' }))
  return within(await screen.findByTestId('auto-card-model'))
}

async function pressSave() {
  const bar = screen.getByTestId(SECTION_SAVE_BAR_TEST_ID)
  await act(async () => { fireEvent.click(within(bar).getByRole('button', { name: 'Save' })) })
}

/** Auto's own model row: the Model card also holds the model for dashboards (PRD-300), drawn with the same field. */
function autoModelRow(card: ReturnType<typeof within>) {
  return within(card.getByTestId('auto-row-llm.model_id'))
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

describe("Auto's model", () => {
  it('draws the closed field for Auto with the stored pair, under the install lock notice, and no dead field', async () => {
    serve(api, { read: autoRead({ llm: FOLLOWING }) })
    renderAuto(false)
    const card = within(await screen.findByTestId('auto-card-model'))
    expect(card.getByTestId('policy-notice')).toBeInTheDocument()
    expect(autoModelRow(card).getByTestId('model-field')).toHaveAttribute('data-purpose', 'auto')
    expect(autoModelRow(card).getByTestId('model-field')).toHaveAttribute('data-follows', 'true')
    expect(autoModelRow(card).getByTestId('model-field-value')).toHaveTextContent(`${MODEL}|${PROVIDER}`)
    for (const label of GONE) expect(screen.queryAllByText(label)).toHaveLength(0)
    expect(screen.queryByRole('button', { name: /Advanced Performance Settings/ })).toBeNull()
  })

  it('saves a pick as the pair, its provider in the catalogue spelling, and no longer follows the default', async () => {
    serve(api, { read: autoRead({ llm: FOLLOWING }) })
    renderAuto(false)
    const card = await modelCard()
    expect(autoModelRow(card).getByTestId('model-field')).toHaveAttribute('data-follows', 'true')
    fireEvent.click(autoModelRow(card).getByRole('button', { name: 'Pick a model' }))
    expect(autoModelRow(card).getByTestId('model-field')).toHaveAttribute('data-follows', 'false')
    expect(autoModelRow(card).getByTestId('model-field-value')).toHaveTextContent('amazon.nova-lite-v1:0|Bedrock')
    await pressSave()
    expect(api.put).toHaveBeenCalledWith(ROUTE, expect.objectContaining({
      llm: { provider: 'bedrock', model_id: 'amazon.nova-lite-v1:0' },
    }))
  })

  it("puts the save's answer in place: a model saved as the install's default follows it again", async () => {
    serve(api)
    renderAuto(false)
    const card = await modelCard()
    fireEvent.click(autoModelRow(card).getByRole('button', { name: 'Pick a model' }))
    const served = api.get.getMockImplementation() as (path: string) => Promise<unknown>
    api.get.mockImplementation((path: string) => (path === ROUTE ? new Promise(() => undefined) : served(path)))
    api.put.mockImplementationOnce(() => Promise.resolve({ status: 'saved', orchestrator: { llm: INSTALL_DEFAULT } }))
    await pressSave()
    await waitFor(() => expect(autoModelRow(card).getByTestId('model-field')).toHaveAttribute('data-follows', 'true'))
    expect(autoModelRow(card).getByTestId('model-field-value')).toHaveTextContent('claude-sonnet-5-5|anthropic')
  })

  it("offers Reset on a chosen model, which returns Auto to the install's default through the reset route", async () => {
    serve(api, { read: autoRead({ stored: ['llm.provider', 'llm.model_id'] }) })
    api.post.mockResolvedValue(autoRead({ llm: INSTALL_DEFAULT, stored: [] }))
    renderAuto(false)
    const card = await modelCard()
    expect(autoModelRow(card).getByTestId('model-field')).toHaveAttribute('data-follows', 'false')
    const row = within(card.getByTestId('auto-row-llm.model_id'))
    await act(async () => { fireEvent.click(row.getByRole('button', { name: 'Reset Model' })) })
    expect(api.post).toHaveBeenCalledWith(RESET_ROUTE, { path: 'llm.model_id' })
    await waitFor(() => expect(autoModelRow(card).getByTestId('model-field')).toHaveAttribute('data-follows', 'true'))
    expect(autoModelRow(card).getByTestId('model-field-value')).toHaveTextContent('claude-sonnet-5-5|anthropic')
    expect(api.put).not.toHaveBeenCalled()
  })
})
