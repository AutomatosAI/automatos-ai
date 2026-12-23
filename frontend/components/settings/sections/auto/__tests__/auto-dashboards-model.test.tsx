/**
 * PRD-300 — the model for dashboards in the Auto section, under Auto's model: "Same as Auto" by default (the read's
 * null), a model chosen with the same closed field and list as Auto's model (`purpose="auto"`) and saved as its own
 * pair, Auto's model untouched; Reset on a chosen one takes it back to "Same as Auto" through the reset route; a
 * reader sees the words.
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
vi.mock('@/components/models/model-field', () => ({
  ModelField: (props: {
    label: string
    purpose: string
    value: { model_id?: string; provider?: string }
    onChange: (modelId: string, provider: string) => void
  }) => (
    <span data-testid="model-field" data-purpose={props.purpose} data-label={props.label}>
      <span data-testid="model-field-value">{`${props.value.model_id}|${props.value.provider}`}</span>
      <button type="button" onClick={() => props.onChange('amazon.nova-lite-v1:0', 'Bedrock')}>Pick a model</button>
    </span>
  ),
}))

import { SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import { DASHBOARDS_SAME_TEST_ID } from '../dashboards-model-row'
import { DASHBOARDS_MODEL_LABEL, SAME_AS_AUTO } from '../copy'
import { autoRead } from './auto-read-fixture'
import { RESET_ROUTE, ROUTE, renderAuto, serve } from './auto-fixture'

const ROW = 'auto-row-dashboards_model.model_id'
const STRONGER = { provider: 'anthropic', model_id: 'claude-opus-5-5' }
const PATHS = ['dashboards_model.provider', 'dashboards_model.model_id']

async function dashboardsRow() {
  fireEvent.click(await screen.findByRole('button', { name: 'Open all' }))
  return within(await screen.findByTestId(ROW))
}

function readWith(dashboards: typeof STRONGER | null, stored: readonly string[] = []) {
  const read = autoRead()
  return autoRead({
    dashboards_model: dashboards,
    stored: [...read.stored, ...stored],
    reset_paths: [...read.reset_paths, ...PATHS],
    defaults: { ...read.defaults, dashboards_model: null },
  })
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

describe('the model for dashboards', () => {
  it('says "Same as Auto" by default, with the same field and list as Auto\'s model', async () => {
    serve(api, { read: readWith(null) })
    renderAuto(false)
    const row = await dashboardsRow()
    expect(row.getByText(DASHBOARDS_MODEL_LABEL)).toBeInTheDocument()
    expect(row.getByTestId(DASHBOARDS_SAME_TEST_ID)).toHaveTextContent(SAME_AS_AUTO)
    expect(row.getByTestId('model-field')).toHaveAttribute('data-purpose', 'auto')
    expect(row.getByTestId('model-field')).toHaveAttribute('data-label', DASHBOARDS_MODEL_LABEL)
    expect(row.queryByRole('button', { name: `Reset ${DASHBOARDS_MODEL_LABEL}` })).toBeNull()
  })

  it('saves a choice as its own pair, its provider in the catalogue spelling, and leaves Auto\'s model alone', async () => {
    serve(api, { read: readWith(null) })
    renderAuto(false)
    const row = await dashboardsRow()
    fireEvent.click(row.getByRole('button', { name: 'Pick a model' }))
    expect(row.getByTestId('model-field-value')).toHaveTextContent('amazon.nova-lite-v1:0|Bedrock')
    expect(row.queryByTestId(DASHBOARDS_SAME_TEST_ID)).toBeNull()
    const bar = screen.getByTestId(SECTION_SAVE_BAR_TEST_ID)
    await act(async () => { fireEvent.click(within(bar).getByRole('button', { name: 'Save' })) })
    expect(api.put).toHaveBeenCalledWith(ROUTE, expect.objectContaining({
      dashboards_model: { provider: 'bedrock', model_id: 'amazon.nova-lite-v1:0' },
    }))
    expect(api.put.mock.calls[0][1]).not.toHaveProperty('llm')
  })

  it('resets a chosen model to "Same as Auto" through the reset route', async () => {
    serve(api, { read: readWith(STRONGER, PATHS) })
    api.post.mockResolvedValue(readWith(null))
    renderAuto(false)
    const row = await dashboardsRow()
    expect(row.getByTestId('model-field-value')).toHaveTextContent('claude-opus-5-5|anthropic')
    await act(async () => { fireEvent.click(row.getByRole('button', { name: `Reset ${DASHBOARDS_MODEL_LABEL}` })) })
    expect(api.post).toHaveBeenCalledWith(RESET_ROUTE, { path: 'dashboards_model.model_id' })
    await waitFor(() => expect(row.getByTestId(DASHBOARDS_SAME_TEST_ID)).toHaveTextContent(SAME_AS_AUTO))
    expect(api.put).not.toHaveBeenCalled()
  })

  it('shows a reader the words, with no field', async () => {
    serve(api, { read: readWith(null) })
    renderAuto(true)
    const row = await dashboardsRow()
    expect(row.getByTestId('setting-row-value')).toHaveTextContent(SAME_AS_AUTO)
    expect(row.queryByTestId('model-field')).toBeNull()
  })
})
