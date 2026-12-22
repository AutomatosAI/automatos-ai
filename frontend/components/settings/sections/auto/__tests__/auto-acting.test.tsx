/**
 * PRD-293 US-404, US-214 (PRD-268 §6.9) — acting on its own, in the Auto section. An editor or a viewer reads the
 * workspace's switch and limits from the settings read (which answers every member), as text with who can change
 * them, and is never offered to put limits stored wrong back. An owner or an admin flips the switch at once (a
 * refusal puts it back and says why), saves only the limits that changed with the section's Save, is told when one
 * is out of range, and can put limits stored wrong back to their defaults.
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

import { SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import { CAP_NAMES } from '@/lib/proactive/settings'
import { CAP_COPY, MODE_LINES, RESET_CAPS, WHO_CAN_CHANGE, WORKSPACE_SWITCH_LABEL } from '../copy'
import { PROACTIVE_ROUTE, asked, renderAuto, serve } from './auto-fixture'

const STORED_WRONG = 'The saved limits do not fit this install. Put them back to their defaults to resume.'

function refusal(status: number, detail: string, code?: string): Error {
  return Object.assign(new Error(detail), { status, body: code ? { code, detail } : { detail } })
}

async function actingCard() {
  fireEvent.click(await screen.findByRole('button', { name: 'Open all' }))
  return within(await screen.findByTestId('auto-card-acting'))
}

function saveBar() {
  return screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)
}

async function pressSave() {
  await act(async () => { fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })) })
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

describe('Acting on its own, for an editor or a viewer', () => {
  it('reads the switch, the mode and every limit from the settings read, as text with who can change them', async () => {
    serve(api)
    renderAuto(true)
    const card = await actingCard()
    await waitFor(() => expect(card.getByTestId('proactive-switch')).toHaveTextContent('On'))
    expect(card.queryByRole('switch')).toBeNull()
    expect(card.getByTestId('proactive-switch')).toHaveTextContent(WHO_CAN_CHANGE)
    expect(card.getByText(MODE_LINES.live)).toBeInTheDocument()
    expect(within(card.getByTestId('proactive-cap-max_model_runs_per_day')).getByTestId('setting-row-value')).toHaveTextContent('40')
    expect(card.queryAllByRole('spinbutton')).toHaveLength(0)
    expect(asked(api, 'request')).toContain(PROACTIVE_ROUTE)
    expect(saveBar()).toBeNull()
  })

  it('is told limits are stored wrong and offered nothing', async () => {
    serve(api, { proactive: refusal(409, STORED_WRONG, 'caps_stored_wrong') })
    renderAuto(true)
    const card = await actingCard()
    expect(await card.findByTestId('acting-read-failed')).toHaveTextContent(STORED_WRONG)
    expect(card.queryByRole('button', { name: RESET_CAPS })).toBeNull()
  })
})

describe('Acting on its own, a failed read', () => {
  it('says so, offers Retry, and Retry reads it again', async () => {
    serve(api, { proactive: refusal(503, 'Service unavailable', 'unavailable') })
    renderAuto(false)
    const card = await actingCard()
    const failed = within(await card.findByTestId('acting-read-failed'))

    serve(api)
    fireEvent.click(failed.getByRole('button', { name: 'Retry' }))
    expect(await card.findByTestId('proactive-switch')).toBeInTheDocument()
    expect(card.queryByTestId('acting-read-failed')).toBeNull()
  })
})

describe('Acting on its own, for an owner or an admin', () => {
  it('puts limits stored wrong back to their defaults: every limit sent as null', async () => {
    serve(api, { proactive: refusal(409, STORED_WRONG, 'caps_stored_wrong') })
    renderAuto(false)
    const card = await actingCard()
    fireEvent.click(await card.findByRole('button', { name: RESET_CAPS }))
    const nulls = Object.fromEntries(CAP_NAMES.map((name) => [name, null]))
    await waitFor(() => expect(api.put).toHaveBeenCalledWith(PROACTIVE_ROUTE, { caps: nulls }))
  })

  it('flips the switch at once; a refusal puts it back and says why', async () => {
    serve(api)
    api.put.mockRejectedValueOnce(refusal(403, 'Only a workspace owner or admin can change this.'))
    renderAuto(false)
    const card = await actingCard()
    const toggle = await card.findByRole('switch', { name: WORKSPACE_SWITCH_LABEL })
    await act(async () => { fireEvent.click(toggle) })
    expect(api.put).toHaveBeenCalledWith(PROACTIVE_ROUTE, { enabled: false })
    expect(await card.findByRole('alert')).toHaveTextContent('Only a workspace owner or admin can change this.')
    await waitFor(() => expect(card.getByRole('switch', { name: WORKSPACE_SWITCH_LABEL })).toHaveAttribute('aria-checked', 'true'))
    expect(saveBar()).toBeNull()
  })

  it('saves only the limits that changed with the section Save', async () => {
    serve(api)
    renderAuto(false)
    const card = await actingCard()
    fireEvent.change(await card.findByLabelText(CAP_COPY.max_model_runs_per_day.label), { target: { value: '20' } })
    expect(saveBar()).toHaveTextContent('on Acting on its own')
    await pressSave()
    expect(api.put).toHaveBeenCalledOnce()
    expect(api.put).toHaveBeenCalledWith(PROACTIVE_ROUTE, { caps: { max_model_runs_per_day: 20 } })
    await waitFor(() => expect(saveBar()).toBeNull())
  })

  it('holds a limit out of range: the bar says so, nothing is sent, and what was typed stays', async () => {
    serve(api)
    renderAuto(false)
    const card = await actingCard()
    const field = await card.findByLabelText(CAP_COPY.max_model_runs_per_day.label)
    fireEvent.change(field, { target: { value: '99' } })
    await pressSave()
    expect(within(saveBar() as HTMLElement).getByRole('alert')).toHaveTextContent(
      'The change to the limits was not saved: Check-ins that reach the model, per day: Enter a whole number from 0 to 48.',
    )
    expect(api.put).not.toHaveBeenCalled()
    expect(field).toHaveValue(99)
  })
})

describe('Acting on its own, typing while a save is out', () => {
  it('keeps a limit typed during the save, unsaved, and clears only what was sent', async () => {
    serve(api)
    const served = api.put.getMockImplementation() as (path: string, body: unknown) => Promise<unknown>
    let finish: () => void = () => undefined
    api.put.mockImplementationOnce((path: string, body: unknown) => new Promise((resolve) => { finish = () => resolve(served(path, body)) }))
    renderAuto(false)
    const card = await actingCard()
    const field = await card.findByLabelText(CAP_COPY.max_model_runs_per_day.label)
    fireEvent.change(field, { target: { value: '20' } })
    await pressSave()
    fireEvent.change(field, { target: { value: '25' } })
    await act(async () => { finish() })
    expect(api.put).toHaveBeenCalledWith(PROACTIVE_ROUTE, { caps: { max_model_runs_per_day: 20 } })
    await waitFor(() => expect(field).toHaveValue(25))
    expect(saveBar()).toHaveTextContent('on Acting on its own')
  })
})
