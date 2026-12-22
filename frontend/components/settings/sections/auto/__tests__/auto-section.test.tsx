/**
 * PRD-293 US-404 — Settings → Auto on the section frame: who sees what (an owner and an admin change it; an editor
 * and a viewer read every card with who can change it, and get no button, no Save bar, no Run now and no heartbeat
 * history, which is not even asked for); the loading shape; a failed first read shows the failed card with Retry
 * and no form; Save sends only the changed fields; the leave question is asked with an unsaved change and not after
 * Save; a changed row offers Reset, an unchanged one does not; the side column's last review and Run now (a
 * refused run says why); the heartbeat's reports line; the weekly review's three modes, saved alone.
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
  ModelField: ({ value }: { value: { model_id?: string; provider?: string } }) => (
    <span data-testid="model-value">{`${value.provider}|${value.model_id}`}</span>
  ),
}))

import { toast } from 'sonner'

import { HARNESS_HELP_TEXT } from '@/components/settings/orchestrator-settings-config'
import { SECTION_LEAVE_DIALOG_TEST_ID, SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import type { WorkspaceRole } from '@/components/shared/page/manager-rule'
import { settingsAccessOf, settingsSection } from '@/lib/settings/sections'
import type { SettingsPerson } from '@/lib/settings/sections'
import { HEARTBEAT_NOT_READ, NO_HEARTBEAT_YET, RUN_NOW_FAILED, WHO_CAN_CHANGE, momentLine } from '../copy'
import {
  HISTORY_ROUTE, RESET_ROUTE, ROUTE, RUN_ROUTE, asked, autoRead, renderAuto, serve,
} from './auto-fixture'

/** Whether the shell opens Auto read-only for this role (PRD §4.1, D29). */
function readOnlyFor(role: WorkspaceRole): boolean {
  const person: SettingsPerson = {
    role,
    isOperator: false,
    edition: {
      billing: true, sessionMode: false, cloudSync: false, developer: true, multiPerson: true, profileEditable: false,
    },
    hosted: { cloudSyncOn: false },
  }
  return settingsAccessOf(settingsSection('auto'), person) === 'read'
}

function saveBar() {
  return screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)
}

async function openAll() {
  fireEvent.click(await screen.findByRole('button', { name: 'Open all' }))
}

async function row(path: string) {
  return within(await screen.findByTestId(`auto-row-${path}`))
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

describe('Settings → Auto, who sees what', () => {
  it.each(['owner', 'admin'] as const)('%s: changes it, with Run now, the last heartbeat and Reset this section', async (role) => {
    expect(readOnlyFor(role)).toBe(false)
    vi.mocked(toast.error).mockClear()
    serve(api)
    renderAuto(readOnlyFor(role))
    await openAll()
    expect((await row('llm.temperature')).getByLabelText('Temperature')).toHaveValue(0.4)
    expect(await screen.findByRole('button', { name: 'Run now' })).toBeInTheDocument()
    const result = within(await screen.findByTestId('last-heartbeat-result'))
    for (const line of ['Passed', momentLine('2026-12-05T14:30:00Z') as string, '120 tokens used', 'Nothing needed attention.']) {
      expect(result.getByText(line)).toBeInTheDocument()
    }
    expect(screen.getByTestId('auto-reset-section')).toBeInTheDocument()
    expect([...asked(api, 'get'), ...asked(api, 'request')].some((path) => path.includes('/api/system-settings'))).toBe(false)
    expect(toast.error).not.toHaveBeenCalled()
    expect(screen.queryByText(WHO_CAN_CHANGE)).toBeNull()
    expect(saveBar()).toBeNull()
  })

  it.each(['editor', 'viewer'] as const)('%s: reads every card as text with who can change it, and never asks for the history', async (role) => {
    expect(readOnlyFor(role)).toBe(true)
    serve(api)
    renderAuto(readOnlyFor(role))
    await openAll()
    for (const card of ['model', 'thinking', 'personality', 'acting', 'heartbeat', 'review']) {
      expect(within(screen.getByTestId(`auto-card-${card}`)).getAllByRole('button')[0]).toHaveAttribute('aria-expanded', 'true')
    }
    expect((await row('llm.temperature')).getByTestId('setting-row-value')).toHaveTextContent('0.4')
    expect((await row('llm.temperature')).getByText(WHO_CAN_CHANGE)).toBeInTheDocument()
    expect((await row('llm.temperature')).queryByRole('button', { name: 'Reset Temperature' })).toBeNull()
    expect(screen.queryAllByRole('textbox')).toHaveLength(0)
    expect(screen.queryAllByRole('spinbutton')).toHaveLength(0)
    expect(screen.queryAllByRole('radio')).toHaveLength(0)
    expect(screen.queryByRole('button', { name: 'Run now' })).toBeNull()
    expect(screen.queryByTestId('last-heartbeat')).toBeNull()
    expect(screen.queryByTestId('auto-reset-section')).toBeNull()
    expect(screen.getByTestId('last-review')).toHaveTextContent('Open the review')
    expect(asked(api, 'request')).not.toContain(HISTORY_ROUTE)
    expect(saveBar()).toBeNull()
  })
})

describe('Settings → Auto, its cards (PRD-315 1.10)', () => {
  const cardHeader = (card: string) => within(screen.getByTestId(`auto-card-${card}`)).getAllByRole('button')[0]

  it('comes back with its cards as they were left', async () => {
    serve(api)
    const { unmount } = renderAuto(false)
    await screen.findByTestId('auto-card-model')
    fireEvent.click(cardHeader('heartbeat'))
    unmount()
    renderAuto(false)
    await screen.findByTestId('auto-card-model')
    expect(cardHeader('heartbeat')).toHaveAttribute('aria-expanded', 'true')
    expect(cardHeader('model')).toHaveAttribute('aria-expanded', 'false')
  })

  it('draws Open all above every card, what Auto depends on included', async () => {
    serve(api)
    renderAuto(false)
    const dependsOn = await screen.findByTestId('what-auto-depends-on')
    const openAllButton = screen.getByRole('button', { name: 'Open all' })
    expect(openAllButton.compareDocumentPosition(dependsOn) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  })
})

describe('Settings → Auto, its first read', () => {
  it('holds the shape of the cards in both columns while the read is out', async () => {
    serve(api)
    api.get.mockImplementation(() => new Promise(() => undefined))
    renderAuto(false)
    expect(await screen.findByText('Loading Auto…')).toBeInTheDocument()
    expect(screen.getAllByTestId('skeleton-card')).toHaveLength(5)
    expect(screen.queryByTestId('auto-card-model')).toBeNull()
    expect(saveBar()).toBeNull()
  })

  it('shows the failed card with Retry and no form when the read fails; Retry reads again', async () => {
    serve(api, { read: new Error('offline') })
    renderAuto(false)
    expect(await screen.findByTestId('load-failed-card')).toHaveTextContent('Auto keeps working with the settings it already has.')
    expect(screen.queryByTestId('auto-card-model')).toBeNull()
    expect(screen.queryByTestId('what-auto-depends-on')).toBeNull()
    expect(saveBar()).toBeNull()
    serve(api)
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(await screen.findByTestId('auto-card-model')).toBeInTheDocument()
  })
})

describe('Settings → Auto, Save and leaving', () => {
  it('Save sends only the changed fields, in their blocks, in one request', async () => {
    serve(api)
    renderAuto(false)
    await openAll()
    fireEvent.change((await row('llm.temperature')).getByLabelText('Temperature'), { target: { value: '0.9' } })
    fireEvent.change((await row('heartbeat.interval_minutes')).getByLabelText('Interval'), { target: { value: '60' } })
    expect(saveBar()).toHaveTextContent('on Model and Heartbeat')
    await pressSave()
    expect(api.put).toHaveBeenCalledOnce()
    expect(api.put).toHaveBeenCalledWith(ROUTE, { llm: { temperature: 0.9 }, heartbeat: { interval_minutes: 60 } })
    await waitFor(() => expect(saveBar()).toBeNull())
  })

  it('asks before leaving with an unsaved change, and not once it is saved', async () => {
    serve(api)
    renderAuto(false, <a href="/settings/about">About</a>)
    await openAll()
    fireEvent.change((await row('llm.temperature')).getByLabelText('Temperature'), { target: { value: '0.9' } })
    fireEvent.click(screen.getByText('About'))
    expect(screen.getByTestId(SECTION_LEAVE_DIALOG_TEST_ID)).toHaveTextContent('Auto has unsaved changes on Model. Save them before you leave?')
    fireEvent.click(screen.getByRole('button', { name: 'Stay' }))
    await pressSave()
    await waitFor(() => expect(saveBar()).toBeNull())
    fireEvent.click(screen.getByText('About'))
    expect(screen.queryByTestId(SECTION_LEAVE_DIALOG_TEST_ID)).toBeNull()
  })
})

describe('Settings → Auto, stored values and Reset (US-207)', () => {
  it('marks a changed row and offers Reset; an unchanged row, or one stored at its default, has neither', async () => {
    serve(api)
    renderAuto(false)
    await openAll()
    const temperature = await row('llm.temperature')
    expect(temperature.getByTestId('changed-chip')).toBeInTheDocument()
    expect(temperature.getByRole('button', { name: 'Reset Temperature' })).toBeInTheDocument()
    for (const path of ['llm.max_tokens', 'communication_style']) {
      expect((await row(path)).queryByTestId('changed-chip')).toBeNull()
      expect((await row(path)).queryByRole('button', { name: /^Reset/ })).toBeNull()
    }
  })

  it('Reset takes that one setting back through the reset route, and the row shows its default', async () => {
    serve(api)
    api.post.mockResolvedValue(autoRead({
      llm: { provider: 'openrouter', model_id: 'openai/gpt-6', temperature: 0.7, max_tokens: 4000 },
      stored: ['heartbeat.enabled'],
    }))
    renderAuto(false)
    await openAll()
    await act(async () => { fireEvent.click((await row('llm.temperature')).getByRole('button', { name: 'Reset Temperature' })) })
    expect(api.post).toHaveBeenCalledWith(RESET_ROUTE, { path: 'llm.temperature' })
    await waitFor(async () => expect((await row('llm.temperature')).queryByTestId('changed-chip')).toBeNull())
    expect((await row('llm.temperature')).getByLabelText('Temperature')).toHaveValue(0.7)
    expect(api.put).not.toHaveBeenCalled()
  })
})

describe('Settings → Auto, the side column', () => {
  it('Run now runs the heartbeat and reads the last result again', async () => {
    serve(api)
    renderAuto(false)
    const button = await screen.findByRole('button', { name: 'Run now' })
    await act(async () => { fireEvent.click(button) })
    expect(api.request).toHaveBeenCalledWith(RUN_ROUTE, { method: 'POST' })
    await waitFor(() => expect(asked(api, 'request').filter((path) => path === HISTORY_ROUTE).length).toBeGreaterThan(1))
  })

  it('says when no heartbeat has run yet', async () => {
    serve(api, { history: { results: [], total: 0 } })
    renderAuto(false)
    const card = await screen.findByTestId('last-heartbeat')
    await waitFor(() => expect(card).toHaveTextContent(NO_HEARTBEAT_YET))
    expect(screen.queryByTestId('last-heartbeat-result')).toBeNull()
  })

  it('says so when the last heartbeat could not be read, and still offers Run now', async () => {
    serve(api, { history: new Error('Permission denied: workspace:manage') })
    renderAuto(false)
    const card = within(await screen.findByTestId('last-heartbeat'))
    expect(await card.findByRole('alert')).toHaveTextContent(HEARTBEAT_NOT_READ)
    expect(card.getByRole('button', { name: 'Run now' })).toBeInTheDocument()
  })

  it.each([
    ['the server’s sentence when Run now is refused by its limit', 429,
      'Run now is limited to 3 runs every 300 seconds in a workspace. Try again in 240 seconds.',
      'Run now is limited to 3 runs every 300 seconds in a workspace. Try again in 240 seconds.'],
    ['its own sentence for any other failure', 500, 'Internal server error', RUN_NOW_FAILED],
  ])('says %s', async (_case, status, message, shown) => {
    serve(api, { run: Object.assign(new Error(message), { status }) })
    renderAuto(false)
    const card = within(await screen.findByTestId('last-heartbeat'))
    await act(async () => { fireEvent.click(await card.findByRole('button', { name: 'Run now' })) })
    expect(await card.findByRole('alert')).toHaveTextContent(shown)
    expect(card.queryByText('Internal server error')).toBeNull()
  })

  it('says when no weekly review has run yet', async () => {
    serve(api, { read: autoRead({ weekly_review: { last_at: null, href: null } }) })
    renderAuto(true)
    expect(await screen.findByTestId('last-review')).toHaveTextContent('No weekly review yet.')
  })
})

describe('Settings → Auto, the heartbeat card', () => {
  it('draws no channel picker and says where reports go, with a link to Notifications', async () => {
    serve(api)
    renderAuto(false)
    await openAll()
    const card = within(screen.getByTestId('auto-card-heartbeat'))
    expect(card.getByTestId('heartbeat-reports')).toHaveTextContent(
      'Heartbeat reports go where Notifications sends “Heartbeat complete”.',
    )
    expect(card.getByRole('link', { name: 'Notifications' })).toHaveAttribute('href', '/settings/notifications')
    expect(card.queryAllByText(/Notification Channel/i)).toHaveLength(0)
    expect(card.queryAllByText(/In-App Notification/i)).toHaveLength(0)
  })
})

describe('Settings → Auto, the weekly review (PRD-263 US-017, US-054)', () => {
  const REPORT_ONLY = 'Report only: HARNESS writes a weekly report on your agents and changes nothing.'

  it('offers exactly the three modes that exist, says when HARNESS runs, and has no switch and no schedule', async () => {
    serve(api)
    renderAuto(false)
    await openAll()
    const mode = await row('harness.mode')
    expect(mode.getAllByRole('radio').map((radio) => radio.textContent)).toEqual(['Report only', 'Propose', 'Disabled'])
    const card = within(screen.getByTestId('auto-card-review'))
    expect(card.getByText(HARNESS_HELP_TEXT)).toBeInTheDocument()
    expect(card.queryByRole('switch')).toBeNull()
    expect(card.queryAllByText(/full auto|enable harness/i)).toHaveLength(0)
    expect(card.queryAllByText(/sunday|biweekly|monthly/i)).toHaveLength(0)
  })

  it('shows a stored mode the list does not offer as Report only, with what Report only does', async () => {
    serve(api, { read: autoRead({ harness: { schedule: 'weekly', mode: 'full_auto' } }) })
    renderAuto(false)
    await openAll()
    expect((await row('harness.mode')).getByRole('radio', { name: 'Report only' })).toHaveAttribute('aria-checked', 'true')
    expect(screen.getByTestId('review-mode-line')).toHaveTextContent(REPORT_ONLY)
  })

  it('shows Propose as itself, with what it does and when its cards appear', async () => {
    serve(api, { read: autoRead({ harness: { schedule: 'weekly', mode: 'propose' } }) })
    renderAuto(false)
    await openAll()
    expect((await row('harness.mode')).getByRole('radio', { name: 'Propose' })).toHaveAttribute('aria-checked', 'true')
    expect(screen.getByTestId('review-mode-line')).toHaveTextContent(
      'Propose: each change HARNESS suggests comes to you as an Approvals card, and nothing changes until you approve it. '
        + 'Cards appear only when proposals are switched on for this installation.',
    )
  })

  it.each([['Propose', 'propose'], ['Disabled', 'disabled']])(
    'saves %s alone: only the mode, inside its block, and no schedule',
    async (label, mode) => {
      serve(api)
      renderAuto(false)
      await openAll()
      fireEvent.click((await row('harness.mode')).getByRole('radio', { name: label }))
      await pressSave()
      expect(api.put).toHaveBeenCalledOnce()
      expect(api.put).toHaveBeenCalledWith(ROUTE, { harness: { mode } })
    },
  )
})

describe('Settings → Auto, typing while a save is out', () => {
  it('keeps a value typed during the save, unsaved, and clears only what was sent', async () => {
    serve(api)
    let finish: () => void = () => undefined
    api.put.mockImplementationOnce(() => new Promise((resolve) => { finish = () => resolve({ status: 'saved', orchestrator: {} }) }))
    renderAuto(false)
    await openAll()
    fireEvent.change((await row('llm.temperature')).getByLabelText('Temperature'), { target: { value: '0.9' } })
    await pressSave()
    fireEvent.change((await row('heartbeat.interval_minutes')).getByLabelText('Interval'), { target: { value: '60' } })
    await act(async () => { finish() })
    expect(api.put).toHaveBeenCalledWith(ROUTE, { llm: { temperature: 0.9 } })
    expect(((await row('heartbeat.interval_minutes')).getByLabelText('Interval') as HTMLInputElement).value).toBe('60')
    expect(saveBar()).toHaveTextContent('on Heartbeat')
  })
})
