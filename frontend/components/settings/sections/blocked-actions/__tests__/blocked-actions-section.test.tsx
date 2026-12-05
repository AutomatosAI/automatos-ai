/**
 * PRD-293 US-410, PRD-251 S0.6 (D16) — Settings → Blocked actions on the section frame. It draws the stored slugs
 * one per line from the install-wide read; a failed read shows the failed card with Retry and no form; read-only
 * lists the slugs as text with no editor, no Save and no reset. A save sends the one list row, as the JSON list
 * the server reads (trimmed, upper-cased, without repeats), marked set here (D24, also when the list typed is the
 * one shown on a row not set here), and reads again; a line that is not an action slug,
 * a pasted JSON list, or an empty list not confirmed is refused before any request and keeps the text; an
 * unreadable stored value is shown as stored with its warning; a refused save says why. "Reset this section"
 * lists what changes against the built-in list and needs the tick. Leaving with an edit asks.
 */
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  getSettingsByCategory: vi.fn(),
  bulkUpdateSettings: vi.fn(),
  resetSettingsToDefaults: vi.fn(),
}))
vi.mock('@/lib/api/system-settings', () => api)
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/blocked-actions',
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn(), warning: vi.fn() } }))

import { SECTION_LEAVE_DIALOG_TEST_ID, SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import { BlockedActionsSection } from '../blocked-actions-section'

const D16 = [
  'HIGGSFIELD_MCP_CONFIRM_BILLING_PURCHASE',
  'HIGGSFIELD_MCP_CANCEL_TRIAL_AUTO_RENEWAL',
  'HIGGSFIELD_MCP_CONFIRM_TRIAL_CANCEL',
  'HIGGSFIELD_MCP_CREATE_WEBSITE',
  'HIGGSFIELD_MCP_DEPLOY_WEBSITE',
  'HIGGSFIELD_MCP_PUBLISH_WEBSITE',
  'HIGGSFIELD_MCP_PARTICIPATE_IN_CONTEST',
  'HIGGSFIELD_MCP_APPS_INVOKE',
]
const LIST_ROW_ID = 11

function listRow(value: string | null) {
  return {
    id: LIST_ROW_ID, category: 'composio', key: 'denied_actions', value, value_type: 'json', description: null,
    is_sensitive: false, is_required: true, default_value: JSON.stringify(D16), validation_rules: null,
    created_at: '2026-09-23T00:00:00Z', updated_at: '2026-09-23T00:00:00Z', created_by: 'seed',
  }
}

function answer(value: string | null = JSON.stringify(D16), seeded = true) {
  const settings = seeded ? [listRow(value)] : []
  api.getSettingsByCategory.mockResolvedValue([{ category: 'composio', settings, total_count: settings.length }])
}

function renderSection(readOnly = false) {
  return render(
    <>
      <BlockedActionsSection isOperator readOnly={readOnly} />
      <a href="/settings/about">About</a>
    </>,
  )
}

const editor = () => screen.findByRole('textbox', { name: 'Action slugs, one per line' }) as Promise<HTMLTextAreaElement>
const saveBar = () => screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)

async function type(value: string) {
  fireEvent.change(await editor(), { target: { value } })
}

async function pressSave() {
  await act(async () => { fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })) })
}

beforeEach(() => {
  api.getSettingsByCategory.mockReset()
  api.bulkUpdateSettings.mockReset().mockResolvedValue({ message: 'ok', settings: [] })
  api.resetSettingsToDefaults.mockReset().mockResolvedValue({ message: 'ok', settings: [] })
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
  vi.spyOn(console, 'warn').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('Settings → Blocked actions, read', () => {
  it('shows the stored slugs one per line, counts them, and sets them against the built-in list', async () => {
    answer()
    renderSection()
    expect((await editor()).value.split('\n')).toEqual(D16)
    expect(screen.getByTestId('blocked-count')).toHaveTextContent('8 actions')
    expect(screen.getByTestId('blocked-facts')).toHaveTextContent('8 actions are blocked now.')
    expect(screen.getByTestId('blocked-built-in')).toHaveTextContent('All 8 actions the install came with are on the list.')
    expect(saveBar()).toBeNull()
  })

  it('shows the failed card with Retry and no form when the read fails; Retry reads again', async () => {
    api.getSettingsByCategory.mockRejectedValueOnce(new Error('offline'))
    renderSection()
    expect(await screen.findByText('Blocked actions did not load')).toBeInTheDocument()
    expect(screen.queryByRole('textbox')).toBeNull()
    expect(saveBar()).toBeNull()
    answer()
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(await editor()).toBeInTheDocument()
    expect(api.getSettingsByCategory).toHaveBeenCalledTimes(2)
  })

  it('lists the slugs as text when read-only: no editor, no Save, no reset', async () => {
    answer()
    renderSection(true)
    const list = await screen.findByTestId('blocked-list-read')
    expect(within(list).getAllByRole('listitem').map((item) => item.textContent)).toEqual(D16)
    expect(screen.queryByRole('textbox')).toBeNull()
    expect(screen.queryByTestId('blocked-reset')).toBeNull()
    expect(saveBar()).toBeNull()
  })

  it('says beside the list who last saved it here and when, as the read gives them', async () => {
    api.getSettingsByCategory.mockResolvedValue([{
      category: 'composio', total_count: 1,
      settings: [{ ...listRow(JSON.stringify(D16)), set_at: '2026-10-12T09:30:00Z', set_by_name: 'Mara Ilves' }],
    }])
    renderSection(true)
    expect(await screen.findByTestId('blocked-set-by')).toHaveTextContent('Last changed on 12 October 2026 by Mara Ilves.')
    expect(within(screen.getByTestId('blocked-facts')).getByTestId('blocked-set-by')).toBeInTheDocument()
  })

  it('says nothing of who set the list when nobody has saved it here', async () => {
    answer()
    renderSection()
    await editor()
    expect(screen.queryByTestId('blocked-set-by')).toBeNull()
  })

  it('says the list is not seeded yet, with no editor and nothing to save', async () => {
    answer(null, false)
    renderSection()
    expect(await screen.findByText(/not in the database yet: run the pending migrations/)).toBeInTheDocument()
    expect(screen.queryByRole('textbox')).toBeNull()
  })

  it('shows an unreadable stored value as stored, warns that every action is refused, and offers no Save unedited', async () => {
    answer('not json')
    renderSection()
    expect((await editor()).value).toBe('not json')
    expect(screen.getAllByRole('alert')[0]).toHaveTextContent(/every connected-app action is refused/)
    expect(saveBar()).toBeNull()
  })
})

describe('Settings → Blocked actions, saving the list', () => {
  it('sends only the list row, as the JSON list the server reads, then reads again', async () => {
    answer()
    renderSection()
    const remaining = D16.filter((slug) => slug !== 'HIGGSFIELD_MCP_CONFIRM_BILLING_PURCHASE')
    await type(remaining.join('\n'))
    expect(screen.getByTestId('blocked-count')).toHaveTextContent('7 actions')
    expect(saveBar()).toHaveTextContent('on Blocked actions')
    await pressSave()
    expect(api.bulkUpdateSettings).toHaveBeenCalledOnce()
    expect(api.bulkUpdateSettings).toHaveBeenCalledWith([{ id: LIST_ROW_ID, value: JSON.stringify(remaining), set_here: true }])
    await waitFor(() => expect(api.getSettingsByCategory).toHaveBeenCalledTimes(2))
  })

  it('keeps every built-in slug and the added one when a slug is added', async () => {
    answer()
    renderSection()
    await type([...D16, 'fal_ai_buy_credits'].join('\n'))
    await pressSave()
    expect(api.bulkUpdateSettings).toHaveBeenCalledWith([
      { id: LIST_ROW_ID, value: JSON.stringify([...D16, 'FAL_AI_BUY_CREDITS']), set_here: true },
    ])
  })

  it('upper-cases, trims and drops repeats', async () => {
    answer('[]')
    renderSection()
    await type('  fal_ai_buy_credits \n\nFAL_AI_BUY_CREDITS\nkie_ai_topup')
    await pressSave()
    expect(api.bulkUpdateSettings).toHaveBeenCalledWith([
      { id: LIST_ROW_ID, value: JSON.stringify(['FAL_AI_BUY_CREDITS', 'KIE_AI_TOPUP']), set_here: true },
    ])
  })

  it('saves the list it shows when typed again on a row not set here, so it becomes Set here', async () => {
    answer()
    renderSection()
    await type(`${D16.join('\n')}\n`)
    await type(D16.join('\n'))
    expect(saveBar()).toHaveTextContent('on Blocked actions')
    await pressSave()
    expect(api.bulkUpdateSettings).toHaveBeenCalledWith([{ id: LIST_ROW_ID, value: JSON.stringify(D16), set_here: true }])
  })

  it('typing again the list a row set here holds is no change', async () => {
    api.getSettingsByCategory.mockResolvedValue([{
      category: 'composio', total_count: 1, settings: [{ ...listRow(JSON.stringify(D16)), source: 'here' }],
    }])
    renderSection()
    await type(`${D16.join('\n')}\nA_B`)
    await type(D16.join('\n'))
    expect(saveBar()).toBeNull()
    expect(api.bulkUpdateSettings).not.toHaveBeenCalled()
  })

  it.each([
    ['a line that is not a slug', 'A_B\nnot a slug'],
    ['a JSON list pasted whole', JSON.stringify(D16)],
  ])('refuses %s before any request, says which, and keeps the text', async (_case, text) => {
    answer()
    renderSection()
    await type(text)
    expect(screen.getByText(/Not action slugs, so the list cannot be saved/)).toBeInTheDocument()
    await pressSave()
    expect(api.bulkUpdateSettings).not.toHaveBeenCalled()
    expect(within(saveBar() as HTMLElement).getByRole('alert')).toHaveTextContent(/The blocked list was not saved: Not action slugs/)
    expect((await editor()).value).toBe(text)
  })

  it('saves an empty list only after a second, explicit confirmation', async () => {
    answer()
    renderSection()
    await type('')
    await act(async () => { fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })) })
    const box = await screen.findByRole('alertdialog')
    expect(box).toHaveTextContent(/every Composio action becomes runnable/)
    expect(box).toHaveTextContent(/Higgsfield billing actions/)
    await act(async () => { fireEvent.click(within(box).getByRole('button', { name: 'Cancel' })) })
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(api.bulkUpdateSettings).not.toHaveBeenCalled()
    expect(within(saveBar() as HTMLElement).getByRole('alert')).toHaveTextContent('an empty list is saved only once you confirm it')

    await act(async () => { fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })) })
    await act(async () => {
      fireEvent.click(within(await screen.findByRole('alertdialog')).getByRole('button', { name: 'Save the empty list' }))
    })
    await waitFor(() => expect(api.bulkUpdateSettings).toHaveBeenCalledWith([{ id: LIST_ROW_ID, value: '[]', set_here: true }]))
    expect(api.bulkUpdateSettings).toHaveBeenCalledTimes(1)
  })

  it('says why when the server refuses the save, and keeps the edit', async () => {
    answer()
    api.bulkUpdateSettings.mockRejectedValue(Object.assign(new Error('Only the operator can change this.'), { status: 403 }))
    renderSection()
    await type('A_B')
    await pressSave()
    expect(within(saveBar() as HTMLElement).getByRole('alert'))
      .toHaveTextContent('The blocked list was not saved: Only the operator can change this.')
    expect((await editor()).value).toBe('A_B')
  })

  it('asks before leaving the section with an edit', async () => {
    answer()
    renderSection()
    await type('A_B')
    fireEvent.click(screen.getByText('About'))
    expect(screen.getByTestId(SECTION_LEAVE_DIALOG_TEST_ID)).toBeInTheDocument()
    expect(screen.getByText('Blocked actions has unsaved changes on Blocked actions. Save them before you leave?')).toBeInTheDocument()
  })
})

describe('Settings → Blocked actions, Reset this section', () => {
  it('waits while the list is the built-in one', async () => {
    answer()
    renderSection()
    const block = within(await screen.findByTestId('blocked-reset'))
    expect(block.getByRole('button', { name: 'Reset this section' })).toBeDisabled()
  })

  it('lists what the reset blocks again and stops blocking, needs the tick, then resets the category and reads again', async () => {
    answer(JSON.stringify([...D16.slice(1), 'FAL_AI_BUY_CREDITS']))
    renderSection()
    fireEvent.click(within(await screen.findByTestId('blocked-reset')).getByRole('button', { name: 'Reset this section' }))
    const box = within(screen.getByTestId('confirm-with-tick'))
    expect(within(box.getByTestId('confirm-changes')).getAllByRole('listitem').map((item) => item.textContent)).toEqual([
      'Blocked again: HIGGSFIELD_MCP_CONFIRM_BILLING_PURCHASE',
      'No longer blocked: FAL_AI_BUY_CREDITS',
    ])
    expect(box.getByRole('button', { name: 'Reset' })).toBeDisabled()
    fireEvent.click(box.getByRole('checkbox', { name: 'I understand that the list goes back to the built-in actions.' }))
    await act(async () => { fireEvent.click(box.getByRole('button', { name: 'Reset' })) })
    expect(api.resetSettingsToDefaults).toHaveBeenCalledWith('composio')
    await waitFor(() => expect(api.getSettingsByCategory).toHaveBeenCalledTimes(2))
    expect(api.bulkUpdateSettings).not.toHaveBeenCalled()
  })
})

describe('Settings → Blocked actions, a re-read that fails after a save', () => {
  const ADDED = [...D16, 'FAL_AI_BUY_CREDITS']

  async function saveThenFailReread() {
    answer()
    renderSection()
    await type(ADDED.join('\n'))
    api.getSettingsByCategory.mockRejectedValueOnce(new Error('Service unavailable'))
    await pressSave()
    return screen.findByTestId('blocked-reread-failed')
  }

  it('says the list shown may not be in force, takes no typing, and Retry reads it again', async () => {
    const failed = await saveThenFailReread()
    expect(failed).toHaveTextContent('The list could not be read again')
    expect(await editor()).toHaveAttribute('readonly')

    answer(JSON.stringify(ADDED))
    await act(async () => { fireEvent.click(within(failed).getByRole('button', { name: 'Retry' })) })
    await waitFor(() => expect(screen.queryByTestId('blocked-reread-failed')).toBeNull())
    expect((await editor()).value.split('\n')).toEqual(ADDED)
    expect(await editor()).not.toHaveAttribute('readonly')
  })

  it('refuses a Save until the list has been read again, so an earlier addition is not undone', async () => {
    await saveThenFailReread()
    // The editor shows the list read before the save (D16), so the edit must differ from it for React to hear it.
    await type([...D16, 'GMAIL_DELETE_DRAFT'].join('\n'))
    await pressSave()

    expect(within(saveBar() as HTMLElement).getByRole('alert')).toHaveTextContent('The blocked list was not saved: the list must be read again first')
    expect(api.bulkUpdateSettings).toHaveBeenCalledOnce()
  })
})

describe('Settings → Blocked actions, typing while a save is out', () => {
  it('keeps the text typed during the save, unsaved, and clears only what was sent', async () => {
    answer()
    let finish: () => void = () => undefined
    api.bulkUpdateSettings.mockReturnValue(new Promise((resolve) => { finish = () => resolve({ message: 'ok', settings: [] }) }))
    renderSection()
    const sent = D16.slice(1)
    const since = D16.slice(2)
    await type(sent.join('\n'))
    await pressSave()
    await type(since.join('\n'))
    await act(async () => { finish() })
    expect(api.bulkUpdateSettings).toHaveBeenCalledWith([{ id: LIST_ROW_ID, value: JSON.stringify(sent), set_here: true }])
    await waitFor(() => expect(api.getSettingsByCategory).toHaveBeenCalledTimes(2))
    expect((await editor()).value.split('\n')).toEqual(since)
    expect(saveBar()).not.toBeNull()
  })
})
