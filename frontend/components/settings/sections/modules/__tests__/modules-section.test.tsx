/**
 * PRD-293 US-406 — Settings → Modules on the section frame, in the list shape (PRD-288 §4.5):
 * - the list: one card per kind of state, each module's word and its one action, the empty install, a failed
 *   read (the failed card with Retry, never an empty list), and never a Save bar;
 * - a module opened in place (`?open=<id>`): its description, what its state means, its facts;
 * - read-only (D29): the list and an opened module with no action, and who can change it;
 * - Ask for it, Request install and Switch off. Switch on is switch-on.test.tsx's.
 *
 * apiClient is mocked; every mock answers the same value on every call, so no render loops on a fresh array.
 */
import { fireEvent, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  getModules: vi.fn(),
  getModule: vi.fn(),
  switchModuleOn: vi.fn(),
  switchModuleOff: vi.fn(),
  rotateModuleKey: vi.fn(),
  revokePreviousModuleKey: vi.fn(),
  requestModuleInstall: vi.fn(),
  getModuleRecordTypes: vi.fn(),
  deleteModuleRecords: vi.fn(),
  exportModuleRecords: vi.fn(),
}))
const workspaceState = vi.hoisted(() => ({ role: 'owner' }))
const nav = vi.hoisted(() => ({ search: '' }))
const toast = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1', name: 'Acme', role: workspaceState.role } }),
}))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/modules',
  useSearchParams: () => new URLSearchParams(nav.search),
}))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('sonner', () => ({ toast }))

import { SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import {
  ALLOWED_BASIS_LABELS,
  ASK_FOR_IT,
  ASK_NO_CONTACT,
  MEMBERS_SEE_ONLY,
  NOT_REVIEWED,
  NO_MODULES,
  READ_ONLY_WORKS,
  REQUEST_INSTALL,
  ROTATE_KEY,
  SCOPES_CHANGED,
  STATE_LABELS,
  SWITCH_OFF,
  SWITCH_OFF_CONFIRM,
  SWITCH_OFF_NOTHING_DELETED,
  SWITCH_ON,
} from '@/lib/modules/labels'
import type { ModuleRow, ModuleState } from '@/lib/modules/types'
import {
  MODULE_ID,
  NOT_ALLOWED_REASON,
  NOT_PRESENT_REASON,
  ROWS_BY_STATE,
  moduleRow,
} from '@/lib/modules/__tests__/module-row-fixture'
import { refusal } from '@/components/settings/modules/__tests__/modules-fixtures'
import { FAILED_DETAIL } from '../copy'
import { openSearch, renderModules } from './modules-fixtures'

const ROW_TEST_ID = `module-${MODULE_ID}`
const DESCRIPTION = 'One sentence a person reads on the Modules screen.'

function serve(...rows: ModuleRow[]) {
  api.getModules.mockResolvedValue(rows)
}

async function renderSection(role = 'owner', { readOnly = false, open = false } = {}) {
  workspaceState.role = role
  nav.search = open ? openSearch(MODULE_ID) : ''
  const view = renderModules({ readOnly })
  const row = await screen.findByTestId(ROW_TEST_ID)
  return { ...view, row }
}

function buttonsIn(element: HTMLElement): string[] {
  return within(element).queryAllByRole('button').map((button) => button.textContent ?? '')
}

// what a module's records read: one answer, the same object on every call
const NO_RECORD_TYPES = { module: MODULE_ID, types: [], actions: [], writable: true, reason: null, exported_at: null }

beforeEach(() => {
  for (const mock of Object.values(api)) mock.mockReset()
  toast.success.mockReset()
  toast.error.mockReset()
  nav.search = ''
  api.getModuleRecordTypes.mockResolvedValue(NO_RECORD_TYPES)
  serve(moduleRow())
})

afterEach(() => {
  vi.clearAllMocks()
})

const ONE_ACTION: ReadonlyArray<[ModuleState, string[]]> = [
  ['not_allowed', [ASK_FOR_IT]],
  ['not_present', [REQUEST_INSTALL]],
  ['off', [SWITCH_ON]],
  ['on', [ROTATE_KEY, SWITCH_OFF]],
  ['read_only', []],
]

describe('the list: each state shows its word and its one action (§4.5)', () => {
  it.each(ONE_ACTION)('%s', async (state, actions) => {
    serve(ROWS_BY_STATE[state])
    const { row } = await renderSection('owner')

    expect(within(row).getByTestId('module-state')).toHaveTextContent(STATE_LABELS[state])
    expect(buttonsIn(row)).toEqual(actions)
    expect(within(row).getByRole('link', { name: 'Example' })).toHaveAttribute('href', `/settings/modules?${openSearch(MODULE_ID)}`)
    expect(within(row).getByText('0.1.0')).toBeInTheDocument()
  })

  it('puts each module in the card of its state', async () => {
    serve(
      { ...ROWS_BY_STATE.on, id: 'acme.on' },
      { ...ROWS_BY_STATE.off, id: MODULE_ID },
      { ...ROWS_BY_STATE.not_present, id: 'acme.missing' },
    )
    await renderSection()
    expect(within(screen.getByTestId('modules-in_use')).getByTestId('module-acme.on')).toBeInTheDocument()
    expect(within(screen.getByTestId('modules-ready')).getByTestId(ROW_TEST_ID)).toBeInTheDocument()
    expect(within(screen.getByTestId('modules-not_here')).getByTestId('module-acme.missing')).toBeInTheDocument()
    expect(screen.getByTestId('modules-in-use')).toHaveTextContent('1 of 3 modules are on in this workspace.')
  })

  it('a row says the reason of a state that is false, else who publishes it', async () => {
    serve(ROWS_BY_STATE.not_allowed)
    const { row } = await renderSection()
    expect(within(row).getByTestId('module-line')).toHaveTextContent(NOT_ALLOWED_REASON)
  })

  it('a row says the publisher when nothing needs attention', async () => {
    serve(ROWS_BY_STATE.on)
    const { row } = await renderSection()
    expect(within(row).getByTestId('module-line')).toHaveTextContent('Automatos')
  })

  it('a row says the scopes changed, and to switch off and on again, when the key no longer matches', async () => {
    serve(moduleRow({ ...ROWS_BY_STATE.on, key: { id: 'key-1', prefix: 'prefix-in-the-test', scopes_match: false } }))
    const { row } = await renderSection()
    expect(within(row).getByTestId('module-line')).toHaveTextContent(SCOPES_CHANGED)
  })

  it('says "Not reviewed" on a package no signing key verified only', async () => {
    serve(moduleRow({ reviewed: false }))
    const { row } = await renderSection()
    expect(within(row).getByText(NOT_REVIEWED)).toBeInTheDocument()
  })

  it('a reviewed package has no "Not reviewed"', async () => {
    const { row } = await renderSection()
    expect(within(row).queryByText(NOT_REVIEWED)).toBeNull()
  })

  it('has nothing to save, so never a Save bar', async () => {
    await renderSection()
    expect(screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)).toBeNull()
  })
})

describe('a module opened in place (?open=<id>)', () => {
  it('shows its description, its facts, a way back to the list and its one action', async () => {
    serve(ROWS_BY_STATE.on)
    const { row } = await renderSection('owner', { open: true })

    expect(within(row).getByText(DESCRIPTION)).toBeInTheDocument()
    expect(within(row).getByRole('link', { name: 'Modules' })).toHaveAttribute('href', '/settings/modules')
    expect(buttonsIn(row)).toEqual([ROTATE_KEY, SWITCH_OFF])
    expect(screen.getByTestId('module-facts')).toHaveTextContent('Automatos')
    expect(screen.getByTestId('module-facts')).toHaveTextContent('prefix-in-the-test')
    expect(screen.queryByTestId('modules-ready')).toBeNull()
  })

  it('shows the reason of a state that is false', async () => {
    serve(ROWS_BY_STATE.not_present)
    const { row } = await renderSection('owner', { open: true })
    expect(within(row).getByTestId('module-reason')).toHaveTextContent(NOT_PRESENT_REASON)
  })

  it('says why a module is allowed: by the operator of this install (PRD-290 §5.1)', async () => {
    serve(moduleRow({ allowed: { value: true, reason: null, basis: 'operator' } }))
    const { row } = await renderSection('owner', { open: true })
    expect(within(row).getByTestId('module-allowed-basis')).toHaveTextContent(ALLOWED_BASIS_LABELS.operator)
  })

  it('says nothing about why while a module is not allowed', async () => {
    serve(ROWS_BY_STATE.not_allowed)
    const { row } = await renderSection('owner', { open: true })
    expect(within(row).queryByTestId('module-allowed-basis')).toBeNull()
  })

  it('a read-only module offers nothing and says what still works', async () => {
    serve(ROWS_BY_STATE.read_only)
    const { row } = await renderSection('owner', { open: true })
    expect(within(row).getByText(READ_ONLY_WORKS)).toBeInTheDocument()
    expect(buttonsIn(row)).toEqual([])
  })

  it('has no changed-scopes line while the key matches', async () => {
    serve(ROWS_BY_STATE.on)
    const { row } = await renderSection('owner', { open: true })
    expect(within(row).queryByTestId('module-scopes-changed')).toBeNull()
  })

  it('an id this install does not know shows the list', async () => {
    workspaceState.role = 'owner'
    nav.search = openSearch('acme.gone')
    renderModules()
    expect(await screen.findByTestId('modules-ready')).toBeInTheDocument()
  })
})

describe('who gets the actions (D29)', () => {
  it.each(['editor', 'viewer'])('%s: the list, no action, and who can change it', async (role) => {
    serve(...Object.values(ROWS_BY_STATE).map((row, index) => ({ ...row, id: index === 0 ? MODULE_ID : `acme.m${index}` })))
    await renderSection(role, { readOnly: true })

    expect(screen.getAllByTestId('module-state')).toHaveLength(5)
    expect(screen.queryAllByRole('button')).toEqual([])
    expect(screen.getByText(MEMBERS_SEE_ONLY)).toBeInTheDocument()
  })

  it('an opened module, read-only: no action, no key, no records', async () => {
    serve(ROWS_BY_STATE.on)
    await renderSection('viewer', { readOnly: true, open: true })
    expect(screen.queryAllByRole('button')).toEqual([])
    expect(screen.getByTestId('module-facts')).not.toHaveTextContent('prefix-in-the-test')
    expect(screen.queryByTestId('module-data')).toBeNull()
  })

  it.each(['owner', 'admin'])('%s: no "who can change it" line', async (role) => {
    await renderSection(role)
    expect(screen.queryByText(MEMBERS_SEE_ONLY)).toBeNull()
  })
})

describe('Ask for it', () => {
  it("shows the install's contact and sends nothing", async () => {
    serve(moduleRow({ ...ROWS_BY_STATE.not_allowed, contact: 'it-help@example.com' }))
    const { row } = await renderSection()
    fireEvent.click(within(row).getByRole('button', { name: ASK_FOR_IT }))

    const dialog = await screen.findByTestId('module-ask-dialog')
    expect(within(dialog).getByTestId('module-contact')).toHaveTextContent('it-help@example.com')
    for (const write of [api.switchModuleOn, api.switchModuleOff, api.requestModuleInstall]) {
      expect(write).not.toHaveBeenCalled()
    }
  })

  it('says to ask whoever runs the install when it names nobody', async () => {
    serve(ROWS_BY_STATE.not_allowed)
    const { row } = await renderSection()
    fireEvent.click(within(row).getByRole('button', { name: ASK_FOR_IT }))

    const dialog = await screen.findByTestId('module-ask-dialog')
    expect(within(dialog).getByText(ASK_NO_CONTACT)).toBeInTheDocument()
    expect(within(dialog).queryByTestId('module-contact')).toBeNull()
  })
})

describe('Request install', () => {
  it("files the request once, shows the Task's number and does not offer the button again", async () => {
    serve(ROWS_BY_STATE.not_present)
    api.requestModuleInstall.mockResolvedValue({ task_id: 12, number: '#0042', already_filed: false })
    const { row } = await renderSection()
    api.getModules.mockResolvedValue([
      moduleRow({ ...ROWS_BY_STATE.not_present, install_request: { task_id: 12, number: '#0042' } }),
    ])
    fireEvent.click(within(row).getByRole('button', { name: REQUEST_INSTALL }))

    // The answer's sentence shows first; the reloaded row then says the same in its line.
    await waitFor(() => expect(screen.getAllByText('Install requested: Task #0042.').length).toBeGreaterThan(0))
    await waitFor(() =>
      expect(within(screen.getByTestId(ROW_TEST_ID)).getByTestId('module-line')).toHaveTextContent('Install requested: Task #0042.'),
    )
    expect(api.requestModuleInstall).toHaveBeenCalledTimes(1)
    expect(api.requestModuleInstall).toHaveBeenCalledWith(MODULE_ID)
    expect(screen.queryByRole('button', { name: REQUEST_INSTALL })).toBeNull()
  })

  it('a row with an open request shows its number and no button; opened, it says so too', async () => {
    serve(moduleRow({ ...ROWS_BY_STATE.not_present, install_request: { task_id: 12, number: '#0042' } }))
    const { row } = await renderSection('owner', { open: true })

    expect(within(row).getByTestId('module-install-request')).toHaveTextContent('Install requested: Task #0042.')
    expect(buttonsIn(row)).toEqual([])
  })

  it("shows the server's sentence when it refuses", async () => {
    serve(ROWS_BY_STATE.not_present)
    api.requestModuleInstall.mockRejectedValue(refusal(409, 'This module is already on this install.'))
    const { row } = await renderSection()
    fireEvent.click(within(row).getByRole('button', { name: REQUEST_INSTALL }))

    await waitFor(() => expect(toast.error).toHaveBeenCalledWith('This module is already on this install.'))
    await waitFor(() => expect(api.getModules).toHaveBeenCalledTimes(2))
  })
})

describe('Switch off', () => {
  it('says what stops and that nothing is deleted, then switches off and refreshes the menu', async () => {
    serve(ROWS_BY_STATE.on)
    api.switchModuleOff.mockResolvedValue({ module: ROWS_BY_STATE.off })
    const { row, client } = await renderSection()
    const invalidate = vi.spyOn(client, 'invalidateQueries')
    fireEvent.click(within(row).getByRole('button', { name: SWITCH_OFF }))

    const dialog = await screen.findByTestId('module-switch-off-dialog')
    expect(within(dialog).getByText('Its menu entry goes away and its key stops working.')).toBeInTheDocument()
    expect(within(dialog).getByText(SWITCH_OFF_NOTHING_DELETED)).toBeInTheDocument()
    expect(within(dialog).getByText(/makes a new key/)).toBeInTheDocument()
    expect(api.switchModuleOff).not.toHaveBeenCalled()
    fireEvent.click(within(dialog).getByRole('button', { name: SWITCH_OFF_CONFIRM }))

    await waitFor(() => expect(api.switchModuleOff).toHaveBeenCalledWith(MODULE_ID))
    await waitFor(() => expect(invalidate).toHaveBeenCalledWith({ queryKey: ['menu'] }))
    expect(invalidate).toHaveBeenCalledWith({ queryKey: ['modules', 'ws-1'] })
  })

  it('an answer with no module (its package was removed) is still a switch off: shown, closed, refreshed', async () => {
    serve(ROWS_BY_STATE.on)
    api.switchModuleOff.mockResolvedValue({ module: null })
    const { row, client } = await renderSection()
    const invalidate = vi.spyOn(client, 'invalidateQueries')
    fireEvent.click(within(row).getByRole('button', { name: SWITCH_OFF }))

    const dialog = await screen.findByTestId('module-switch-off-dialog')
    fireEvent.click(within(dialog).getByRole('button', { name: SWITCH_OFF_CONFIRM }))

    await waitFor(() => expect(toast.success).toHaveBeenCalledWith('Module switched off.'))
    await waitFor(() => expect(screen.queryByTestId('module-switch-off-dialog')).toBeNull())
    expect(toast.error).not.toHaveBeenCalled()
    expect(invalidate).toHaveBeenCalledWith({ queryKey: ['menu'] })
  })
})

describe('the read', () => {
  it('says the install has no modules yet', async () => {
    api.getModules.mockResolvedValue([])
    renderModules()
    expect(await screen.findByText(NO_MODULES)).toBeInTheDocument()
  })

  it('a failed read is the failed card with Retry, never an empty list; Retry reads again', async () => {
    api.getModules.mockRejectedValueOnce(refusal(500, 'The module host is not answering.'))
    renderModules()

    expect(await screen.findByText('Modules did not load')).toBeInTheDocument()
    expect(screen.getByText(`Nothing was changed. ${FAILED_DETAIL}`)).toBeInTheDocument()
    expect(screen.queryByText(NO_MODULES)).toBeNull()
    expect(screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))

    expect(await screen.findByTestId(ROW_TEST_ID)).toBeInTheDocument()
    expect(api.getModules).toHaveBeenCalledTimes(2)
  })

  it("a list read the server refused says the server's sentence on the failed card", async () => {
    const sentence = 'Modules are switched off on this install.'
    api.getModules.mockRejectedValueOnce(refusal(403, sentence))
    renderModules()

    expect(await screen.findByText('Modules did not load')).toBeInTheDocument()
    expect(screen.getByText(`Nothing was changed. ${sentence}`)).toBeInTheDocument()
    expect(screen.queryByText(`Nothing was changed. ${FAILED_DETAIL}`)).toBeNull()
    expect(screen.getByRole('button', { name: 'Retry' })).toBeInTheDocument()
  })
})
