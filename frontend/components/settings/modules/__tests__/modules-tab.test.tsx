/**
 * PRD-288 Wave 1 (US-106) — Settings › Modules: each state's badge and its one action (§4.5), who
 * gets the actions, "Ask for it", "Request install", "Switch off", the changed-scopes line and the
 * empty list. "Switch on" is switch-on.test.tsx's.
 *
 * apiClient is mocked (the appearance-tab.test.tsx setup); every mock answers the same value on
 * every call, so no render loops on a fresh array.
 */
import { fireEvent, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  getModules: vi.fn(),
  getModule: vi.fn(),
  switchModuleOn: vi.fn(),
  switchModuleOff: vi.fn(),
  requestModuleInstall: vi.fn(),
  getModuleRecordTypes: vi.fn(),
  deleteModuleRecords: vi.fn(),
  exportModuleRecords: vi.fn(),
}))
const workspaceState = vi.hoisted(() => ({ role: 'owner' }))
const toast = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1', name: 'Acme', role: workspaceState.role } }),
}))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('sonner', () => ({ toast }))

import { ModulesTab } from '../modules-tab'
import {
  ALLOWED_BASIS_LABELS,
  ASK_FOR_IT,
  ASK_NO_CONTACT,
  MEMBERS_SEE_ONLY,
  NOT_REVIEWED,
  NO_MODULES,
  READ_ONLY_WORKS,
  REQUEST_INSTALL,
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
import { refusal, renderWithQuery } from './modules-fixtures'

const ROW_TEST_ID = `module-${MODULE_ID}`

function serve(...rows: ModuleRow[]) {
  api.getModules.mockResolvedValue(rows)
}

async function renderTab(role = 'owner') {
  workspaceState.role = role
  const view = renderWithQuery(<ModulesTab />)
  const row = await screen.findByTestId(ROW_TEST_ID)
  return { ...view, row }
}

function buttonsIn(element: HTMLElement): string[] {
  // the module's data actions (Wave 3) are tested in module-data.test.tsx
  return within(element)
    .queryAllByRole('button')
    .filter((button) => !button.closest('[data-testid="module-data"]'))
    .map((button) => button.textContent ?? '')
}

// what the module's data actions read (Wave 3): one answer, the same object on every call
const NO_RECORD_TYPES = { module: MODULE_ID, types: [], actions: [], writable: true, reason: null, exported_at: null }

beforeEach(() => {
  for (const mock of Object.values(api)) mock.mockReset()
  toast.success.mockReset()
  toast.error.mockReset()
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
  ['on', [SWITCH_OFF]],
  ['read_only', []],
]

describe('each state shows its badge and its one action (§4.5)', () => {
  it.each(ONE_ACTION)('%s', async (state, actions) => {
    serve(ROWS_BY_STATE[state])
    const { row } = await renderTab('owner')

    expect(within(row).getByTestId('module-state')).toHaveTextContent(STATE_LABELS[state])
    expect(buttonsIn(row)).toEqual(actions)
    expect(within(row).getByText('Example')).toBeInTheDocument()
    expect(within(row).getByText('0.1.0')).toBeInTheDocument()
    expect(within(row).getByText('Automatos')).toBeInTheDocument()
    expect(within(row).getByText('One sentence a person reads on the Modules screen.')).toBeInTheDocument()
  })

  it('shows the reason of a state that is false', async () => {
    serve(ROWS_BY_STATE.not_allowed)
    const { row } = await renderTab()
    expect(within(row).getByText(NOT_ALLOWED_REASON)).toBeInTheDocument()
  })

  it('says why a module is allowed: by the operator of this install (PRD-290 §5.1)', async () => {
    serve(moduleRow({ allowed: { value: true, reason: null, basis: 'operator' } }))
    const { row } = await renderTab()
    expect(within(row).getByTestId('module-allowed-basis')).toHaveTextContent(ALLOWED_BASIS_LABELS.operator)
  })

  it('says nothing about why while a module is not allowed', async () => {
    serve(ROWS_BY_STATE.not_allowed)
    const { row } = await renderTab()
    expect(within(row).queryByTestId('module-allowed-basis')).toBeNull()
  })

  it('a read-only module offers nothing and says what still works', async () => {
    serve(ROWS_BY_STATE.read_only)
    const { row } = await renderTab()
    expect(within(row).getByText(READ_ONLY_WORKS)).toBeInTheDocument()
  })

  it('says "Not reviewed" on a package no signing key verified only', async () => {
    serve(moduleRow({ reviewed: false }))
    const { row } = await renderTab()
    expect(within(row).getByText(NOT_REVIEWED)).toBeInTheDocument()
  })

  it('a reviewed package has no "Not reviewed"', async () => {
    const { row } = await renderTab()
    expect(within(row).queryByText(NOT_REVIEWED)).toBeNull()
  })

  it('says the scopes changed, and to switch off and on again, when the key no longer matches', async () => {
    serve(moduleRow({ ...ROWS_BY_STATE.on, key: { id: 'key-1', prefix: 'prefix-in-the-test', scopes_match: false } }))
    const { row } = await renderTab()
    expect(within(row).getByTestId('module-scopes-changed')).toHaveTextContent(SCOPES_CHANGED)
  })

  it('has no changed-scopes line while the key matches', async () => {
    serve(ROWS_BY_STATE.on)
    const { row } = await renderTab()
    expect(within(row).queryByTestId('module-scopes-changed')).toBeNull()
  })
})

describe('who gets the actions', () => {
  it.each(['editor', 'viewer', 'member'])('%s: the list, no action, and who can change it', async (role) => {
    serve(...Object.values(ROWS_BY_STATE).map((row, index) => ({ ...row, id: index === 0 ? MODULE_ID : `acme.m${index}` })))
    await renderTab(role)

    expect(screen.getAllByTestId('module-state')).toHaveLength(5)
    expect(screen.queryAllByRole('button')).toEqual([])
    expect(screen.getByText(MEMBERS_SEE_ONLY)).toBeInTheDocument()
  })

  it.each(['owner', 'admin'])('%s: no "who can change it" line', async (role) => {
    await renderTab(role)
    expect(screen.queryByText(MEMBERS_SEE_ONLY)).toBeNull()
  })
})

describe('Ask for it', () => {
  it("shows the install's contact and sends nothing", async () => {
    serve(moduleRow({ ...ROWS_BY_STATE.not_allowed, contact: 'it-help@example.com' }))
    const { row } = await renderTab()
    fireEvent.click(within(row).getByRole('button', { name: ASK_FOR_IT }))

    const dialog = await screen.findByTestId('module-ask-dialog')
    expect(within(dialog).getByTestId('module-contact')).toHaveTextContent('it-help@example.com')
    for (const write of [api.switchModuleOn, api.switchModuleOff, api.requestModuleInstall]) {
      expect(write).not.toHaveBeenCalled()
    }
  })

  it('says to ask whoever runs the install when it names nobody', async () => {
    serve(ROWS_BY_STATE.not_allowed)
    const { row } = await renderTab()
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
    const { row } = await renderTab()
    api.getModules.mockResolvedValue([
      moduleRow({ ...ROWS_BY_STATE.not_present, install_request: { task_id: 12, number: '#0042' } }),
    ])
    fireEvent.click(within(row).getByRole('button', { name: REQUEST_INSTALL }))

    // The answer's sentence shows first; the reloaded row then draws the same sentence itself.
    await waitFor(() => expect(screen.getByText('Install requested: Task #0042.')).toBeInTheDocument())
    await waitFor(() =>
      expect(screen.getByTestId('module-install-request')).toHaveTextContent('Install requested: Task #0042.'),
    )
    expect(api.requestModuleInstall).toHaveBeenCalledTimes(1)
    expect(api.requestModuleInstall).toHaveBeenCalledWith(MODULE_ID)
    expect(screen.queryByRole('button', { name: REQUEST_INSTALL })).toBeNull()
  })

  it('a row with an open request shows its number and no button', async () => {
    serve(moduleRow({ ...ROWS_BY_STATE.not_present, install_request: { task_id: 12, number: '#0042' } }))
    const { row } = await renderTab()

    expect(within(row).getByTestId('module-install-request')).toHaveTextContent('Install requested: Task #0042.')
    expect(buttonsIn(row)).toEqual([])
  })

  it("shows the server's sentence when it refuses", async () => {
    serve(ROWS_BY_STATE.not_present)
    api.requestModuleInstall.mockRejectedValue(refusal(409, 'This module is already on this install.'))
    const { row } = await renderTab()
    fireEvent.click(within(row).getByRole('button', { name: REQUEST_INSTALL }))

    await waitFor(() => expect(toast.error).toHaveBeenCalledWith('This module is already on this install.'))
    await waitFor(() => expect(api.getModules).toHaveBeenCalledTimes(2))
  })

  it('the not-present reason is on the row', async () => {
    serve(ROWS_BY_STATE.not_present)
    const { row } = await renderTab()
    expect(within(row).getByText(NOT_PRESENT_REASON)).toBeInTheDocument()
  })
})

describe('Switch off', () => {
  it('says what stops and that nothing is deleted, then switches off and refreshes the menu', async () => {
    serve(ROWS_BY_STATE.on)
    api.switchModuleOff.mockResolvedValue({ module: ROWS_BY_STATE.off })
    const { row, client } = await renderTab()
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
    const { row, client } = await renderTab()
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

describe('the list', () => {
  it('says the install has no modules yet', async () => {
    api.getModules.mockResolvedValue([])
    workspaceState.role = 'owner'
    renderWithQuery(<ModulesTab />)
    expect(await screen.findByText(NO_MODULES)).toBeInTheDocument()
  })

  it("shows the server's sentence when the list cannot be read", async () => {
    api.getModules.mockRejectedValue(refusal(500, 'The module host is not answering.'))
    workspaceState.role = 'owner'
    renderWithQuery(<ModulesTab />)
    expect(await screen.findByRole('alert')).toHaveTextContent('The module host is not answering.')
  })
})
