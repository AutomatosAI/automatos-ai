/**
 * Core Issue #1840 — standalone service key rotation without switching a module off:
 * - On an `on` module with a service key, shows Rotate key alongside Switch off (list & opened view).
 * - On an `on` module with no service key (no scopes and no key), shows Switch off only.
 * - Confirming Rotate key calls `rotateModuleKey(id)` and displays the new secret once in CreatedKeyDialog
 *   with a copy control and rotation-specific title/description.
 * - While a previous overlap key is active (`row.key.previous`), shows the previous key prefix and
 *   Revoke previous key in both list view and opened view; confirming calls `revokePreviousModuleKey(id)`.
 * - Server refusals (409) show the error toast, close the dialog, and refresh modules.
 * - Read-only callers (editor/viewer) never see Rotate key or Revoke previous key.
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

import {
  KEY_ROTATED_NOTE,
  KEY_ROTATED_TITLE,
  PREVIOUS_KEY_REVOKED,
  REVOKE_PREVIOUS_KEY,
  REVOKE_PREVIOUS_KEY_CONFIRM,
  ROTATE_KEY,
  ROTATE_KEY_CONFIRM,
  SWITCH_OFF,
} from '@/lib/modules/labels'
import type { ModuleRow } from '@/lib/modules/types'
import { MODULE_ID, ROWS_BY_STATE, moduleRow } from '@/lib/modules/__tests__/module-row-fixture'
import { SECRET, refusal } from '@/components/settings/modules/__tests__/modules-fixtures'
import { openSearch, renderModules } from './modules-fixtures'

const ROW_TEST_ID = `module-${MODULE_ID}`
const NO_RECORD_TYPES = { module: MODULE_ID, types: [], actions: [], writable: true, reason: null, exported_at: null }

const OVERLAP_ROW: ModuleRow = moduleRow({
  ...ROWS_BY_STATE.on,
  key: {
    id: 'key-2',
    prefix: 'ak_srv_newkey',
    scopes_match: true,
    previous: { id: 'key-1', prefix: 'ak_srv_oldkey' },
  },
})

async function renderSection(row: ModuleRow, { readOnly = false, open = false } = {}) {
  api.getModules.mockResolvedValue([row])
  nav.search = open ? openSearch(row.id) : ''
  const view = renderModules({ readOnly })
  const element = await screen.findByTestId(`module-${row.id}`)
  return { ...view, element }
}

beforeEach(() => {
  for (const mock of Object.values(api)) mock.mockReset()
  toast.success.mockReset()
  toast.error.mockReset()
  workspaceState.role = 'owner'
  nav.search = ''
  api.getModuleRecordTypes.mockResolvedValue(NO_RECORD_TYPES)
})

afterEach(() => {
  vi.clearAllMocks()
})

describe('Rotate key visibility', () => {
  it('shows Rotate key alongside Switch off on an enabled module with a service key', async () => {
    const { element } = await renderSection(ROWS_BY_STATE.on)
    expect(within(element).getByRole('button', { name: ROTATE_KEY })).toBeInTheDocument()
    expect(within(element).getByRole('button', { name: SWITCH_OFF })).toBeInTheDocument()
  })

  it('hides Rotate key on an enabled module with no service key', async () => {
    const noKeyRow = moduleRow({ ...ROWS_BY_STATE.on, scopes: [], key: null })
    const { element } = await renderSection(noKeyRow)
    expect(within(element).queryByRole('button', { name: ROTATE_KEY })).toBeNull()
    expect(within(element).getByRole('button', { name: SWITCH_OFF })).toBeInTheDocument()
  })

  it('hides Rotate key and Revoke previous key for read-only callers', async () => {
    await renderSection(OVERLAP_ROW, { readOnly: true })
    expect(screen.queryByRole('button', { name: ROTATE_KEY })).toBeNull()
    expect(screen.queryByRole('button', { name: REVOKE_PREVIOUS_KEY })).toBeNull()
    expect(screen.queryByTestId('module-previous-key')).toBeNull()
  })
})

describe('Rotate key flow', () => {
  it('rotates without switching off, reveals the new secret once in CreatedKeyDialog, and clears on Done', async () => {
    api.rotateModuleKey.mockResolvedValue({
      module: OVERLAP_ROW,
      key: { id: 'key-2', prefix: 'ak_srv_newkey', secret: SECRET },
    })
    const { element } = await renderSection(ROWS_BY_STATE.on)
    api.getModules.mockResolvedValue([OVERLAP_ROW])

    fireEvent.click(within(element).getByRole('button', { name: ROTATE_KEY }))
    const confirmDialog = await screen.findByTestId('module-rotate-key-dialog')
    expect(within(confirmDialog).getByText(/prefix-in-the-test/)).toBeInTheDocument()
    expect(api.rotateModuleKey).not.toHaveBeenCalled()

    fireEvent.click(within(confirmDialog).getByRole('button', { name: ROTATE_KEY_CONFIRM }))
    await waitFor(() => expect(api.rotateModuleKey).toHaveBeenCalledWith(MODULE_ID))

    // One-time key reveal dialog opens with the newly minted secret
    expect(await screen.findByText(KEY_ROTATED_TITLE)).toBeInTheDocument()
    expect(screen.getByText(KEY_ROTATED_NOTE)).toBeInTheDocument()
    const secretInput = screen.getByDisplayValue(SECRET)
    expect(secretInput).toHaveAttribute('readonly')

    // Closing Done forgets the secret
    fireEvent.click(screen.getByRole('button', { name: 'Done' }))
    await waitFor(() => expect(screen.queryByDisplayValue(SECRET)).toBeNull())

    // After reload, previous key prefix and Revoke previous key are shown
    const previousBanner = await screen.findByTestId('module-previous-key')
    expect(previousBanner).toHaveTextContent('ak_srv_oldkey')
    expect(within(previousBanner).getByRole('button', { name: REVOKE_PREVIOUS_KEY })).toBeInTheDocument()
  })

  it('shows server refusal as toast and closes dialog on 409', async () => {
    const sentence = 'automatos.example is not switched on in this workspace, so its key can’t be rotated.'
    api.rotateModuleKey.mockRejectedValue(refusal(409, sentence))
    const { element } = await renderSection(ROWS_BY_STATE.on)

    fireEvent.click(within(element).getByRole('button', { name: ROTATE_KEY }))
    const dialog = await screen.findByTestId('module-rotate-key-dialog')
    fireEvent.click(within(dialog).getByRole('button', { name: ROTATE_KEY_CONFIRM }))

    await waitFor(() => expect(toast.error).toHaveBeenCalledWith(sentence))
    await waitFor(() => expect(screen.queryByTestId('module-rotate-key-dialog')).toBeNull())
    expect(api.getModules).toHaveBeenCalledTimes(2)
  })
})

describe('Previous overlap key & Revoke previous key', () => {
  it('shows previous key prefix and revokes it in opened view', async () => {
    const afterRevoke = moduleRow({
      ...ROWS_BY_STATE.on,
      key: { id: 'key-2', prefix: 'ak_srv_newkey', scopes_match: true },
    })
    api.revokePreviousModuleKey.mockResolvedValue({ module: afterRevoke, revoked_count: 1 })
    await renderSection(OVERLAP_ROW, { open: true })
    api.getModules.mockResolvedValue([afterRevoke])

    const facts = screen.getByTestId('module-facts')
    expect(facts).toHaveTextContent('ak_srv_newkey')
    const prevBlock = within(facts).getByTestId('module-previous-key')
    expect(prevBlock).toHaveTextContent('ak_srv_oldkey')

    fireEvent.click(within(prevBlock).getByRole('button', { name: REVOKE_PREVIOUS_KEY }))
    const dialog = await screen.findByTestId('module-revoke-previous-key-dialog')
    expect(within(dialog).getByText(/ak_srv_oldkey/)).toBeInTheDocument()
    expect(within(dialog).getByText(/ak_srv_newkey/)).toBeInTheDocument()

    fireEvent.click(within(dialog).getByRole('button', { name: REVOKE_PREVIOUS_KEY_CONFIRM }))
    await waitFor(() => expect(api.revokePreviousModuleKey).toHaveBeenCalledWith(MODULE_ID))
    await waitFor(() => expect(toast.success).toHaveBeenCalledWith(PREVIOUS_KEY_REVOKED))
    await waitFor(() => expect(screen.queryByTestId('module-previous-key')).toBeNull())
    expect(screen.getByTestId(ROW_TEST_ID)).toBeInTheDocument()
  })
})
