/**
 * PRD-288 Wave 1 (US-104, US-106) — "Switch on" in Settings › Modules (PRD-293 US-406: the section's list row).
 *
 * - Every scope the key will hold is shown (with the API keys' label and hint, read from the scope
 *   route `GET /api/api-keys/scopes` as Settings › API keys reads it, or bare when unknown),
 *   with the permission keys and the parts, before anything is called; confirming sends exactly
 *   those scopes; the key's secret is shown once, with the module's own sentence.
 * - A module with no scopes says no key is made, and shows no secret.
 * - A refusal shows the server's sentence; one after the scopes changed reloads the row and closes
 *   the dialog, so the next try shows the new scopes.
 * - The fresh sign-in check: `@clerk/nextjs` is the themes-section.test.tsx double of Clerk's
 *   `createReverificationHandler` (call; on Clerk's hint, prompt, then call ONE more time).
 */
import { fireEvent, screen, waitFor, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  getModules: vi.fn(),
  getModule: vi.fn(),
  switchModuleOn: vi.fn(),
  switchModuleOff: vi.fn(),
  requestModuleInstall: vi.fn(),
  getModuleRecordTypes: vi.fn(),
  deleteModuleRecords: vi.fn(),
  exportModuleRecords: vi.fn(),
  request: vi.fn(),
}))
const clerk = vi.hoisted(() => ({ openReverification: vi.fn() }))
const toast = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1', name: 'Acme', role: 'admin' } }),
}))
vi.mock('sonner', () => ({ toast }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/modules',
  useSearchParams: () => new URLSearchParams(),
}))
vi.mock('@clerk/nextjs', async () => {
  const { isReverificationHint } = await import('@clerk/shared/authorization-errors')
  type Fetcher = (...args: unknown[]) => Promise<unknown>
  return {
    useReverification: (fetcher: Fetcher) => async (...args: unknown[]) => {
      let result = await fetcher(...args)
      if (isReverificationHint(result)) {
        await clerk.openReverification()
        result = await fetcher(...args)
      }
      return result
    },
  }
})

import {
  KEY_CREATED_NOTE,
  KEY_CREATED_TITLE,
  SWITCHED_ON,
  SWITCH_ON,
  SWITCH_ON_CONFIRM,
  SWITCH_ON_NO_SCOPES,
} from '@/lib/modules/labels'
import type { ModuleRow } from '@/lib/modules/types'
import { MODULE_ID, ROWS_BY_STATE, moduleRow } from '@/lib/modules/__tests__/module-row-fixture'
import { SECRET, refusal } from '@/components/settings/modules/__tests__/modules-fixtures'
import { renderModules } from './modules-fixtures'
import {
  KEY_SCOPES_URL,
  TASKS_WRITE_DESCRIPTION,
  scopeChoices,
} from '@/components/settings/sections/api-keys/__tests__/key-scopes-fixture'

// orchestrator/core/auth/step_up.py step_up_body(10), as theme-fixtures.tsx has it.
const STEP_UP_BODY = {
  clerk_error: {
    type: 'forbidden',
    reason: 'reverification-error',
    metadata: { reverification: { level: 'first_factor', afterMinutes: 10 } },
  },
  code: 'step_up_required',
  detail: "Confirm it's you to continue: this action needs a sign-in from the last 10 minutes.",
}

const SCOPES = ['tasks:write', 'records:read', 'calendar:read']
const OFF_ROW = moduleRow({
  scopes: SCOPES,
  parts: [
    { socket: 'records', form: 'data', files: ['records.json'], left_out_for: null },
    { socket: 'screens', form: 'data', files: ['screens.json'], left_out_for: 'acme.maps' },
  ],
})
const ON_ROW = moduleRow({ ...ROWS_BY_STATE.on, scopes: SCOPES })
const MINTED = { module: ON_ROW, key: { id: 'key-1', prefix: 'prefix-in-the-test', secret: SECRET } }

async function openSwitchOn(row: ModuleRow = OFF_ROW) {
  api.getModules.mockResolvedValue([row])
  renderModules()
  const listed = await screen.findByTestId(`module-${MODULE_ID}`)
  fireEvent.click(within(listed).getByRole('button', { name: SWITCH_ON }))
  return screen.findByTestId('module-switch-on-dialog')
}

function confirm(dialog: HTMLElement) {
  fireEvent.click(within(dialog).getByRole('button', { name: SWITCH_ON_CONFIRM }))
}

// what the module's data actions read (Wave 3): one answer, the same object on every call
const NO_RECORD_TYPES = { module: MODULE_ID, types: [], actions: [], writable: true, reason: null, exported_at: null }

beforeEach(() => {
  for (const mock of Object.values(api)) mock.mockReset()
  clerk.openReverification.mockReset()
  clerk.openReverification.mockResolvedValue(undefined)
  toast.success.mockReset()
  toast.error.mockReset()
  api.getModuleRecordTypes.mockResolvedValue(NO_RECORD_TYPES)
  api.request.mockImplementation(async (url: string) => {
    if (url === KEY_SCOPES_URL) return scopeChoices()
    throw new Error(`unexpected ${url}`)
  })
})

describe('what the key may do, shown first', () => {
  it('shows every scope, the permission keys and the parts before it calls anything', async () => {
    const dialog = await openSwitchOn()

    const shown = within(dialog).getByTestId('module-scopes').querySelectorAll('li')
    expect(Array.from(shown).map((item) => item.getAttribute('data-scope'))).toEqual(SCOPES)
    expect(await within(dialog).findByText('Tasks: Write')).toBeInTheDocument()
    expect(within(dialog).getByText(TASKS_WRITE_DESCRIPTION)).toBeInTheDocument()
    expect(within(dialog).getByText('Records: Read')).toBeInTheDocument()
    expect(within(dialog).getByText('calendar:read')).toBeInTheDocument()
    expect(within(dialog).getByText('automatos.example:read')).toBeInTheDocument()
    expect(within(dialog).getByText('automatos.example:manage')).toBeInTheDocument()
    expect(within(dialog).getByText('Records · data')).toBeInTheDocument()
    expect(within(dialog).getByText('records.json')).toBeInTheDocument()
    expect(within(dialog).getByTestId('module-part-left-out')).toHaveTextContent('acme.maps')
    expect(api.switchModuleOn).not.toHaveBeenCalled()
  })

  it('sends exactly the scopes shown, then shows the secret once with the module sentence', async () => {
    api.switchModuleOn.mockResolvedValue(MINTED)
    const dialog = await openSwitchOn()
    api.getModules.mockResolvedValue([ON_ROW])
    confirm(dialog)

    await waitFor(() => expect(api.switchModuleOn).toHaveBeenCalledWith(MODULE_ID, SCOPES))
    expect(api.switchModuleOn).toHaveBeenCalledTimes(1)
    expect(await screen.findByDisplayValue(SECRET)).toBeInTheDocument()
    expect(screen.getByText(KEY_CREATED_TITLE)).toBeInTheDocument()
    expect(screen.getByText(KEY_CREATED_NOTE)).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'Done' }))
    await waitFor(() => expect(screen.queryByDisplayValue(SECRET)).toBeNull())
    expect(screen.queryByText(KEY_CREATED_TITLE)).toBeNull()
  })

  it('a module with no scopes says no key is made, sends none and shows no secret', async () => {
    const noScopes = moduleRow({ scopes: [] })
    api.switchModuleOn.mockResolvedValue({ module: { ...ON_ROW, scopes: [], key: null }, key: null })
    const dialog = await openSwitchOn(noScopes)

    expect(within(dialog).getByTestId('module-no-scopes')).toHaveTextContent(SWITCH_ON_NO_SCOPES)
    expect(within(dialog).queryByTestId('module-scopes')).toBeNull()
    confirm(dialog)

    await waitFor(() => expect(api.switchModuleOn).toHaveBeenCalledWith(MODULE_ID, []))
    await waitFor(() => expect(toast.success).toHaveBeenCalledWith(SWITCHED_ON))
    expect(screen.queryByText(KEY_CREATED_TITLE)).toBeNull()
    expect(screen.queryByDisplayValue(SECRET)).toBeNull()
  })
})

describe('a refusal', () => {
  it("a 409 after the scopes changed: the server's sentence, the row reloaded, the dialog closed", async () => {
    const sentence = 'This module’s scopes changed since you looked. Look again before you switch it on.'
    api.switchModuleOn.mockRejectedValue(refusal(409, sentence))
    const dialog = await openSwitchOn()
    confirm(dialog)

    await waitFor(() => expect(toast.error).toHaveBeenCalledWith(sentence))
    await waitFor(() => expect(api.getModules).toHaveBeenCalledTimes(2))
    await waitFor(() => expect(screen.queryByTestId('module-switch-on-dialog')).toBeNull())
    expect(screen.queryByDisplayValue(SECRET)).toBeNull()
  })

  it('a 422 is a malformed body, not a stale row: its text is shown and the rows are not reloaded', async () => {
    api.switchModuleOn.mockRejectedValue(refusal(422, 'body.scopes: field required'))
    const dialog = await openSwitchOn()
    confirm(dialog)

    await waitFor(() => expect(toast.error).toHaveBeenCalled())
    await new Promise((resolve) => setTimeout(resolve, 50))
    expect(api.getModules).toHaveBeenCalledTimes(1)
  })

  it('reopened after the reload, it shows and sends the new scopes', async () => {
    api.switchModuleOn.mockRejectedValueOnce(refusal(409, 'Look again.')).mockResolvedValueOnce(MINTED)
    const dialog = await openSwitchOn()
    api.getModules.mockResolvedValue([{ ...OFF_ROW, scopes: ['tasks:read'] }])
    confirm(dialog)
    await waitFor(() => expect(screen.queryByTestId('module-switch-on-dialog')).toBeNull())
    await waitFor(() => expect(api.getModules).toHaveBeenCalledTimes(2))

    const listed = await screen.findByTestId(`module-${MODULE_ID}`)
    fireEvent.click(within(listed).getByRole('button', { name: SWITCH_ON }))
    const fresh = await screen.findByTestId('module-switch-on-dialog')
    expect(await within(fresh).findByText('Tasks: Read')).toBeInTheDocument()
    confirm(fresh)

    await waitFor(() => expect(api.switchModuleOn).toHaveBeenLastCalledWith(MODULE_ID, ['tasks:read']))
  })
})

describe('the fresh sign-in check', () => {
  it('a step-up 403 opens Clerk once and sends the same scopes again', async () => {
    const stepUp = Object.assign(new Error(STEP_UP_BODY.detail), { status: 403, body: STEP_UP_BODY })
    api.switchModuleOn.mockRejectedValueOnce(stepUp).mockResolvedValueOnce(MINTED)
    const dialog = await openSwitchOn()
    confirm(dialog)

    expect(await screen.findByDisplayValue(SECRET)).toBeInTheDocument()
    expect(clerk.openReverification).toHaveBeenCalledTimes(1)
    expect(api.switchModuleOn).toHaveBeenCalledTimes(2)
    expect(api.switchModuleOn).toHaveBeenNthCalledWith(2, MODULE_ID, SCOPES)
  })
})
