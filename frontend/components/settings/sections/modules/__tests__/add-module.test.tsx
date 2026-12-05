/**
 * PRD-288 D24 — "Add a module" in Settings › Modules: the operator's card "For the whole install" (PRD-293 §4.2).
 *
 * - Only the operator sees it (the shell passes `isOperator`, `useSystemRole().isAdmin`).
 * - A file off the package's shape is refused with one sentence, and nothing is sent.
 * - A good file is sent to its manifest's own module path with `{manifest, files, signature, services_confirmed}`;
 *   "Services installed" shows only for a module with a service part.
 * - A 422 or a 409 shows the server's sentence as it is, and the dialog stays open; a 409 also reloads the rows.
 * - Success closes the dialog and reloads the list, so the new module's row appears.
 * - While a package is being sent, Cancel, Escape and a click outside do not close the dialog, so its answer shows.
 * - The fresh sign-in check: `@clerk/nextjs` is switch-on.test.tsx's double of Clerk's reverification.
 */
import { fireEvent, screen, waitFor, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  getModules: vi.fn(),
  getModule: vi.fn(),
  putModulePackage: vi.fn(),
  switchModuleOn: vi.fn(),
  switchModuleOff: vi.fn(),
  requestModuleInstall: vi.fn(),
  getModuleRecordTypes: vi.fn(),
  deleteModuleRecords: vi.fn(),
  exportModuleRecords: vi.fn(),
}))
const clerk = vi.hoisted(() => ({ openReverification: vi.fn() }))
const toast = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1', name: 'Acme', role: 'owner' } }),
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
  ADD_MODULE,
  ADD_MODULE_CONFIRM,
  MODULE_ADDED,
  NO_MODULES,
  PACKAGE_EMPTY,
  PACKAGE_NOT_JSON,
  PACKAGE_NO_MODULE_ID,
  SERVICES_INSTALLED,
} from '@/lib/modules/labels'
import { MODULE_ID, moduleRow } from '@/lib/modules/__tests__/module-row-fixture'
import {
  PACKAGE_FILES,
  PACKAGE_SIGNATURE,
  packageManifest,
  packageText,
} from '@/lib/modules/__tests__/package-fixture'
import { refusal } from '@/components/settings/modules/__tests__/modules-fixtures'
import { renderModules } from './modules-fixtures'

// orchestrator/core/auth/step_up.py step_up_body(10), as switch-on.test.tsx has it.
const STEP_UP_BODY = {
  clerk_error: {
    type: 'forbidden',
    reason: 'reverification-error',
    metadata: { reverification: { level: 'first_factor', afterMinutes: 10 } },
  },
  code: 'step_up_required',
  detail: "Confirm it's you to continue: this action needs a sign-in from the last 10 minutes.",
}
const NO_RECORD_TYPES = { module: MODULE_ID, types: [], actions: [], writable: true, reason: null, exported_at: null }
const ADDED_ROW = moduleRow()

async function openDialog() {
  renderModules({ isOperator: true })
  await screen.findByText(NO_MODULES)
  fireEvent.click(screen.getByRole('button', { name: ADD_MODULE }))
  return screen.findByTestId('add-module-dialog')
}

function chooseFile(dialog: HTMLElement, text: string) {
  const file = new File([text], 'example.module.json', { type: 'application/json' })
  fireEvent.change(within(dialog).getByTestId('add-module-input'), { target: { files: [file] } })
}

/** A good file, chosen and read: the dialog shows which module it is. */
async function choosePackage(dialog: HTMLElement, text: string) {
  chooseFile(dialog, text)
  await within(dialog).findByTestId('add-module-package')
}

function addButton(dialog: HTMLElement): HTMLElement {
  return within(dialog).getByRole('button', { name: ADD_MODULE_CONFIRM })
}

beforeEach(() => {
  for (const mock of Object.values(api)) mock.mockReset()
  clerk.openReverification.mockReset()
  clerk.openReverification.mockResolvedValue(undefined)
  toast.success.mockReset()
  toast.error.mockReset()
  api.getModules.mockResolvedValue([])
  api.getModuleRecordTypes.mockResolvedValue(NO_RECORD_TYPES)
})

describe('who sees it', () => {
  it('is hidden from a caller who is not the operator, even a workspace owner', async () => {
    renderModules()
    await screen.findByText(NO_MODULES)
    expect(screen.queryByRole('button', { name: ADD_MODULE })).toBeNull()
    expect(screen.queryByTestId('modules-install-card')).toBeNull()
  })

  it('is shown to the operator, in the card for the whole install', async () => {
    renderModules({ isOperator: true })
    const card = await screen.findByTestId('modules-install-card')
    expect(within(card).getByTestId('install-chip')).toHaveTextContent('For the whole install')
    expect(within(card).getByRole('button', { name: ADD_MODULE })).toBeInTheDocument()
  })
})

describe('a file off the shape', () => {
  it.each([
    ['an empty file', '', PACKAGE_EMPTY],
    ['not JSON', 'not json {', PACKAGE_NOT_JSON],
    ['a manifest with no module id', JSON.stringify({ manifest: { type: 'module', module: {} } }), PACKAGE_NO_MODULE_ID],
  ])('%s: refused with a sentence, and nothing is sent', async (_name, text, sentence) => {
    const dialog = await openDialog()
    chooseFile(dialog, text)

    expect(await within(dialog).findByTestId('add-module-file-refused')).toHaveTextContent(sentence)
    expect(addButton(dialog)).toBeDisabled()
    fireEvent.click(addButton(dialog))
    expect(api.putModulePackage).not.toHaveBeenCalled()
  })
})

describe('a good file', () => {
  it('sends the package to its own module path, then reloads the list so the new row appears', async () => {
    api.putModulePackage.mockResolvedValue(ADDED_ROW)
    const dialog = await openDialog()
    await choosePackage(dialog, packageText())
    expect(within(dialog).getByTestId('add-module-package')).toHaveTextContent(MODULE_ID)
    expect(within(dialog).queryByText(SERVICES_INSTALLED)).toBeNull()
    api.getModules.mockResolvedValue([ADDED_ROW])
    fireEvent.click(addButton(dialog))

    await waitFor(() => expect(api.putModulePackage).toHaveBeenCalledTimes(1))
    expect(api.putModulePackage).toHaveBeenCalledWith(MODULE_ID, {
      manifest: packageManifest(),
      files: PACKAGE_FILES,
      signature: PACKAGE_SIGNATURE,
      services_confirmed: false,
    })
    expect(await screen.findByTestId(`module-${MODULE_ID}`)).toBeInTheDocument()
    expect(api.getModules).toHaveBeenCalledTimes(2)
    expect(toast.success).toHaveBeenCalledWith(MODULE_ADDED)
    await waitFor(() => expect(screen.queryByTestId('add-module-dialog')).toBeNull())
  })

  it('for a module with a service part, sends "Services installed" as ticked', async () => {
    api.putModulePackage.mockResolvedValue(ADDED_ROW)
    const dialog = await openDialog()
    await choosePackage(dialog, packageText({ services: true }))
    fireEvent.click(within(dialog).getByRole('checkbox', { name: SERVICES_INSTALLED }))
    fireEvent.click(addButton(dialog))

    await waitFor(() => expect(api.putModulePackage).toHaveBeenCalledTimes(1))
    expect(api.putModulePackage.mock.calls[0][1]).toMatchObject({ services_confirmed: true })
  })
})

describe('a refusal', () => {
  it("a 422 shows the server's sentence as it is, keeps the dialog open and reloads nothing", async () => {
    const sentence = 'bundle.module.parts[0].socket is pages: the sockets are records, rooms, screens, service and toolset.'
    api.putModulePackage.mockRejectedValue(refusal(422, sentence))
    const dialog = await openDialog()
    await choosePackage(dialog, packageText())
    fireEvent.click(addButton(dialog))

    expect(await within(dialog).findByTestId('add-module-refusal')).toHaveTextContent(sentence)
    expect(screen.getByTestId('add-module-dialog')).toBeInTheDocument()
    expect(api.getModules).toHaveBeenCalledTimes(1)
    expect(toast.success).not.toHaveBeenCalled()
  })

  it('a 422 from the request checks shows its messages, never the raw list', async () => {
    const detail = [{ loc: ['body', 'manifest'], msg: 'Input should be a valid dictionary', type: 'dict_type' }]
    api.putModulePackage.mockRejectedValue(Object.assign(new Error(JSON.stringify(detail)), { status: 422, body: { detail } }))
    const dialog = await openDialog()
    await choosePackage(dialog, packageText())
    fireEvent.click(addButton(dialog))

    const shown = await within(dialog).findByTestId('add-module-refusal')
    expect(shown).toHaveTextContent('Input should be a valid dictionary')
    expect(shown.textContent).not.toContain('loc')
  })

  it("a 409 shows the server's sentence and reloads the rows", async () => {
    const sentence = 'automatos.example was added by another request at the same moment, so this package was not stored.'
    api.putModulePackage.mockRejectedValue(refusal(409, sentence))
    const dialog = await openDialog()
    await choosePackage(dialog, packageText())
    fireEvent.click(addButton(dialog))

    expect(await within(dialog).findByTestId('add-module-refusal')).toHaveTextContent(sentence)
    await waitFor(() => expect(api.getModules).toHaveBeenCalledTimes(2))
  })
})

describe('while a package is being sent', () => {
  it('Cancel is disabled and Escape does not close the dialog; the answer then shows', async () => {
    const answer: { resolve: (row: typeof ADDED_ROW) => void } = { resolve: () => undefined }
    api.putModulePackage.mockReturnValue(new Promise((resolve) => { answer.resolve = resolve }))
    const dialog = await openDialog()
    await choosePackage(dialog, packageText())
    fireEvent.click(addButton(dialog))
    await waitFor(() => expect(api.putModulePackage).toHaveBeenCalledTimes(1))

    expect(within(dialog).getByRole('button', { name: 'Cancel' })).toBeDisabled()
    fireEvent.keyDown(dialog, { key: 'Escape' })
    fireEvent.click(within(dialog).getByRole('button', { name: 'Cancel' }))
    expect(screen.getByTestId('add-module-dialog')).toBeInTheDocument()

    answer.resolve(ADDED_ROW)
    await waitFor(() => expect(toast.success).toHaveBeenCalledWith(MODULE_ADDED))
    await waitFor(() => expect(screen.queryByTestId('add-module-dialog')).toBeNull())
  })
})

describe('the fresh sign-in check', () => {
  it('a step-up 403 opens Clerk once and sends the same package again', async () => {
    const stepUp = Object.assign(new Error(STEP_UP_BODY.detail), { status: 403, body: STEP_UP_BODY })
    api.putModulePackage.mockRejectedValueOnce(stepUp).mockResolvedValueOnce(ADDED_ROW)
    const dialog = await openDialog()
    await choosePackage(dialog, packageText())
    fireEvent.click(addButton(dialog))

    await waitFor(() => expect(api.putModulePackage).toHaveBeenCalledTimes(2))
    expect(clerk.openReverification).toHaveBeenCalledTimes(1)
    expect(api.putModulePackage.mock.calls[1]).toEqual(api.putModulePackage.mock.calls[0])
    await waitFor(() => expect(screen.queryByTestId('add-module-dialog')).toBeNull())
  })
})
