/**
 * PRD-290 Wave 1 (US-102, US-103) — what a module brings, in Settings › Modules.
 *
 * - "Switch on" shows first what switching on adds: each agent, Playbook and skill, by kind and name, with what an
 *   agent carries (apps, plugins, persona, its own prompt) and a skill's agents, and whether it is given to Auto.
 * - "Switch off" says the module's agents and Playbooks are paused, when it brings any.
 * - A copy with a newer default: the opened module (PRD-293 US-406, `?open=<id>`) says so, with the two versions
 *   and each field that differs (the copy's value beside the default's); "Replace with the default" calls the
 *   server once and reloads the rows. A module with none shows nothing of it.
 */
import { fireEvent, screen, waitFor, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  getModules: vi.fn(),
  getModule: vi.fn(),
  switchModuleOn: vi.fn(),
  switchModuleOff: vi.fn(),
  requestModuleInstall: vi.fn(),
  replaceModuleDefault: vi.fn(),
  getModuleRecordTypes: vi.fn(),
  deleteModuleRecords: vi.fn(),
  exportModuleRecords: vi.fn(),
}))
const toast = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }))
const nav = vi.hoisted(() => ({ search: '' }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1', name: 'Acme', role: 'admin' } }),
}))
vi.mock('sonner', () => ({ toast }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/modules',
  useSearchParams: () => new URLSearchParams(nav.search),
}))
vi.mock('@clerk/nextjs', () => ({
  useReverification: (fetcher: (...args: unknown[]) => Promise<unknown>) => fetcher,
}))

import { shownValue } from '@/components/settings/modules/newer-defaults'
import {
  BROUGHT_GIVES_TO_AUTO,
  BROUGHT_OWN_PROMPT,
  COMPARE_CURRENT,
  COMPARE_DEFAULT,
  DEFAULT_REPLACED,
  REPLACE_DEFAULT,
  SWITCH_OFF,
  SWITCH_OFF_PAUSES,
  SWITCH_ON,
  SWITCH_ON_BRINGS_LEAD,
} from '@/lib/modules/labels'
import type { ModuleBrought, ModuleNewerDefault, ModuleRow } from '@/lib/modules/types'
import { MODULE_ID, ROWS_BY_STATE, moduleRow } from '@/lib/modules/__tests__/module-row-fixture'
import { openSearch, renderModules } from './modules-fixtures'

const WATCHKEEPER = '0123456789abcdef0123456789abcdef'
const MORNING_WATCH = 'fedcba9876543210fedcba9876543210'
const BRINGS: readonly ModuleBrought[] = [
  { kind: 'agent', name: 'Watchkeeper', key: WATCHKEEPER },
  { kind: 'playbook', name: 'Morning watch', key: MORNING_WATCH },
  { kind: 'skill', name: 'watch-handover', key: 'watch-handover' },
]
const NEWER: ModuleNewerDefault = {
  kind: 'agent',
  key: WATCHKEEPER,
  name: 'Watchkeeper',
  copy_id: 41,
  copy_name: 'Watchkeeper',
  copy_version: '1.0.0+aaaaaaaaaaaa',
  new_version: '1.1.0+bbbbbbbbbbbb',
  fields: [{ field: 'description', current: 'Keeps the watch.', default: 'Keeps the watch and hands it over.' }],
}

/** The module's row in the list, or the module opened in place. */
async function rowOnScreen(row: ModuleRow, { open = false } = {}) {
  api.getModules.mockResolvedValue([row])
  nav.search = open ? openSearch(MODULE_ID) : ''
  renderModules()
  return screen.findByTestId(`module-${MODULE_ID}`)
}

beforeEach(() => {
  nav.search = ''
  for (const mock of Object.values(api)) mock.mockReset()
  toast.success.mockReset()
  toast.error.mockReset()
  api.getModuleRecordTypes.mockResolvedValue({
    module: MODULE_ID, types: [], actions: [], writable: true, reason: null, exported_at: null,
  })
})

describe('what switching on adds, shown first', () => {
  it('lists each agent, Playbook and skill by kind and name before anything is called', async () => {
    const listed = await rowOnScreen(moduleRow({ brings: BRINGS }))
    fireEvent.click(within(listed).getByRole('button', { name: SWITCH_ON }))
    const dialog = await screen.findByTestId('module-switch-on-dialog')

    expect(within(dialog).getByText(SWITCH_ON_BRINGS_LEAD)).toBeInTheDocument()
    const items = within(dialog).getByTestId('module-brings').querySelectorAll('li')
    expect(Array.from(items).map((item) => [item.getAttribute('data-kind'), item.textContent])).toEqual([
      ['agent', 'Agent Watchkeeper'],
      ['playbook', 'Playbook Morning watch'],
      ['skill', 'Skill watch-handover'],
    ])
    expect(api.switchModuleOn).not.toHaveBeenCalled()
  })

  it('shows what each agent and skill carries: apps, plugins, persona, its own prompt, its agents and Auto', async () => {
    const carrying: readonly ModuleBrought[] = [
      { ...BRINGS[0], apps: ['github'], plugins: ['tide-tables'], persona: 'harbour-master', own_prompt: true },
      BRINGS[1],
      { ...BRINGS[2], given_to: ['Watchkeeper'], gives_to_auto: true },
    ]
    const listed = await rowOnScreen(moduleRow({ brings: carrying }))
    fireEvent.click(within(listed).getByRole('button', { name: SWITCH_ON }))
    const dialog = await screen.findByTestId('module-switch-on-dialog')

    const items = within(dialog).getByTestId('module-brings').querySelectorAll('li')
    const details = Array.from(items).map((item) =>
      Array.from(item.querySelectorAll('[data-testid="module-brought-detail"]')).map((line) => line.textContent))
    expect(details).toEqual([
      ['Apps: github', 'Plugins: tide-tables', 'Persona: harbour-master', BROUGHT_OWN_PROMPT],
      [],
      ['Given to: Watchkeeper', BROUGHT_GIVES_TO_AUTO],
    ])
  })

  it('a module that brings nothing shows no list', async () => {
    const listed = await rowOnScreen(moduleRow())
    fireEvent.click(within(listed).getByRole('button', { name: SWITCH_ON }))
    const dialog = await screen.findByTestId('module-switch-on-dialog')
    expect(within(dialog).queryByTestId('module-brings')).toBeNull()
  })
})

describe('switching off pauses what it brought', () => {
  it('says its agents and Playbooks are paused', async () => {
    const listed = await rowOnScreen(moduleRow({ ...ROWS_BY_STATE.on, brings: BRINGS }))
    fireEvent.click(within(listed).getByRole('button', { name: SWITCH_OFF }))
    const dialog = await screen.findByTestId('module-switch-off-dialog')
    expect(within(dialog).getByTestId('module-switch-off-pauses')).toHaveTextContent(SWITCH_OFF_PAUSES)
  })

  it('says nothing of it for a module that brings no agent or Playbook', async () => {
    const listed = await rowOnScreen(moduleRow({ ...ROWS_BY_STATE.on, brings: [BRINGS[2]] }))
    fireEvent.click(within(listed).getByRole('button', { name: SWITCH_OFF }))
    const dialog = await screen.findByTestId('module-switch-off-dialog')
    expect(within(dialog).queryByTestId('module-switch-off-pauses')).toBeNull()
  })
})

describe('a newer default', () => {
  it('shows the copy, the two versions and the field that differs, beside the default', async () => {
    const opened = await rowOnScreen(
      moduleRow({ ...ROWS_BY_STATE.on, brings: BRINGS, newer_defaults: [NEWER] }), { open: true },
    )
    const newer = within(opened).getByTestId(`module-newer-default-${WATCHKEEPER}`)

    expect(newer).toHaveTextContent('1.0.0+aaaaaaaaaaaa → 1.1.0+bbbbbbbbbbbb')
    expect(newer).toHaveTextContent('Your copy is kept until you replace it.')
    expect(within(newer).getByText(COMPARE_CURRENT)).toBeInTheDocument()
    expect(within(newer).getByText(COMPARE_DEFAULT)).toBeInTheDocument()
    expect(within(newer).getByText('Keeps the watch.')).toBeInTheDocument()
    expect(within(newer).getByText('Keeps the watch and hands it over.')).toBeInTheDocument()
    expect(api.replaceModuleDefault).not.toHaveBeenCalled()
  })

  it('"Replace with the default" calls the server once and reloads the rows', async () => {
    api.replaceModuleDefault.mockResolvedValue({ module: ROWS_BY_STATE.on, replaced: {} })
    const opened = await rowOnScreen(moduleRow({ ...ROWS_BY_STATE.on, newer_defaults: [NEWER] }), { open: true })
    api.getModules.mockResolvedValue([ROWS_BY_STATE.on])
    fireEvent.click(within(opened).getByRole('button', { name: REPLACE_DEFAULT }))

    await waitFor(() => expect(api.replaceModuleDefault).toHaveBeenCalledWith(MODULE_ID, 'agent', WATCHKEEPER))
    expect(api.replaceModuleDefault).toHaveBeenCalledTimes(1)
    await waitFor(() => expect(toast.success).toHaveBeenCalledWith(DEFAULT_REPLACED))
    await waitFor(() => expect(screen.queryByTestId('module-newer-defaults')).toBeNull())
  })

  it('a module with no newer default shows nothing of it', async () => {
    await rowOnScreen(moduleRow({ ...ROWS_BY_STATE.on }), { open: true })
    expect(screen.queryByTestId('module-newer-defaults')).toBeNull()
    expect(screen.queryByTestId('module-newer-card')).toBeNull()
  })

  it('the list shows no newer default: it is the opened module’s', async () => {
    await rowOnScreen(moduleRow({ ...ROWS_BY_STATE.on, newer_defaults: [NEWER] }))
    expect(screen.queryByTestId('module-newer-defaults')).toBeNull()
  })

  it('the list flags a module with a newer default for a manager, as the old list did', async () => {
    const listed = await rowOnScreen(moduleRow({ ...ROWS_BY_STATE.on, newer_defaults: [NEWER] }))
    expect(within(listed).getByTestId('module-newer-flag')).toHaveTextContent('Newer default')
  })

  it('the list flags no newer default for a person who only reads', async () => {
    api.getModules.mockResolvedValue([moduleRow({ ...ROWS_BY_STATE.on, newer_defaults: [NEWER] })])
    renderModules({ readOnly: true })
    const listed = await screen.findByTestId(`module-${MODULE_ID}`)
    expect(within(listed).queryByTestId('module-newer-flag')).toBeNull()
  })

  it('the list flags nothing on a module with no newer default', async () => {
    const listed = await rowOnScreen(moduleRow({ ...ROWS_BY_STATE.on }))
    expect(within(listed).queryByTestId('module-newer-flag')).toBeNull()
  })

  it('shows a value as text: a string as it is, nothing as a dash, the rest as JSON', () => {
    expect(shownValue('a')).toBe('a')
    expect(shownValue(null)).toBe('—')
    expect(shownValue(['x'])).toBe('[\n  "x"\n]')
  })
})
