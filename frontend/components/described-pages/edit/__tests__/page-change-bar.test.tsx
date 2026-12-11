/**
 * PRD-288 Wave 3: the bar above a described page: its states, the editor, the comparison, going
 * back to the default, and approving or refusing a waiting version. `@/lib/api-client` and lane D's
 * `use-module-page` (the query key) are mocked with the shapes the interface sheet gives.
 *
 * Since PRD-300 Wave 2 (US-221) the editor edits the page's A2UI message and saves a message.
 */
import { fireEvent, screen, waitFor, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  saveModulePageVersion: vi.fn(),
  removeModulePageVersion: vi.fn(),
  compareModulePage: vi.fn(),
  decideModulePageVersion: vi.fn(),
}))
const workspaceState = vi.hoisted(() => ({ workspace: { id: 'ws-1', name: 'Acme', role: 'admin' } }))
const toast = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/hooks/use-module-page', () => ({
  modulePageKeys: { page: (ws: string | undefined, m: string, p: string) => ['modules', ws, 'page', m, p] as const },
}))
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => workspaceState }))
vi.mock('sonner', () => ({ toast }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))

import { refusal, renderWithQuery } from '@/components/settings/modules/__tests__/modules-fixtures'
import { DOCUMENT, INCIDENT, MODULE, RECORDS, messageOf, pageAnswer, partsOf } from '@/lib/described-pages/edit/__tests__/page-fixtures'
import {
  BACK_CONFIRM,
  BACK_TO_DEFAULT,
  CANCEL,
  EMPTY_TEXT_SENTENCE,
  CHANGE_THIS_PAGE,
  COMPARE,
  COMPARE_WITH_DEFAULT,
  LOCKED_SENTENCE,
  NEEDS_APPROVAL_NOTICE,
  NEWER_DEFAULT,
  NO_PLACE_TO_ADD,
  SAVE_VERSION,
  SHOW_DOCUMENTS,
  SOURCE_DEFAULT,
  SOURCE_WORKSPACE,
  WAITING_BY_YOU,
  WAITING_FOR_YOU,
} from '@/lib/described-pages/edit/labels'
import type { PageMessage } from '@/lib/dashboards/types'
import { lockedOf } from '@/lib/described-pages/record-parts'
import type { ModulePageAnswer } from '@/lib/described-pages/types'
import { PageChangeBar } from '../page-change-bar'

const PAGE_KEY = ['modules', 'ws-1', 'page', MODULE, 'home']

function renderBar(answer: ModulePageAnswer) {
  return renderWithQuery(<PageChangeBar moduleId={MODULE} answer={answer} records={RECORDS} />)
}

const button = (name: string) => screen.getByRole('button', { name })

beforeEach(() => {
  for (const mock of Object.values(api)) mock.mockReset()
  toast.error.mockReset()
  workspaceState.workspace.role = 'admin'
})

describe('what the bar shows', () => {
  it('shows an ordinary viewer of an ordinary page nothing', () => {
    workspaceState.workspace.role = 'viewer'
    const { container } = renderBar(pageAnswer({ can_change: false }))
    expect(container).toBeEmptyDOMElement()
  })

  it('shows a manager the source and Change this page, nothing about the default', () => {
    renderBar(pageAnswer())
    expect(screen.getByTestId('page-change-bar')).toBeInTheDocument()
    expect(screen.getByTestId('page-source').textContent).toBe(SOURCE_DEFAULT)
    expect(button(CHANGE_THIS_PAGE)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: BACK_TO_DEFAULT })).toBeNull()
  })

  it('offers the comparison and the way back on the workspace version', () => {
    renderBar(pageAnswer({ source: 'workspace' }))
    expect(screen.getByTestId('page-source').textContent).toBe(SOURCE_WORKSPACE)
    expect(button(COMPARE_WITH_DEFAULT)).toBeInTheDocument()
    expect(button(BACK_TO_DEFAULT)).toBeInTheDocument()
  })

  it('says a newer default exists and offers Compare', () => {
    renderBar(pageAnswer({ source: 'workspace', newer_default: true }))
    expect(screen.getByText(NEWER_DEFAULT)).toBeInTheDocument()
    expect(button(COMPARE)).toBeInTheDocument()
  })

  it('shows the stale sentence to a viewer too', () => {
    workspaceState.workspace.role = 'viewer'
    renderBar(pageAnswer({ can_change: false, stale: 'Your version names a field the module lost.' }))
    expect(screen.getByText('Your version names a field the module lost.')).toBeInTheDocument()
  })

  it('tells a manager a locked page cannot be changed', () => {
    renderBar(pageAnswer({ locked: true, can_change: false }))
    expect(screen.getByText(LOCKED_SENTENCE)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: CHANGE_THIS_PAGE })).toBeNull()
  })

  it('says a change waits for another manager, with no way to approve it', () => {
    renderBar(pageAnswer({ waiting: { version: 'v1', by_you: true, created_at: 'now', note: null } }))
    expect(screen.getByText(WAITING_BY_YOU)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Approve' })).toBeNull()
  })
})

describe('who sees what', () => {
  it('shows a viewer neither the newer-default sentence nor Compare', () => {
    workspaceState.workspace.role = 'viewer'
    renderBar(pageAnswer({ source: 'workspace', can_change: false, newer_default: true }))
    expect(screen.queryByText(NEWER_DEFAULT)).toBeNull()
    expect(screen.queryByRole('button', { name: COMPARE })).toBeNull()
  })

  it('lets a manager withdraw their own waiting version with Back to the default', () => {
    renderBar(pageAnswer({ can_change: false, waiting: { version: 'v1', by_you: true, created_at: 'now', note: null } }))
    expect(button(BACK_TO_DEFAULT)).toBeInTheDocument()
  })
})

describe('a version that waits for you', () => {
  const waiting = { version: 'v1', by_you: false, created_at: 'now', note: 'Wider list' }

  it('shows the note, compares, approves and refuses', async () => {
    api.decideModulePageVersion.mockResolvedValue(pageAnswer())
    api.compareModulePage.mockResolvedValue({
      left: { name: 'Shown now', document: DOCUMENT },
      right: { name: 'Waiting', document: DOCUMENT },
      changes: [{ component: 'open', change: 'changed', props: ['columns'] }],
    })
    renderBar(pageAnswer({ waiting, needs_approval: true }))
    expect(screen.getByText(WAITING_FOR_YOU)).toBeInTheDocument()
    expect(screen.getByText(/Wider list/)).toBeInTheDocument()

    fireEvent.click(button(COMPARE))
    expect(await screen.findByText('The list open: columns changed')).toBeInTheDocument()
    expect(api.compareModulePage).toHaveBeenCalledWith(MODULE, 'home', 'waiting')
    fireEvent.click(within(screen.getByTestId('page-compare')).getAllByRole('button', { name: 'Close' })[0])

    fireEvent.click(button('Approve'))
    await waitFor(() => expect(api.decideModulePageVersion).toHaveBeenCalledWith(MODULE, 'home', 'v1', 'approve'))
    await waitFor(() => expect(button('Refuse')).toBeEnabled())
    fireEvent.click(button('Refuse'))
    await waitFor(() => expect(api.decideModulePageVersion).toHaveBeenCalledWith(MODULE, 'home', 'v1', 'refuse'))
  })
})

describe('the comparison', () => {
  it('lists the changes in words and shows the documents only on request', async () => {
    api.compareModulePage.mockResolvedValue({
      left: { name: 'Your version', document: DOCUMENT },
      right: { name: 'Default', document: DOCUMENT },
      changes: [{ component: 'counts', change: 'added', props: [] }],
    })
    renderBar(pageAnswer({ source: 'workspace' }))
    fireEvent.click(button(COMPARE_WITH_DEFAULT))
    expect(await screen.findByText('The tiles counts: added')).toBeInTheDocument()
    expect(api.compareModulePage).toHaveBeenCalledWith(MODULE, 'home', 'default')
    expect(document.querySelector('pre')).toBeNull()
    fireEvent.click(button(SHOW_DOCUMENTS))
    expect(document.querySelectorAll('pre')).toHaveLength(2)
  })
})

describe('back to the default', () => {
  it('asks first, then removes the version', async () => {
    api.removeModulePageVersion.mockResolvedValue(pageAnswer())
    const { client } = renderBar(pageAnswer({ source: 'workspace' }))
    fireEvent.click(button(BACK_TO_DEFAULT))
    const dialog = await screen.findByRole('alertdialog')
    expect(api.removeModulePageVersion).not.toHaveBeenCalled()
    fireEvent.click(within(dialog).getByRole('button', { name: CANCEL }))
    expect(api.removeModulePageVersion).not.toHaveBeenCalled()

    fireEvent.click(button(BACK_TO_DEFAULT))
    fireEvent.click(within(await screen.findByRole('alertdialog')).getByRole('button', { name: BACK_CONFIRM }))
    await waitFor(() => expect(api.removeModulePageVersion).toHaveBeenCalledWith(MODULE, 'home'))
    await waitFor(() => expect((client.getQueryData(PAGE_KEY) as ModulePageAnswer).source).toBe('default'))
  })
})

describe('the editor', () => {
  const open = () => fireEvent.click(button(CHANGE_THIS_PAGE))
  const editor = () => screen.getByTestId('page-editor')
  const columnBox = (label: string) =>
    within(within(editor()).getByRole('group', { name: 'Columns' })).getByRole('checkbox', { name: label })

  it('saves nothing until something changed, then sends the changed document and closes', async () => {
    api.saveModulePageVersion.mockResolvedValue(pageAnswer({ source: 'workspace' }))
    const { client } = renderBar(pageAnswer())
    open()
    expect(button(SAVE_VERSION)).toBeDisabled()
    expect(columnBox('Severity')).toBeChecked()
    expect(within(editor()).queryByRole('checkbox', { name: 'Summary' })).toBeNull()

    fireEvent.click(columnBox('Severity'))
    fireEvent.click(columnBox('Opened on'))
    fireEvent.change(within(editor()).getByRole('textbox', { name: /Note/ }), { target: { value: 'Why' } })
    fireEvent.click(button(SAVE_VERSION))

    const expected: PageMessage = messageOf(
      partsOf(DOCUMENT).map((c) => (c.id === 'open' ? { ...c, columns: ['summary', 'opened_on'] } : c)),
    )
    await waitFor(() => expect(api.saveModulePageVersion).toHaveBeenCalledWith(MODULE, 'home', expected, 'Why'))
    await waitFor(() => expect(screen.queryByTestId('page-editor')).toBeNull())
    expect((client.getQueryData(PAGE_KEY) as ModulePageAnswer).source).toBe('workspace')
  })

  it('keeps the editor and its changes open on a refusal, showing the server’s sentence', async () => {
    api.saveModulePageVersion.mockRejectedValue(refusal(422, 'The field severity is not on the type.'))
    renderBar(pageAnswer())
    open()
    fireEvent.click(columnBox('Severity'))
    fireEvent.click(button(SAVE_VERSION))
    expect(await screen.findByText('The field severity is not on the type.')).toBeInTheDocument()
    expect(screen.getByTestId('page-editor')).toBeInTheDocument()
    expect(columnBox('Severity')).not.toBeChecked()
    expect(button(SAVE_VERSION)).toBeEnabled()
  })

  it('says another manager must approve before saving', () => {
    renderBar(pageAnswer({ needs_approval: true }))
    open()
    expect(screen.getByText(NEEDS_APPROVAL_NOTICE)).toBeInTheDocument()
  })

  it('does not say it on an install without approval', () => {
    renderBar(pageAnswer())
    open()
    expect(screen.queryByText(NEEDS_APPROVAL_NOTICE)).toBeNull()
  })

  it('disables adding when the page has no room', () => {
    const ids = Array.from({ length: 20 }, (_, i) => `t${i}`)
    const full: PageMessage = messageOf([
      { id: 'root', component: 'Stack', children: ids },
      ...ids.map((id) => ({ id, component: 'Text', text: id })),
    ])
    renderBar(pageAnswer({ document: full }))
    open()
    expect(within(editor()).getByRole('button', { name: 'Add' })).toBeDisabled()
    expect(within(editor()).getByText(NO_PLACE_TO_ADD)).toBeInTheDocument()
  })

  it('adds a heading, moves a part and removes one', () => {
    renderBar(pageAnswer())
    open()
    fireEvent.change(within(editor()).getByRole('combobox', { name: 'Add to this page' }), { target: { value: 'heading' } })
    fireEvent.click(within(editor()).getByRole('button', { name: 'Add' }))
    expect(screen.getByTestId('editor-row-heading')).toBeInTheDocument()

    fireEvent.click(within(screen.getByTestId('editor-row-intro')).getByRole('button', { name: 'Move up' }))
    const ids = Array.from(editor().querySelectorAll('[data-testid^="editor-row-"]')).map((el) => el.getAttribute('data-testid'))
    expect(ids).toEqual(['editor-row-root', 'editor-row-counts', 'editor-row-intro', 'editor-row-open', 'editor-row-heading'])

    fireEvent.click(within(screen.getByTestId('editor-row-intro')).getByRole('button', { name: 'Remove' }))
    expect(screen.queryByTestId('editor-row-intro')).toBeNull()
  })

  it('changes a tile’s label and the sort', async () => {
    api.saveModulePageVersion.mockResolvedValue(pageAnswer({ source: 'workspace' }))
    renderBar(pageAnswer())
    open()
    const tiles = screen.getByTestId('editor-row-counts')
    fireEvent.change(within(tiles).getAllByRole('textbox', { name: 'Tile label' })[0], { target: { value: 'Still open' } })
    fireEvent.change(within(screen.getByTestId('editor-row-open')).getByRole('combobox', { name: 'Sort by' }), { target: { value: '' } })
    fireEvent.click(button(SAVE_VERSION))
    await waitFor(() => expect(api.saveModulePageVersion).toHaveBeenCalled())
    const sent: PageMessage = api.saveModulePageVersion.mock.calls[0][2]
    expect(partsOf(sent).find((c) => c.id === 'counts')).toMatchObject({ tiles: [{ label: 'Still open' }, { label: 'All' }] })
    expect('sort' in (partsOf(sent).find((c) => c.id === 'open') ?? {})).toBe(false)
  })
})

describe('the editor keeps to what the server accepts', () => {
  const render = (records: typeof RECORDS, document: PageMessage = DOCUMENT) =>
    renderWithQuery(<PageChangeBar moduleId={MODULE} answer={pageAnswer({ document })} records={records} />)
  const open = () => fireEvent.click(button(CHANGE_THIS_PAGE))
  const editor = () => screen.getByTestId('page-editor')
  const field = (name: string, label: string, type: 'choice' | 'number', choices: string[]) => ({
    name, label, type, required: false, sensitive: true, choices, of: null,
  })
  const withSensitive = {
    ...RECORDS,
    types: [{
      ...INCIDENT,
      fields: [...INCIDENT.fields, field('reporter', 'Reporter', 'choice', ['ann', 'bob']), field('cost', 'Cost', 'number', [])],
    }],
  }
  const optionNames = (select: HTMLElement) =>
    within(select).queryAllByRole('option').map((option) => option.textContent)

  it('saves a default that carries the lock without it, and starts with Save off', async () => {
    api.saveModulePageVersion.mockResolvedValue(pageAnswer({ source: 'workspace' }))
    const locked: PageMessage = {
      ...DOCUMENT,
      createSurface: { ...DOCUMENT.createSurface, metadata: { extensions: { app_automatos_page: { locked: false } } } },
    }
    renderBar(pageAnswer({ document: locked }))
    open()
    expect(button(SAVE_VERSION)).toBeDisabled()
    fireEvent.change(within(editor()).getByRole('textbox', { name: 'Text' }), { target: { value: 'Changed' } })
    fireEvent.click(button(SAVE_VERSION))
    await waitFor(() => expect(api.saveModulePageVersion).toHaveBeenCalled())
    const sent: PageMessage = api.saveModulePageVersion.mock.calls[0][2]
    expect(lockedOf(sent)).toBeUndefined()
    expect('metadata' in sent.createSurface).toBe(false)
  })

  it('does not offer a sensitive field as a filter, the sort or a tile condition, but as a column', () => {
    render(withSensitive)
    open()
    const list = screen.getByTestId('editor-row-open')
    const filters = within(list).getByRole('group', { name: 'Filters' })
    expect(within(filters).queryByRole('checkbox', { name: 'Reporter' })).toBeNull()
    expect(within(list).getByRole('group', { name: 'Columns' })).toHaveTextContent('Reporter')
    expect(optionNames(within(list).getByRole('combobox', { name: 'Sort by' }))).not.toContain('Cost')
    const where = within(screen.getByTestId('editor-row-counts')).getAllByRole('combobox', { name: 'Only where field' })[0]
    expect(optionNames(where)).not.toContain('Reporter')
  })

  it('keeps a sensitive field the page already uses, so it can be turned off', () => {
    const document: PageMessage = messageOf(
      partsOf(DOCUMENT).map((c) => {
        if (c.id === 'open') return { ...c, filters: ['reporter'], sort: { by: 'cost', order: 'asc' } }
        if (c.id === 'counts') return { ...c, tiles: [{ label: 'Ann', type: 'incident', where: { reporter: 'ann' } }] }
        return c
      }),
    )
    render(withSensitive, document)
    open()
    const list = screen.getByTestId('editor-row-open')
    expect(within(within(list).getByRole('group', { name: 'Filters' })).getByRole('checkbox', { name: 'Reporter' })).toBeChecked()
    expect(optionNames(within(list).getByRole('combobox', { name: 'Sort by' }))).toContain('Cost')
    const where = within(screen.getByTestId('editor-row-counts')).getByRole('combobox', { name: 'Only where field' })
    expect(optionNames(where)).toContain('Reporter')
  })

  it('will not save while a text or a tile label is empty, says why, and limits the inputs', () => {
    renderBar(pageAnswer())
    open()
    const text = within(editor()).getByRole('textbox', { name: 'Text' })
    const label = within(editor()).getAllByRole('textbox', { name: 'Tile label' })[0]
    expect(text).toHaveAttribute('maxlength', '2000')
    expect(label).toHaveAttribute('maxlength', '60')
    fireEvent.change(text, { target: { value: '' } })
    expect(button(SAVE_VERSION)).toBeDisabled()
    expect(screen.getByText(EMPTY_TEXT_SENTENCE)).toBeInTheDocument()
    fireEvent.change(text, { target: { value: 'Back' } })
    expect(button(SAVE_VERSION)).toBeEnabled()
    fireEvent.change(label, { target: { value: '' } })
    expect(button(SAVE_VERSION)).toBeDisabled()
    expect(screen.getByText(EMPTY_TEXT_SENTENCE)).toBeInTheDocument()
  })
})
