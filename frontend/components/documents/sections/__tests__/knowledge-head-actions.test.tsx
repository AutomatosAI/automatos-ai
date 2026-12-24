/** PRD-315 4.13 — the head has one main button, which adds what the section on screen holds; Memory has none. */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { KB_SECTIONS, type KbSection } from '@/lib/documents/sections'

const toastError = vi.hoisted(() => vi.fn())
vi.mock('sonner', () => ({ toast: { error: toastError, success: vi.fn() } }))
vi.mock('@/lib/api-client', () => {
  const client = { getAuthHeaders: async () => ({}), getBaseUrl: () => 'https://api.example.com' }
  return { default: client, apiClient: client }
})

import { KnowledgeHeadActions } from '../knowledge-head-actions'

type Props = Parameters<typeof KnowledgeHeadActions>[0]

const BUTTONS: Readonly<Record<KbSection, string[]>> = {
  documents: ['Upload documents'], database: ['Add database'], codegraph: ['Index repo'], 'knowledge-graph': ['Import graph'], memory: [],
}

function renderHead(props: Partial<Props>) {
  const client = new QueryClient()
  const reread = vi.spyOn(client, 'invalidateQueries')
  const onAdd = vi.fn()
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  render(<KnowledgeHeadActions section="documents" uploading={false} canEdit onAdd={onAdd} {...props} />, { wrapper })
  return { onAdd, reread }
}

const chooseGraph = (name: string) =>
  act(async () => {
    fireEvent.change(screen.getByLabelText('Graph file'), { target: { files: [new File(['{}'], name)] } })
  })

beforeEach(() => {
  toastError.mockReset()
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('the one main button', () => {
  it.each(KB_SECTIONS.map((section) => [section, BUTTONS[section]] as const))('%s: %j', (section, names) => {
    renderHead({ section })
    expect(screen.queryAllByRole('button').map((button) => button.textContent)).toEqual(names)
  })

  it.each(['documents', 'database', 'codegraph'] as const)("%s: opens the section's dialog", (section) => {
    const { onAdd } = renderHead({ section })
    fireEvent.click(screen.getByRole('button'))
    expect(onAdd).toHaveBeenCalledTimes(1)
  })

  it('Upload says so while a file is on its way, and a viewer cannot press it', () => {
    renderHead({ uploading: true })
    expect(screen.getByRole('button', { name: 'Uploading...' })).toBeDisabled()
    cleanup()
    renderHead({ canEdit: false })
    expect(screen.getByRole('button', { name: 'Upload documents' })).toBeDisabled()
    expect(screen.getByTitle('Viewers have read-only access')).toBeInTheDocument()
  })

  it('database section hides Add database for non-admins and renders nothing while loading (PRD-318 D8)', () => {
    renderHead({ section: 'database', databaseAddPermission: 'no' })
    expect(screen.queryByRole('button', { name: 'Add database' })).toBeNull()
    expect(screen.getByText('Ask an owner or admin to add a database.')).toBeInTheDocument()
    cleanup()
    renderHead({ section: 'database', databaseAddPermission: 'unknown' })
    expect(screen.queryByRole('button', { name: 'Add database' })).toBeNull()
    expect(screen.queryByText('Ask an owner or admin to add a database.')).toBeNull()
  })
})

describe('Import graph', () => {
  it('sends the chosen file and reads the graph on screen again', async () => {
    const send = vi.fn().mockResolvedValue({ ok: true })
    vi.stubGlobal('fetch', send)
    const { reread } = renderHead({ section: 'knowledge-graph' })
    await chooseGraph('graph.json')
    expect(send).toHaveBeenCalledWith('https://api.example.com/api/knowledge/graph/import', expect.objectContaining({ method: 'POST' }))
    expect(reread).toHaveBeenCalledWith({ queryKey: ['business-graph'] })
    expect(toastError).not.toHaveBeenCalled()
  })

  it.each([
    ["the server's reason", { detail: 'File too large (max 50MB)' }, 'File too large (max 50MB)'],
    ['words of ours when it gave none', null, 'Could not import the graph. Check the file and try again.'],
  ])('tells the person when it fails, with %s', async (_why, answer, said) => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: false, status: 400, json: async () => answer }))
    const { reread } = renderHead({ section: 'knowledge-graph' })
    await chooseGraph('graph.json')
    expect(toastError.mock.calls).toEqual([[said]])
    expect(reread).not.toHaveBeenCalled()
  })
})
