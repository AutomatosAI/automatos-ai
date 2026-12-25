/** Reading the file tree again keeps the folders that are open, and shows what is new inside them. */
import type { ReactNode } from 'react'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ request: vi.fn(), getWorkspaceFileRawUrl: () => '' }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn(), warning: vi.fn() } }))
vi.mock('react-resizable-panels', () => {
  const Box = ({ children }: { children?: ReactNode }) => <div>{children}</div>
  return { Panel: Box, PanelGroup: Box, PanelResizeHandle: () => null }
})
vi.mock('../../widgets/CodingCanvasWidget/CodeEditor', () => ({ CodeEditor: () => null }))
vi.mock('../../widgets/CodingCanvasWidget/RepoSelector', () => ({ RepoSelector: () => null }))
vi.mock('../../widgets/TerminalWidget/InteractiveTerminal', () => ({ InteractiveTerminal: () => null }))
vi.mock('../../widgets/FileWidget/FilePreview', () => ({ FilePreview: () => null, inferPreviewType: () => 'code' }))

import { WorkspaceExplorer } from '../WorkspaceExplorer'

type Entry = { name: string; path: string; type: 'file' | 'directory'; size: number }
const entry = (path: string, type: Entry['type'] = 'file'): Entry => ({ name: path.split('/').pop() ?? path, path, type, size: 1 })

const folders = new Map<string, Entry[]>()

async function answer(url: string) {
  const { pathname, searchParams } = new URL(url, 'https://api.test')
  const path = searchParams.get('path') ?? ''
  if (pathname.endsWith('/files/content')) {
    return { path, name: path, content: 'text', size: 4, language: 'plaintext', mime_type: 'text/plain' }
  }
  const entries = folders.get(path)
  if (!entries) throw new Error('Not found')
  return { path, entries, truncated: false }
}

async function explorerWithSrcOpen() {
  const view = render(<WorkspaceExplorer workspaceId="ws-1" />)
  fireEvent.click(await screen.findByRole('button', { name: 'src' }))
  await screen.findByRole('button', { name: 'app.py' })
  return view
}

beforeEach(() => {
  api.request.mockReset().mockImplementation(answer)
  folders.clear()
  folders.set('.', [entry('src', 'directory'), entry('README.md')])
  folders.set('src', [entry('src/app.py')])
})

describe('the file tree', () => {
  it('shows new files and keeps open folders open when refreshed', async () => {
    const { rerender } = await explorerWithSrcOpen()
    folders.set('.', [...folders.get('.')!, entry('new.md')])
    folders.set('src', [entry('src/app.py'), entry('src/tests.py')])

    rerender(<WorkspaceExplorer workspaceId="ws-1" refreshKey={1} />)

    expect(await screen.findByRole('button', { name: 'new.md' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'app.py' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'tests.py' })).toBeInTheDocument()
  })

  it('keeps open folders open when an agent writes a file', async () => {
    const { rerender } = await explorerWithSrcOpen()
    folders.set('src', [entry('src/app.py'), entry('src/written.py')])

    rerender(<WorkspaceExplorer workspaceId="ws-1" lastEvent={{ path: 'src/written.py', type: 'file_write', timestamp: 1 }} />)

    // One in the tree, one as the tab the new file opens in.
    await waitFor(() => expect(screen.getAllByText('written.py').length).toBeGreaterThan(0))
    expect(await screen.findByRole('button', { name: 'written.py' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'app.py' })).toBeInTheDocument()
  })

  it('opens every file a session wrote, also when named by its full path', async () => {
    const { rerender } = await explorerWithSrcOpen()
    folders.set('src', [entry('src/app.py'), entry('src/one.py'), entry('src/two.py')])
    const written = ['/volumes/workspaces/ws-1/src/one.py', 'src/two.py']
    const reads = () => api.request.mock.calls.map(([url]) => url).filter((url) => url.includes('/files/content'))

    rerender(<WorkspaceExplorer workspaceId="ws-1" writtenFiles={written} />)
    expect(await screen.findByRole('button', { name: 'one.py' })).toBeInTheDocument()
    expect(reads()).toEqual([
      '/api/workspaces/ws-1/files/content?path=src%2Fone.py',
      '/api/workspaces/ws-1/files/content?path=src%2Ftwo.py',
    ])

    rerender(<WorkspaceExplorer workspaceId="ws-1" writtenFiles={[...written, 'src/app.py']} />)
    await waitFor(() => expect(reads()).toHaveLength(3))
    expect(reads()[2]).toBe('/api/workspaces/ws-1/files/content?path=src%2Fapp.py')
  })

  it('drops a folder that is gone', async () => {
    const { rerender } = await explorerWithSrcOpen()
    folders.delete('src')
    folders.set('.', [entry('README.md')])

    rerender(<WorkspaceExplorer workspaceId="ws-1" refreshKey={1} />)

    await waitFor(() => expect(screen.queryByRole('button', { name: 'src' })).toBeNull())
    expect(screen.queryByRole('button', { name: 'app.py' })).toBeNull()
    expect(screen.getByRole('button', { name: 'README.md' })).toBeInTheDocument()
  })
})
