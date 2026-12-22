/**
 * PRD-315 2.34 — Escape leaves the Explorer for a person who only looked. It never leaves while a file is being edited,
 * a command typed, or a menu or dialog is open, so it cannot throw away unsaved work.
 */
import type { ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'

const push = vi.hoisted(() => vi.fn())
vi.mock('next/navigation', () => {
  const router = { push }
  return { useRouter: () => router, useSearchParams: () => new URLSearchParams('') }
})
vi.mock('@/hooks/use-page-api', () => ({ usePageAPI: () => undefined }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => ({ workspace: { id: 'ws-1' }, isLoading: false }) }))
vi.mock('@/components/layout/main-layout', () => ({
  MainLayout: ({ children }: { children: ReactNode }) => <div><input aria-label="Search the app" />{children}</div>,
}))
vi.mock('@/components/shared', () => ({ PageHeader: ({ actions }: { actions: ReactNode }) => <header>{actions}</header> }))
// The explorer's three places a person can be: the file tree, the code editor, the terminal's command line.
vi.mock('@/components/workspace/WorkspaceExplorer', () => ({
  WorkspaceExplorer: () => (
    <div>
      <button type="button">notes.md</button>
      <div className="monaco-editor"><div tabIndex={0} data-testid="editor" /></div>
      <input aria-label="Command" />
    </div>
  ),
}))

import ExplorerPage from '@/app/deliverables/explorer/page'

const OUTPUTS = '/deliverables?tab=outputs'
const pressEscape = (on: Element = document.activeElement ?? document.body) => fireEvent.keyDown(on, { key: 'Escape' })

/** Something open over the page that closes itself on Escape, as Radix's layers do: at the document, before the window. */
function openOverThePage(role: string, answersTheKey: boolean) {
  const layer = document.createElement('div')
  layer.setAttribute('role', role)
  document.body.appendChild(layer)
  const close = (event: KeyboardEvent) => {
    if (answersTheKey) event.preventDefault()
    layer.remove()
    document.removeEventListener('keydown', close, true)
  }
  document.addEventListener('keydown', close, true)
}

beforeEach(() => push.mockClear())
afterEach(cleanup)

describe('Escape in the Explorer', () => {
  it('goes back to the outputs when the person has only looked', () => {
    render(<ExplorerPage />)
    pressEscape()
    expect(push.mock.calls).toEqual([[OUTPUTS]])
  })

  it('goes back from the file tree too', () => {
    render(<ExplorerPage />)
    screen.getByRole('button', { name: 'notes.md' }).focus()
    pressEscape()
    expect(push).toHaveBeenCalledTimes(1)
  })

  it('stays while the focus is in the editor, and after it has left it: the file may hold unsaved work', () => {
    render(<ExplorerPage />)
    screen.getByTestId('editor').focus()
    pressEscape()
    screen.getByRole('button', { name: 'notes.md' }).focus()
    pressEscape()
    expect(push).not.toHaveBeenCalled()
  })

  it('stays while a command is being typed in the terminal', () => {
    render(<ExplorerPage />)
    screen.getByLabelText('Command').focus()
    pressEscape()
    expect(push).not.toHaveBeenCalled()
  })

  it('stays while the person types elsewhere on the page, and leaves once they have stopped', () => {
    render(<ExplorerPage />)
    const search = screen.getByLabelText('Search the app')
    search.focus()
    pressEscape()
    expect(push).not.toHaveBeenCalled()
    search.blur()
    pressEscape()
    expect(push).toHaveBeenCalledTimes(1)
  })

  it.each([['dialog', true], ['dialog', false], ['menu', true], ['listbox', false]] as const)(
    'closes an open %s and not the page (the layer answers the key: %s)',
    (role, answersTheKey) => {
      render(<ExplorerPage />)
      openOverThePage(role, answersTheKey)
      pressEscape()
      expect(push).not.toHaveBeenCalled()
      pressEscape()
      expect(push).toHaveBeenCalledTimes(1)
    },
  )

  it('Back to Deliverables always leaves', () => {
    render(<ExplorerPage />)
    screen.getByTestId('editor').focus()
    fireEvent.click(screen.getByRole('button', { name: 'Back to Deliverables' }))
    expect(push).toHaveBeenCalledWith(OUTPUTS)
  })
})
