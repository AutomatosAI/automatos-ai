/**
 * The global search's code is not part of a page's first load, and nobody notices: ⌘K opens the search at once, what is
 * typed before the dialog has arrived is in it, and the next key goes on from there.
 */
import { readFileSync } from 'node:fs'
import path from 'node:path'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const ws = vi.hoisted(() => ({ id: null as string | null }))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn(), replace: vi.fn() }) }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspaceOptional: () => (ws.id === null ? null : { workspace: { id: ws.id } }),
  useWorkspace: () => ({ workspace: ws.id === null ? null : { id: ws.id } }),
}))
vi.mock('@/hooks/use-studio-theme', () => ({ useIsStudio: () => true, useActiveTheme: () => null }))

import { GlobalSearchHost } from '@/components/global-search-host'
import { UiStyleProvider, useUiStyle } from '@/contexts/ui-style-context'
import { apiClient } from '@/lib/api-client'
import { forgetChecksInThisDocumentForTests } from '@/lib/theme-host/choice-sync'
import { APPEARANCE_DEFAULTS_KEY, APPEARANCE_DEFAULTS_VERSION, type UiStyle } from '@/lib/ui-style'

const STAND_IN = 'search-stand-in'
const press = (key: string, more: KeyboardEventInit = {}) => fireEvent.keyDown(document.body, { key, ...more })
const pressSearch = () => press('k', { metaKey: true })
const type = (text: string) => Array.from(text).forEach((key) => press(key))
const dialogInput = () => screen.findByPlaceholderText<HTMLInputElement>(/Search pages/)

beforeEach(() => {
  // jsdom has no layout: cmdk's list measures itself, and scrolls its active item into view.
  vi.stubGlobal('ResizeObserver', class {
    observe() {}
    unobserve() {}
    disconnect() {}
  })
  if (!Element.prototype.scrollIntoView) Element.prototype.scrollIntoView = () => {}
  vi.spyOn(apiClient, 'request').mockResolvedValue([] as never)
})
afterEach(() => {
  cleanup()
  ws.id = null
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe('⌘K before the dialog has arrived', () => {
  it('opens at once, keeps what is typed, and hands it to the dialog with the cursor after it', async () => {
    render(<GlobalSearchHost />)
    pressSearch()
    expect(screen.getByTestId(STAND_IN)).toBeInTheDocument()

    type('cox')
    press('Backspace')
    // Taken by the search: the page behind it never sees the key.
    expect(press('n')).toBe(false)
    expect(screen.getByTestId(STAND_IN)).toHaveTextContent('con')

    const input = await dialogInput()
    expect(input).toHaveValue('con')
    await waitFor(() => expect(input).toHaveFocus())
    await waitFor(() => expect([input.selectionStart, input.selectionEnd]).toEqual([3, 3]))
    expect(screen.queryByTestId(STAND_IN)).toBeNull()
    // From here the text box takes its own keys.
    expect(fireEvent.keyDown(input, { key: 't' })).toBe(true)
    expect(input).toHaveValue('con')
  })

  it('closes on Escape, and stays closed when the dialog arrives', async () => {
    render(<GlobalSearchHost />)
    pressSearch()
    press('Escape')
    expect(screen.queryByTestId(STAND_IN)).toBeNull()
    await act(async () => { await import('@/components/shared/global-search') })
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('leaves the browser its own shortcuts', () => {
    render(<GlobalSearchHost />)
    pressSearch()
    expect(press('v', { ctrlKey: true })).toBe(true)
    expect(press('Enter')).toBe(false)
  })
})

describe('the search', () => {
  it('is fetched while the browser is idle for a person in a workspace, so ⌘K opens the dialog itself', async () => {
    const idle: (() => void)[] = []
    vi.stubGlobal('requestIdleCallback', (work: () => void) => idle.push(work))
    vi.stubGlobal('cancelIdleCallback', vi.fn())
    ws.id = 'ws-1'
    render(<GlobalSearchHost />)
    expect(idle).toHaveLength(1)
    await act(async () => {
      idle[0]()
      await import('@/components/shared/global-search')
      await new Promise((resolve) => setTimeout(resolve, 0))
    })

    pressSearch()
    expect(screen.queryByTestId(STAND_IN)).toBeNull()
    expect(await dialogInput()).toBeInTheDocument()
  })

  it('is closed and emptied when the person moves to another workspace', async () => {
    ws.id = 'ws-1'
    const { rerender } = render(<GlobalSearchHost />)
    pressSearch()
    type('beans')
    expect(await dialogInput()).toHaveValue('beans')

    ws.id = 'ws-2'
    rerender(<GlobalSearchHost />)
    await waitFor(() => expect(screen.queryByPlaceholderText(/Search pages/)).toBeNull())
    pressSearch()
    expect(await dialogInput()).toHaveValue('')
  })

  it('is no part of the first load: the providers bring only its host, which fetches it', () => {
    const read = (file: string) => readFileSync(path.resolve(__dirname, '..', file), 'utf8')
    expect(read('providers.tsx')).toContain('<GlobalSearchHost />')
    for (const file of ['providers.tsx', 'global-search-host.tsx']) {
      expect(read(file)).not.toMatch(/from '[^']*(shared\/global-search|ui\/command|use-global-search)'/)
    }
  })
})

describe('the theme choice’s check', () => {
  const INSTALL_ID = '11111111-1111-4111-8111-111111111111'

  /** The theme host's way out of a theme that does not load: a move to Studio that is no pick. */
  function LeaveTheme() {
    const { style, setStyle } = useUiStyle()
    return <button onClick={() => setStyle('studio')}>{style}</button>
  }

  beforeEach(() => {
    forgetChecksInThisDocumentForTests()
    window.sessionStorage.clear()
    window.localStorage.setItem(APPEARANCE_DEFAULTS_KEY, APPEARANCE_DEFAULTS_VERSION)
  })
  afterEach(() => {
    forgetChecksInThisDocumentForTests()
    window.sessionStorage.clear()
    window.localStorage.clear()
  })

  it('still sees the tab leave its theme when the dialog arrives before the answer', async () => {
    let answer: (active: unknown) => void = () => undefined
    const asked = vi.spyOn(apiClient, 'getActiveTheme').mockReturnValue(new Promise((resolve) => { answer = resolve }))
    vi.spyOn(apiClient, 'getInstalledThemes').mockResolvedValue({ installs: [] })
    const stored = vi.spyOn(apiClient, 'putThemeChoice').mockResolvedValue({})
    ws.id = 'ws-1'
    render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <UiStyleProvider initialStyle={`theme:install:${INSTALL_ID}` as UiStyle} bootSource={async () => null}>
          <GlobalSearchHost />
          <LeaveTheme />
        </UiStyleProvider>
      </QueryClientProvider>,
    )
    pressSearch()
    await dialogInput()
    fireEvent.click(screen.getByText(`theme:install:${INSTALL_ID}`))
    // The server holds no choice for the person: a tab still on its theme would store that theme as theirs.
    await act(async () => answer({ choice: 'studio', source: 'fallback', theme: null }))

    expect(screen.getByText('studio')).toBeInTheDocument()
    expect(stored).not.toHaveBeenCalled()
    expect(asked).toHaveBeenCalledTimes(1)
  })
})
