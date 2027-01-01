/** /pdlc: the first visit, every day, the example, who may do what, a failed load, and links to the old page. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'

const member = vi.hoisted(() => ({ role: 'editor' as 'owner' | 'admin' | 'editor' | 'viewer' }))
const nav = vi.hoisted(() => ({ push: vi.fn(), replace: vi.fn() }))
const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), put: vi.fn(), patch: vi.fn(), delete: vi.fn(), request: vi.fn(), listGithubRepos: vi.fn() }))

vi.mock('next/navigation', () => ({ useRouter: () => nav, usePathname: () => window.location.pathname }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => {
  const useWorkspace = () => ({ workspace: { id: 'ws-1', role: member.role } })
  return { useWorkspace, useWorkspaceOptional: useWorkspace }
})
vi.mock('@/hooks/use-studio-theme', () => ({ useIsStudio: () => false }))
vi.mock('@/components/theme-host/placement-slot', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  PlacementSlot: () => null,
  usePlacementBase: () => 'classic',
}))

import type { PdlcVerdict } from '@/lib/api/pdlc-words'
import { leaveWordsForAuto, useWordsForAuto } from '@/lib/chat/words-for-auto'
import { PdlcHomePage } from '../front/home-page'
import { comeBackAfter } from './support/away'
import { ENGINEERS_WORDS, headingsInOrder, plainText } from './support/plain-page'
import { answers, appWords, changeWords, home, STATUS_ON } from './support/pdlc-fixtures'

beforeEach(() => {
  member.role = 'editor'
  nav.push.mockReset()
  nav.replace.mockReset()
  Object.values(api).forEach((call) => call.mockReset())
  window.history.replaceState(null, '', '/pdlc')
})
afterEach(cleanup)

const HOME = '/api/v1/pdlc/home'
const SET_UP = home({
  waiting: [changeWords(), changeWords({ run_id: 'run-43', href: '/pdlc/changes/run-43', what: 'New address form', verdict: 'safe', headline: 'Ready to approve', why: 'None of its 48 tests failed. It needs your approval.', action: 'Review and approve' })],
  waiting_total: 2,
  checking: [changeWords({ run_id: 'run-44', href: '/pdlc/changes/run-44', what: 'Faster search', verdict: 'checking', headline: 'Being checked', why: '', action: 'See how it goes' })],
  apps: [appWords()],
  finished: [{ text: '“Holiday banner” was sent back to Sam.', at: '2020-12-14T10:00:00Z', href: '/pdlc/changes/run-9' }],
})

async function open(answer: unknown = SET_UP, title = 'Apps', status = STATUS_ON) {
  api.get.mockImplementation(answers({ [HOME]: answer }))
  const view = render(<PdlcHomePage status={status} pollMs={5} />)
  await screen.findByRole('heading', { level: 1, name: title })
  await waitFor(() => expect(screen.queryByText('Loading your apps')).toBeNull())
  return view
}
const FIRST = 'What would you like to do?'

describe('the first visit', () => {
  it('has one thing to press: connect an app', async () => {
    await open(home(), FIRST)
    expect(screen.getByRole('link', { name: 'Connect an app' })).toHaveAttribute('href', '/pdlc/connect')
    expect(screen.queryByRole('link', { name: 'Check a change' })).toBeNull()
    expect(screen.queryByRole('link', { name: 'Build something new' })).toBeNull()
    expect(screen.getAllByText('Connect an app first.')).toHaveLength(2)
    expect(headingsInOrder()).toBe(true)
    expect(plainText()).not.toMatch(ENGINEERS_WORDS)
  })

  it('tells someone who may only look whom to ask, and gives them no button', async () => {
    member.role = 'viewer'
    await open(home(), FIRST)
    expect(screen.queryByRole('link', { name: 'Connect an app' })).toBeNull()
    expect(screen.getByText('Ask an owner or admin for editor access to connect one.')).toBeTruthy()
  })

  it('says so when checks are switched off on the installation', async () => {
    await open(home(), FIRST, { ...STATUS_ON, sandboxes_enabled: false })
    expect(screen.getByText(/^Checks are switched off on this installation/)).toBeTruthy()
  })

  it('takes what someone writes to the chat box, not into the address, and sends nothing', async () => {
    await open(home(), FIRST)
    fireEvent.click(screen.getByRole('button', { name: 'Ask Auto' }))
    expect(screen.getByRole('alert').textContent).toBe('Write what you want first.')
    expect(nav.push).not.toHaveBeenCalled()

    fireEvent.change(screen.getByLabelText('Or say it in your own words'), { target: { value: 'Email the ops team' } })
    fireEvent.click(screen.getByRole('button', { name: 'Ask Auto' }))
    expect(nav.push).toHaveBeenCalledWith('/chat')
    expect(api.post).not.toHaveBeenCalled()
    const setText = vi.fn()
    const Box = () => { useWordsForAuto('', setText); return null }
    render(<Box />)
    expect(setText).toHaveBeenCalledWith('Email the ops team')
    leaveWordsForAuto('')
  })

  it('shows an example that says it is one, asks the server nothing, and has nothing to press but its own end', async () => {
    const { container } = await open(home(), FIRST)
    const asked = api.get.mock.calls.length
    fireEvent.click(screen.getByRole('button', { name: 'See what it looks like when it is set up' }))

    const title = screen.getByRole('heading', { level: 1, name: 'Apps, as an example' })
    expect(document.activeElement).toBe(title)
    expect(screen.getByRole('note').textContent).toContain('This is an example. The apps and people are made up')
    expect(container.querySelectorAll('a')).toHaveLength(0)
    expect(within(container).getAllByRole('button').map((one) => one.textContent)).toEqual(['Close the example'])
    expect(api.get.mock.calls.length).toBe(asked)
    expect(plainText()).not.toMatch(ENGINEERS_WORDS)
    expect(headingsInOrder()).toBe(true)

    fireEvent.click(screen.getByRole('button', { name: 'Close the example' }))
    expect(document.activeElement).toBe(screen.getByRole('heading', { level: 1, name: FIRST }))
  })
})

describe('every day', () => {
  it("says what waits, prints the server's sentences and nothing of its own, and leads to each change and app", async () => {
    await open()
    expect(screen.getByText('2 changes are waiting for you.')).toBeTruthy()
    const waiting = within(screen.getByRole('region', { name: 'Waiting for you' }))
    expect(waiting.getAllByRole('listitem').map((row) => row.textContent)).toEqual([
      expect.stringContaining("Don't release this yet2 tests failed.Customer Portal: Add card payments"),
      expect.stringContaining('Ready to approveNone of its 48 tests failed. It needs your approval.Customer Portal: New address form'),
    ])
    expect(waiting.getByRole('link', { name: /^Review and approve ?: Customer Portal: New address form$/ })).toHaveAttribute('href', '/pdlc/changes/run-43')
    expect(within(screen.getByRole('region', { name: 'Happening now' })).getByText('Being checked')).toBeTruthy()
    expect(screen.getByRole('link', { name: 'Customer Portal' })).toHaveAttribute('href', '/pdlc/apps/app-1')
    expect(screen.getByText('Working. Last released on 19 December 2020.')).toBeTruthy()
    expect(screen.getByRole('link', { name: '“Holiday banner” was sent back to Sam on 14 December 2020.' })).toHaveAttribute('href', '/pdlc/changes/run-9')
    expect(headingsInOrder()).toBe(true)
    expect(plainText()).not.toMatch(ENGINEERS_WORDS)
  })

  it('has a loud button on what waits, and a quiet one where there is nothing to do', async () => {
    await open()
    const isLoud = (name: RegExp) => /(^| )bg-primary( |$)/.test(screen.getByRole('link', { name }).className)
    expect(isLoud(/^Review and approve/)).toBe(true)
    expect(isLoud(/^See how it goes/)).toBe(false)
  })

  it('has both ways to start, another app and the settings within reach', async () => {
    await open()
    const goes = Object.fromEntries(screen.getAllByRole('link').map((link) => [link.textContent, link.getAttribute('href')]))
    expect(goes).toMatchObject({
      'Check a change': '/pdlc/check',
      'Build something new': '/pdlc/build',
      'Connect another app': '/pdlc/connect',
      'Who approves, and your GitHub name': '/pdlc/settings',
    })
  })

  it('shows someone who may only look the same news, says so, and offers nothing they would be refused', async () => {
    member.role = 'viewer'
    await open()
    expect(screen.getByTestId('read-only-line').textContent).toContain('You can look here')
    for (const name of ['Check a change', 'Build something new', 'Connect another app']) expect(screen.queryByRole('link', { name })).toBeNull()
    expect(screen.getByRole('link', { name: 'Customer Portal' })).toBeTruthy()
  })

  it('starts nothing while checks are switched off, and says so', async () => {
    await open(SET_UP, 'Apps', { ...STATUS_ON, sandboxes_enabled: false })
    expect(screen.getByText(/^Checks are switched off on this installation/)).toBeTruthy()
    for (const name of ['Check a change', 'Build something new']) expect(screen.queryByRole('link', { name })).toBeNull()
  })

  it('says how many more wait than are shown, and that nothing does when nothing does', async () => {
    await open({ ...SET_UP, waiting_total: 12 })
    expect(screen.getByText('12 changes are waiting for you.')).toBeTruthy()
    expect(screen.getByText(/^And 10 more\./)).toBeTruthy()
    cleanup()
    await open(home({ apps: [appWords()] }))
    expect(screen.getByText('Nothing is waiting for you.')).toBeTruthy()
    expect(screen.queryByRole('region', { name: 'Waiting for you' })).toBeNull()
  })

  it('still shows a change that waits when its app is gone', async () => {
    await open(home({ waiting: [changeWords({ app: null })], waiting_total: 1 }))
    expect(screen.getByText('1 change is waiting for you.')).toBeTruthy()
    expect(screen.getByText('No app is connected.')).toBeTruthy()
  })

  it.each<[PdlcVerdict, string]>([
    ['safe', 'text-success'], ['not_yet', 'text-destructive'], ['checking', 'text-muted-foreground'],
    ['could_not_check', 'text-warning'], ['finished', 'text-success'], ['stopped', 'text-muted-foreground'],
  ])('draws %s in its own colour, beside its words', async (verdict, colour) => {
    await open(home({ apps: [appWords()], waiting: [changeWords({ verdict, headline: `Headline of ${verdict}` })], waiting_total: 1 }))
    const row = screen.getByText(`Headline of ${verdict}`).closest('li') as HTMLElement
    expect(row.querySelector('svg')?.getAttribute('class')).toContain(colour)
  })

  it('asks again while something runs, and stops once nothing does', async () => {
    const { rerender } = await open()
    const asked = () => api.get.mock.calls.length
    await waitFor(() => expect(asked()).toBeGreaterThan(2))
    api.get.mockImplementation(answers({ [HOME]: { ...SET_UP, checking: [] } }))
    await waitFor(() => expect(screen.queryByRole('region', { name: 'Happening now' })).toBeNull())
    const then = asked()
    rerender(<PdlcHomePage status={STATUS_ON} pollMs={5} />)
    await new Promise((resolve) => setTimeout(resolve, 40))
    expect(asked()).toBe(then)
  })
})

it.each([[59_000, false], [60_000, true]])('when someone comes back after %i ms, asks again: %s, and keeps what was typed', async (away, again) => {
  await open(home(), FIRST)
  const box = screen.getByLabelText<HTMLInputElement>('Or say it in your own words')
  fireEvent.change(box, { target: { value: 'When a shipment' } })
  const before = api.get.mock.calls.length
  await comeBackAfter(away)
  expect(api.get.mock.calls.length > before).toBe(again)
  expect(box.isConnected).toBe(true)
  expect(box.value).toBe('When a shipment')
})

describe('a load that failed', () => {
  const down = () => { throw Object.assign(new Error('Internal Server Error'), { status: 500 }) }

  it('says so, never that there is no app, and loads on Try again', async () => {
    api.get.mockImplementation(answers({ [HOME]: down }))
    render(<PdlcHomePage status={STATUS_ON} />)
    const again = await screen.findByRole('button', { name: 'Try again' })
    expect(screen.getByRole('alert').textContent).toContain('Could not load your apps.')
    expect(screen.queryByText(FIRST)).toBeNull()
    expect(screen.queryByText(/No app is connected|Nothing is waiting/)).toBeNull()
    api.get.mockImplementation(answers({ [HOME]: SET_UP }))
    fireEvent.click(again)
    expect(await screen.findByText('2 changes are waiting for you.')).toBeTruthy()
    expect(screen.queryByRole('alert')).toBeNull()
  })

  it('keeps what was there when a later one fails', async () => {
    await open()
    api.get.mockImplementation(answers({ [HOME]: down }))
    expect(await screen.findByRole('button', { name: 'Try again' })).toBeTruthy()
    expect(screen.getByText('2 changes are waiting for you.')).toBeTruthy()
  })
})

describe('an address of the old page', () => {
  it.each([
    ['/pdlc?open=connect', '/pdlc/connect'],
    ['/pdlc?tab=compound&learning=l-1', '/pdlc/compound?learning=l-1'],
    ['/pdlc#blueprints-app-1', '/pdlc/apps/app-1#blueprints-app-1'],
  ])('%s leads to %s', async (from, to) => {
    window.history.replaceState(null, '', from)
    api.get.mockImplementation(answers({ [HOME]: SET_UP }))
    render(<PdlcHomePage status={STATUS_ON} />)
    await waitFor(() => expect(nav.replace).toHaveBeenCalledWith(to))
    expect(screen.queryByRole('heading', { level: 1 })).toBeNull()
  })

  it('is followed too when only its # changes while the page is open', async () => {
    await open()
    window.history.replaceState(null, '', '/pdlc#learnings')
    fireEvent(window, new HashChangeEvent('hashchange'))
    await waitFor(() => expect(nav.replace).toHaveBeenCalledWith('/pdlc/compound'))
  })

  it('that names no tab there ever was opens Apps', async () => {
    window.history.replaceState(null, '', '/pdlc?tab=constructor')
    await open()
    expect(nav.replace).not.toHaveBeenCalled()
  })
})
