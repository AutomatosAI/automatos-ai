/** Where the next thing is done when it is not done on this page: the app's settings, or GitHub. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'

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

import type { PdlcChangeInWords } from '@/lib/api/pdlc-words'
import type { PdlcModuleStatus } from '@/lib/api/pdlc'
import { PdlcAppPage } from '../front/app-page'
import { PdlcChangePage } from '../front/change-page'
import { PdlcCheckPage } from '../front/check-page'
import { answers, APP_CHECKABLE, appPageRoutes, appWords, changeWords, home, inWords, makeProof, STATUS_ON } from './support/pdlc-fixtures'

const CHANGE = '/api/v1/pdlc/changes/run-42'
const PORTAL = { ...APP_CHECKABLE, name: 'Customer Portal' }

beforeEach(() => {
  member.role = 'admin'
  nav.push.mockReset()
  nav.replace.mockReset()
  Object.values(api).forEach((call) => call.mockReset())
})
afterEach(() => {
  cleanup()
  window.history.replaceState(null, '', '/')
})

async function openChange(words: PdlcChangeInWords) {
  api.get.mockImplementation(async (path: string) => {
    if (path.startsWith(CHANGE)) return makeProof({ in_words: words })
    throw new Error(`Unexpected GET ${path}`)
  })
  render(<PdlcChangePage runId="run-42" pollMs={60_000} />)
  await screen.findByRole('region', { name: 'Result' })
}
const isLoud = (one: HTMLElement) => /(^| )bg-primary( |$)/.test(one.className)
const bar = () => {
  const found = screen.queryByTestId('change-buttons')
  return found ? [...found.querySelectorAll<HTMLElement>('a, button')] : []
}
const names = () => bar().map((one) => one.textContent)
const louds = () => bar().filter(isLoud).map((one) => one.textContent)

const NO_TESTS = inWords({
  verdict: 'could_not_check', headline: "We can't tell if this is safe", why: 'We found no tests to run.',
  send_back: { may: false, to: 'Sam', why_not: "An owner or admin has to say in the app's settings how to run its tests.", preview: '', sent_at: null },
  check_again: { may: true, why_not: null },
  settings: { href: '/pdlc/apps/app-1?settings=tests', label: "Open the app's settings", who: 'admin', changed_since: false },
})
const ON_GITHUB = { href: 'https://github.com/acme/portal/pull/42', label: 'Open it on GitHub' }

describe('a change whose app has to be set up first', () => {
  it('leads to the settings with the loud button, and a new check stays quiet', async () => {
    await openChange(NO_TESTS)
    expect(names()).toEqual(["Open the app's settings", 'Check again'])
    expect(louds()).toEqual(["Open the app's settings"])
    expect(screen.getByRole('link', { name: "Open the app's settings" })).toHaveAttribute('href', '/pdlc/apps/app-1?settings=tests')
  })

  it('tells an editor who can, and has no loud button that would change nothing', async () => {
    member.role = 'editor'
    await openChange(NO_TESTS)
    expect(names()).toEqual(['Check again'])
    expect(louds()).toEqual([])
    expect(screen.getByText(/^An owner or admin has to say/)).toBeTruthy()
  })

  it('leads an editor there when an editor can put it right', async () => {
    member.role = 'editor'
    await openChange({ ...NO_TESTS, settings: { ...NO_TESTS.settings!, who: 'editor' } })
    expect(louds()).toEqual(["Open the app's settings"])
  })
})

it('asks for a new check first once the app was changed after the last one', async () => {
  await openChange({ ...NO_TESTS, settings: { ...NO_TESTS.settings!, changed_since: true } })
  expect(names()).toEqual(['Check again', "Open the app's settings"])
  expect(louds()).toEqual(['Check again'])
})

describe('a change that only GitHub was silent about', () => {
  const SILENT = { ...NO_TESTS, settings: null, look_again: true, why: 'We could not ask GitHub.' }

  it('is looked at again without testing it again', async () => {
    await openChange(SILENT)
    expect(louds()).toEqual(['Try again'])
    api.get.mockResolvedValue(makeProof({ in_words: inWords({ verdict: 'safe', headline: 'Ready to approve' }) }))
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(await screen.findByRole('heading', { level: 2, name: 'Ready to approve' })).toBeTruthy()
    expect(api.post).not.toHaveBeenCalled()
  })

  it('says so beside the buttons when GitHub is silent again, and not once it answers', async () => {
    await openChange(SILENT)
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    const said = await screen.findByText(/^GitHub still has not answered\./)
    expect(said.closest('[role="alert"]')).toBeTruthy()
    expect(screen.getByTestId('change-buttons').parentElement?.contains(said)).toBe(true)
    api.get.mockResolvedValue(makeProof({ in_words: inWords({ verdict: 'safe', headline: 'Ready to approve' }) }))
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    await screen.findByRole('heading', { level: 2, name: 'Ready to approve' })
    expect(screen.queryByText(/^GitHub still/)).toBeNull()
  })

  it('drops a late answer when the page was read again meanwhile', async () => {
    await openChange(SILENT)
    let late: (proof: unknown) => void = () => undefined
    api.get.mockImplementationOnce(() => new Promise((resolve) => { late = resolve }))
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    api.get.mockResolvedValue(makeProof({ in_words: inWords({ verdict: 'safe', headline: 'Ready to approve' }) }))
    fireEvent.click(screen.getByText('Details for engineers'))
    fireEvent.click(screen.getByRole('button', { name: 'Refresh' }))
    await screen.findByRole('heading', { level: 2, name: 'Ready to approve' })
    await act(async () => late(makeProof({ in_words: SILENT })))
    expect(screen.getByRole('heading', { level: 2, name: 'Ready to approve' })).toBeTruthy()
    expect(screen.queryByText(/^GitHub still/)).toBeNull()
  })

  it('keeps what is on the page when that fails too, and says so beside the buttons', async () => {
    await openChange(SILENT)
    api.get.mockRejectedValue(new Error('down'))
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(await screen.findByText(/^We could not look again\./)).toBeTruthy()
    expect(screen.getByRole('heading', { level: 2, name: NO_TESTS.headline })).toBeTruthy()
  })
})

describe('where a change is merged', () => {
  const WAITS = inWords({
    verdict: 'safe', headline: 'Ready to approve', on_github: ON_GITHUB,
    approve: { may: true, card_id: 77, why_not: null, still_needed: 1, does: 'We tell GitHub.', answer: 'yes', confirm_not_author: false },
  })
  const github = () => screen.getByRole('link', { name: /^Open it on GitHub/ })

  it.each(['admin', 'editor', 'viewer'] as const)('is a quiet link for %s, in a tab of its own: merging is not for everybody', async (role) => {
    member.role = role
    await openChange(WAITS)
    expect([github().getAttribute('href'), github().getAttribute('target'), github().getAttribute('rel')]).toEqual([ON_GITHUB.href, '_blank', 'noopener noreferrer'])
    expect([isLoud(github()), bar().includes(github())]).toEqual([false, false])
  })

  it('is offered right after the approval too, where the way back stays the loud one', async () => {
    await openChange(WAITS)
    api.post.mockResolvedValue({})
    api.get.mockResolvedValue(makeProof({ in_words: { ...WAITS, verdict: 'checking', approve: { ...WAITS.approve, may: false, still_needed: 0 } } }))
    fireEvent.click(screen.getByRole('button', { name: 'Approve' }))
    await screen.findByRole('heading', { level: 1, name: 'Approved' })
    expect(screen.getAllByRole('link').map((one) => [one.textContent, isLoud(one)])).toEqual([['Open it on GitHub (opens in a new tab)', false], ['Back to Apps', true]])
  })
})

describe('the app, when its settings are what to change', () => {
  const LAST = { ...PORTAL, main_baseline: { ...PORTAL.main_baseline, outcome: 'no tests found' } }
  const STUCK = appWords({ state: 'not_checked', text: 'Not checked yet. We found no tests to run.', fix: 'Say how to run its tests.', fix_in_settings: { field: 'tests', who: 'admin', changed_since: false }, check_again: { may: true, why_not: null } })

  async function openApp(address = '/pdlc/apps/app-1', stuck = STUCK) {
    window.history.replaceState(null, '', address)
    api.get.mockImplementation(answers(appPageRoutes({ '/api/v1/pdlc/apps/app-1': LAST, '/api/v1/pdlc/home': home({ apps: [stuck] }) })))
    render(<PdlcAppPage appId="app-1" status={STATUS_ON} pollMs={0} />)
    await screen.findByRole('region', { name: 'The last check' })
  }
  const command = () => document.getElementById('pdlc-app-check') as HTMLInputElement | null

  it('opens them at how its tests are run', async () => {
    await openApp()
    expect(command()).toBeNull()
    const settings = screen.getByRole('button', { name: "Open the app's settings" })
    expect([isLoud(settings), isLoud(screen.getByRole('button', { name: 'Check again' }))]).toEqual([true, false])
    fireEvent.click(settings)
    expect(document.activeElement).toBe(command())
    expect(command()?.closest('details')?.open).toBe(true)
  })

  it('goes there again when it is pressed again, also after the part was closed by hand', async () => {
    await openApp('/pdlc/apps/app-1?settings=tests')
    await waitFor(() => expect(document.activeElement).toBe(command()))
    const part = command()?.closest('details') as HTMLDetailsElement
    part.open = false
    const settings = screen.getByRole('button', { name: "Open the app's settings" })
    settings.focus()
    fireEvent.click(settings)
    expect([part.open, document.activeElement === command()]).toEqual([true, true])
  })

  it('has one loud button, which is Save while the settings are open', async () => {
    await openApp()
    const loud = () => [...document.querySelectorAll<HTMLElement>('a, button')].filter(isLoud).map((one) => one.textContent)
    expect(loud()).toEqual(["Open the app's settings"])
    fireEvent.click(screen.getByRole('button', { name: "Open the app's settings" }))
    expect(loud()).toEqual(['Save app'])
  })

  it('asks for a new check first once its settings were changed after the last one, also after a reload', async () => {
    await openApp('/pdlc/apps/app-1', { ...STUCK, fix_in_settings: { field: 'tests', who: 'admin', changed_since: true } })
    expect([...document.querySelectorAll<HTMLElement>('a, button')].filter(isLoud).map((one) => one.textContent)).toEqual(['Check again'])
  })

  it('asks an editor for a new check first too, once an admin has changed what only an admin may', async () => {
    member.role = 'editor'
    await openApp('/pdlc/apps/app-1', { ...STUCK, fix_in_settings: { field: 'tests', who: 'admin', changed_since: true } })
    expect(screen.queryByRole('button', { name: "Open the app's settings" })).toBeNull()
    expect([...document.querySelectorAll<HTMLElement>('a, button')].filter(isLoud).map((one) => one.textContent)).toEqual(['Check again'])
  })

  it.each([
    ['its first check, before anything else', { ...LAST, main_baseline: null }, appWords({ state: 'not_checked', text: 'Not checked yet.', check_again: { may: true, why_not: null } }), true, ['Run the first check']],
    ['how it is tested, when nobody said so', { ...LAST, check_command: null }, appWords({ state: 'not_checked', text: 'Not checked yet.' }), true, ['See how it would be tested']],
    ['a change that waits', LAST, appWords(), true, ["See what to do: Customer Portal: Add card payments"]],
    ['a new change, when nothing waits', LAST, appWords(), false, ['Check a change']],
  ] as const)('has one loud button for %s', async (_what, app, words, waits, loud) => {
    const waiting = waits ? [changeWords()] : []
    window.history.replaceState(null, '', '/pdlc/apps/app-1')
    api.get.mockImplementation(answers(appPageRoutes({ '/api/v1/pdlc/apps/app-1': app, '/api/v1/pdlc/home': home({ apps: [words], waiting, waiting_total: waiting.length }) })))
    render(<PdlcAppPage appId="app-1" status={STATUS_ON} />)
    await waitFor(() => expect([...document.querySelectorAll<HTMLElement>('a, button')].filter(isLoud).map((one) => one.textContent)).toEqual(loud))
  })

  it.each([['setup', '#pdlc-app-setup'], ['forks', '#pdlc-app-forks'], ['results', '#pdlc-app-junit']] as const)('opens them at %s for the link that names it', async (field, where) => {
    await openApp(`/pdlc/apps/app-1?settings=${field}`)
    await waitFor(() => expect(document.activeElement).toBe(document.querySelector(where)))
    expect(window.location.search).toBe('')
  })

  it('opens them by itself for the link of a change', async () => {
    await openApp('/pdlc/apps/app-1?settings=tests')
    await waitFor(() => expect(document.activeElement).toBe(command()))
  })

  it('opens them at where its tests write their results for an editor, who may change that', async () => {
    member.role = 'editor'
    await openApp('/pdlc/apps/app-1', { ...STUCK, fix_in_settings: { field: 'results', who: 'editor', changed_since: false } })
    fireEvent.click(screen.getByRole('button', { name: "Open the app's settings" }))
    await waitFor(() => expect(document.activeElement).toBe(document.getElementById('pdlc-app-junit')))
    expect(command()).toBeDisabled()
  })

  it('has no such button for who may not change that', async () => {
    member.role = 'editor'
    await openApp()
    expect(screen.queryByRole('button', { name: "Open the app's settings" })).toBeNull()
    expect(screen.getByText('Say how to run its tests.')).toBeTruthy()
  })
})

it('shows the box for a link without opening anything', async () => {
  window.history.replaceState(null, '', '/pdlc/check')
  api.get.mockImplementation(answers({ '/api/v1/pdlc/apps': { items: [PORTAL], total: 1 }, '/api/v1/pdlc/apps/app-1/open-changes': { items: [] } }))
  render(<PdlcCheckPage status={STATUS_ON as PdlcModuleStatus} />)
  const box = await within(await screen.findByRole('region', { name: 'Or paste a link to the change' })).findByLabelText('The link to it on GitHub')
  expect(box.closest('details')).toBeNull()
})
