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
import { answers, APP_CHECKABLE, appPageRoutes, appWords, home, inWords, makeProof, STATUS_ON } from './support/pdlc-fixtures'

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
  settings: { href: '/pdlc/apps/app-1?settings=tests', label: "Open the app's settings", who: 'admin' },
})
const ON_GITHUB = { href: 'https://github.com/acme/portal/pull/42', label: 'Open it on GitHub', is_next: false }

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

  it('keeps what is on the page when that fails too, and says so', async () => {
    await openChange(SILENT)
    api.get.mockRejectedValue(new Error('down'))
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    await waitFor(() => expect(screen.getByRole('alert').textContent).toContain('Could not load this change.'))
    expect(screen.getByRole('heading', { level: 2, name: NO_TESTS.headline })).toBeTruthy()
  })
})

describe('where a change is merged', () => {
  const APPROVED = inWords({ verdict: 'finished', headline: 'Approved', on_github: { ...ON_GITHUB, is_next: true }, check_again: { may: true, why_not: null } })
  const WAITS = inWords({
    verdict: 'safe', headline: 'Ready to approve', on_github: ON_GITHUB,
    approve: { may: true, card_id: 77, why_not: null, still_needed: 1, does: 'We tell GitHub.', answer: 'yes', confirm_not_author: false },
  })

  it('is the loud button once it is approved, in a tab of its own', async () => {
    await openChange(APPROVED)
    expect(louds()).toEqual(['Open it on GitHub (opens in a new tab)'])
    const link = screen.getByRole('link', { name: /^Open it on GitHub/ })
    expect([link.getAttribute('href'), link.getAttribute('target'), link.getAttribute('rel')]).toEqual([ON_GITHUB.href, '_blank', 'noopener noreferrer'])
  })

  it('is offered right after the approval, before the way back', async () => {
    await openChange(WAITS)
    expect(louds()).toEqual(['Approve'])
    api.post.mockResolvedValue({})
    api.get.mockResolvedValue(makeProof({ in_words: { ...APPROVED, approve: { ...APPROVED.approve, still_needed: 0 } } }))
    fireEvent.click(screen.getByRole('button', { name: 'Approve' }))
    await screen.findByRole('heading', { level: 1, name: 'Approved' })
    const links = screen.getAllByRole('link')
    expect(links.map((one) => one.textContent)).toEqual(['Open it on GitHub (opens in a new tab)', 'Back to Apps'])
    expect(links.map(isLoud)).toEqual([true, false])
  })

  it('is not offered after an approval that is not the last one', async () => {
    await openChange({ ...WAITS, approve: { ...WAITS.approve, still_needed: 2 } })
    api.post.mockResolvedValue({})
    api.get.mockResolvedValue(makeProof({ in_words: { ...WAITS, approve: { ...WAITS.approve, may: false, still_needed: 1 } } }))
    fireEvent.click(screen.getByRole('button', { name: 'Approve' }))
    await screen.findByRole('heading', { level: 1, name: /^Your approval is saved/ })
    expect(screen.queryByRole('link', { name: /GitHub/ })).toBeNull()
  })

  it('is a quiet link before that, and for who may only look', async () => {
    await openChange(WAITS)
    expect(screen.getAllByRole('link', { name: /^Open it on GitHub/ })).toHaveLength(1)
    cleanup()
    member.role = 'viewer'
    await openChange(APPROVED)
    expect(bar()).toEqual([])
    expect(screen.getAllByRole('link', { name: /^Open it on GitHub/ })).toHaveLength(1)
  })
})

describe('the app, when its settings are what to change', () => {
  const LAST = { ...PORTAL, main_baseline: { ...PORTAL.main_baseline, outcome: 'no tests found' } }
  const STUCK = appWords({ state: 'not_checked', text: 'Not checked yet. We found no tests to run.', fix: 'Say how to run its tests.', fix_in_settings: 'admin', check_again: { may: true, why_not: null } })

  async function openApp(address = '/pdlc/apps/app-1') {
    window.history.replaceState(null, '', address)
    api.get.mockImplementation(answers(appPageRoutes({ '/api/v1/pdlc/apps/app-1': LAST, '/api/v1/pdlc/home': home({ apps: [STUCK] }) })))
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

  it('opens them by itself for the link of a change', async () => {
    await openApp('/pdlc/apps/app-1?settings=tests')
    await waitFor(() => expect(document.activeElement).toBe(command()))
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
