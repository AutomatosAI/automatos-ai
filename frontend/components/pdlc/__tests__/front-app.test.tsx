/** /pdlc/apps/<id>: how one app is doing, its changes, its first check, and how it is set up. */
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

import { PdlcAppPage } from '../front/app-page'
import { PdlcHostingPage } from '../front/hosting-page'
import { ENGINEERS_WORDS, headingsInOrder, plainText } from './support/plain-page'
import { answers, APP_CHECKABLE, appPageRoutes, appWords, changeWords, COMMIT_A, home, refused, STATUS_ON } from './support/pdlc-fixtures'

beforeEach(() => {
  member.role = 'editor'
  nav.push.mockReset()
  nav.replace.mockReset()
  Object.values(api).forEach((call) => call.mockReset())
  window.history.replaceState(null, '', '/pdlc/apps/app-1')
})
afterEach(cleanup)

const PORTAL = { ...APP_CHECKABLE, name: 'Customer Portal' }
const FIRST_CHECK = '/api/v1/pdlc/apps/app-1/baseline'
const APP = '/api/v1/pdlc/apps/app-1'
const HOME = '/api/v1/pdlc/home'
const UNCHECKED = { [APP]: { ...PORTAL, main_baseline: null }, [HOME]: home({ apps: [appWords({ state: 'not_checked', text: 'Not checked yet.' })] }) }

async function open(more: Record<string, unknown> = {}, status = STATUS_ON) {
  api.get.mockImplementation(answers(appPageRoutes({ [APP]: PORTAL, ...more })))
  render(<PdlcAppPage appId="app-1" status={status} pollMs={0} />)
  await screen.findByRole('heading', { level: 1, name: 'Customer Portal' })
  await waitFor(() => expect(screen.queryByText('Loading the changes')).toBeNull())
}
const changes = () => within(screen.getByRole('region', { name: 'Its changes' }))

describe('the app', () => {
  it("says how it is doing in the server's words, and keeps the technical part closed", async () => {
    await open()
    expect(screen.getByText('Working. Last released on 19 December 2020.')).toBeTruthy()
    expect(screen.getByRole('link', { name: 'Check a change' })).toHaveAttribute('href', '/pdlc/check?app=app-1')
    expect(screen.getByRole('link', { name: 'Build something new' })).toHaveAttribute('href', '/pdlc/build?app=app-1')
    expect(headingsInOrder()).toBe(true)
    for (const part of document.querySelectorAll('details')) expect(part.open).toBe(false)
    // Closed parts are the panels an engineer sets up; what stands open is plain.
    const main = document.body.cloneNode(true) as HTMLElement
    main.querySelectorAll('details').forEach((part) => part.remove())
    expect(plainText(main)).not.toMatch(ENGINEERS_WORDS)
  })

  it('lists its changes once each: what waits, then what GitHub has open and nobody checked', async () => {
    const other = changeWords({ run_id: 'run-other', app: { id: 'app-2', name: 'Order Tracker' }, what: 'Not this app' })
    await open({
      [HOME]: home({ apps: [appWords()], waiting: [changeWords(), other], waiting_total: 2 }),
      '/api/v1/pdlc/apps/app-1/open-changes': { items: [
        { pull: 17, title: 'Add card payments', made_by: 'Sam', updated_at: '2020-03-05T10:00:00Z', last_check: changeWords() },
        { pull: 18, title: 'New address form', made_by: 'Priya', updated_at: '2020-03-04T10:00:00Z', last_check: null },
      ] },
    })
    const rows = changes().getAllByRole('listitem').map((row) => row.textContent)
    expect(rows).toHaveLength(2)
    expect(rows[0]).toContain("Don't release this yet")
    expect(rows[1]).toContain('New address formNot checked yet.Made by Priya. Changed in March 2020.')
    expect(changes().getByRole('link', { name: /^Check it/ })).toHaveAttribute('href', '/pdlc/check?app=app-1&change=18')
  })

  it("takes GitHub's word over the front page's for the same check", async () => {
    await open({
      [HOME]: home({ apps: [appWords()], waiting: [changeWords({ verdict: 'safe', headline: 'Safe to release' })], waiting_total: 1 }),
      '/api/v1/pdlc/apps/app-1/open-changes': { items: [
        { pull: 17, title: 'Add card payments', made_by: 'Sam', updated_at: '2020-03-05T10:00:00Z', last_check: changeWords({ why: 'There is a newer version.' }) },
      ] },
    })
    expect(changes().getAllByRole('listitem')).toHaveLength(1)
    expect(changes().getByText('There is a newer version.')).toBeTruthy()
    expect(screen.queryByText('Safe to release')).toBeNull()
  })

  it('says a list of changes that failed did, not that there is none', async () => {
    await open({ '/api/v1/pdlc/apps/app-1/open-changes': () => { throw refused(502, 'GitHub could not be read.') } })
    expect(await changes().findByRole('button', { name: 'Try again' })).toBeTruthy()
    expect(screen.queryByText('No change is waiting to go in.')).toBeNull()
  })

  it('says so when it could not be loaded, and loads on Try again', async () => {
    api.get.mockImplementation(answers(appPageRoutes({ [APP]: () => { throw refused(500, 'Internal Server Error') } })))
    render(<PdlcAppPage appId="app-1" status={STATUS_ON} />)
    const again = await screen.findByRole('button', { name: 'Try again' })
    api.get.mockImplementation(answers(appPageRoutes({ [APP]: PORTAL })))
    fireEvent.click(again)
    expect(await screen.findByRole('heading', { level: 1, name: 'Customer Portal' })).toBeTruthy()
  })

  it('opens the automations for the link old messages carry', async () => {
    Element.prototype.scrollIntoView = vi.fn()
    window.history.replaceState(null, '', '/pdlc/apps/app-1#blueprints-app-1')
    await open()
    await waitFor(() => expect(document.getElementById('blueprints-app-1')?.closest('details')?.open).toBe(true))
  })
})

describe('the first check', () => {
  it('that was started while connecting is followed to its end, asked for by name, and leaves the address', async () => {
    window.history.replaceState(null, '', `/pdlc/apps/app-1?check=run-1&commit=${COMMIT_A}`)
    api.post
      .mockResolvedValueOnce({ status: 'running', run_id: 'run-1', app_id: 'app-1', commit: COMMIT_A })
      .mockResolvedValue({ status: 'completed', run_id: 'run-1', app_id: 'app-1', commit: COMMIT_A })
    await open(UNCHECKED)
    expect(await screen.findByText('The check of Customer Portal is finished.')).toBeTruthy()
    expect(api.post.mock.calls).toEqual([
      [FIRST_CHECK, { commit: COMMIT_A, run_id: 'run-1' }],
      [FIRST_CHECK, { commit: COMMIT_A, run_id: 'run-1' }],
    ])
    expect(nav.replace).toHaveBeenCalledWith('/pdlc/apps/app-1')
    expect(api.get.mock.calls.filter(([path]) => path === HOME)).toHaveLength(2)
  })

  it('is one button when there was none, and needs no version typed', async () => {
    await open(UNCHECKED)
    api.post
      .mockResolvedValueOnce({ status: 'running', run_id: 'run-2', app_id: 'app-1', commit: COMMIT_A })
      .mockResolvedValue({ status: 'completed', run_id: 'run-2', app_id: 'app-1', commit: COMMIT_A })
    fireEvent.click(screen.getByRole('button', { name: 'Run the first check' }))
    await screen.findByText('The check of Customer Portal is finished.')
    expect(api.post.mock.calls).toEqual([[FIRST_CHECK, {}], [FIRST_CHECK, { commit: COMMIT_A, run_id: 'run-2' }]])
  })

  it('that was lost from sight is looked at again, never started twice', async () => {
    await open(UNCHECKED)
    api.post
      .mockResolvedValueOnce({ status: 'running', run_id: 'run-3', app_id: 'app-1', commit: COMMIT_A })
      .mockRejectedValueOnce(refused(503, 'Try later.'))
      .mockResolvedValue({ status: 'completed', run_id: 'run-3', app_id: 'app-1', commit: COMMIT_A })
    fireEvent.click(screen.getByRole('button', { name: 'Run the first check' }))
    fireEvent.click(await screen.findByRole('button', { name: 'Look again' }))
    await screen.findByText('The check of Customer Portal is finished.')
    expect(api.post.mock.calls.slice(1).every(([, body]) => body.run_id === 'run-3')).toBe(true)
  })

  it.each([
    ['someone may only look', () => { member.role = 'viewer' }, STATUS_ON, UNCHECKED],
    ['checks are switched off', () => undefined, { ...STATUS_ON, sandboxes_enabled: false }, UNCHECKED],
    ['the app was checked already', () => undefined, STATUS_ON, {}],
  ])('is not offered when %s', async (_why, set, status, more) => {
    set()
    await open(more, status)
    expect(screen.queryByRole('button', { name: 'Run the first check' })).toBeNull()
  })
})

describe('an app nobody has said how to test', () => {
  const UNTOLD = { ...UNCHECKED, [APP]: { ...PORTAL, check_command: null, main_baseline: null } }

  it('is confirmed by an admin in one press, and then checked', async () => {
    member.role = 'admin'
    await open(UNTOLD)
    const part = within(screen.getByRole('region', { name: 'How it is tested' }))
    api.post.mockImplementation(async (path: string) =>
      path.endsWith('/detect')
        ? { repository: PORTAL.repository, branch: 'main', folder: PORTAL.folder, name: 'x', check_command: 'npm test', setup_command: 'npm ci', timeout_seconds: 600 }
        : { status: 'completed', run_id: 'run-4', app_id: 'app-1', commit: COMMIT_A })
    fireEvent.click(part.getByRole('button', { name: 'See how it would be tested' }))
    expect(await part.findByText('We run the tests your team already wrote.')).toBeTruthy()
    api.patch.mockResolvedValue(PORTAL)
    fireEvent.click(part.getByRole('button', { name: 'Yes, test it that way' }))
    await screen.findByText('The check of Customer Portal is finished.')
    const [path, body] = api.patch.mock.calls[0]
    expect(path).toBe(APP)
    expect(body).toMatchObject({ check_command: 'npm test', setup_command: 'npm ci' })
    for (const own of ['name', 'repository', 'folder', 'default_branch', 'allow_forks', 'merge_enabled', 'allow_public_registries']) expect(body).not.toHaveProperty(own)
  })

  it('tells an editor whom to ask, and offers them no button they would be refused', async () => {
    await open(UNTOLD)
    const part = within(screen.getByRole('region', { name: 'How it is tested' }))
    expect(part.getByText(/Ask a workspace admin to open this page and confirm it\./)).toBeTruthy()
    expect(part.queryByRole('button')).toBeNull()
  })

  it('opens the whole form for an admin who would rather fill it in', async () => {
    member.role = 'admin'
    await open(UNTOLD)
    api.post.mockRejectedValue(refused(502, 'GitHub could not be read.'))
    fireEvent.click(screen.getByRole('button', { name: 'See how it would be tested' }))
    fireEvent.click(await screen.findByRole('button', { name: 'Fill it in yourself' }))
    const name = screen.getByLabelText<HTMLInputElement>('App name')
    expect(name.closest('details')?.open).toBe(true)
    expect(document.activeElement).toBe(name)
  })
})

describe('Hosting', () => {
  it('opens the form that connects a cluster for the link other pages give, and only then', async () => {
    member.role = 'admin'
    api.get.mockImplementation(answers({ '/api/v1/pdlc/deploy-targets': { targets: [], providers: [] }, '/api/v1/pdlc/clusters': { clusters: [], total: 0 } }))
    window.history.replaceState(null, '', '/pdlc/targets')
    render(<PdlcHostingPage />)
    await screen.findByTestId('pdlc-clusters-panel')
    expect(screen.queryByLabelText(/^Cluster name/)).toBeNull()
    cleanup()
    window.history.replaceState(null, '', '/pdlc/targets?connect=cluster')
    render(<PdlcHostingPage />)
    expect(await screen.findByLabelText(/^Cluster name/)).toBeTruthy()
  })
})
