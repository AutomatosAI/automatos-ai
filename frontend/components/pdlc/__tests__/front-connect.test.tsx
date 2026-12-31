/** /pdlc/connect: from the list on GitHub to the first check, with one choice and one confirmation. */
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

const edition = vi.hoisted(() => ({ isEnterprise: false }))
vi.mock('@/lib/edition-name', async (importOriginal) => {
  const actual = await importOriginal<Record<string, unknown>>()
  return { ...actual, get isEnterprise() { return edition.isEnterprise } }
})
// Signing in to GitHub is this card's own work, tested with it. Here: what the page does once it has.
vi.mock('@/components/onboarding/connect-app-card', () => ({
  ConnectAppCard: ({ appName, onConnected }: { appName: string; onConnected: () => void }) => (
    <button type="button" onClick={onConnected}>Sign in to {appName}</button>
  ),
}))

import { PdlcConnectPage } from '../front/connect-page'
import { ENGINEERS_WORDS, headingsInOrder, plainText } from './support/plain-page'
import { answers, APP_CHECKABLE, COMMIT_A, POLICY_SEPARATE, refused, STATUS_ON } from './support/pdlc-fixtures'

beforeEach(() => {
  edition.isEnterprise = false
  member.role = 'editor'
  nav.push.mockReset()
  nav.replace.mockReset()
  Object.values(api).forEach((call) => call.mockReset())
  window.history.replaceState(null, '', '/pdlc/connect')
})
afterEach(cleanup)

const REPO = { full_name: 'northwind/customer-portal', name: 'customer-portal', private: true, default_branch: 'trunk', updated_at: '2020-03-05T10:00:00Z' }
const OTHER = { ...REPO, full_name: 'northwind/order-tracker', name: 'order-tracker' }
const DETECTED = {
  repository: REPO.full_name, branch: 'trunk', folder: '.', name: 'customer-portal', setup_command: 'npm ci', check_command: 'npm test',
  junit_report_path: 'junit.xml', sandbox_image: 'node:24-slim', timeout_seconds: 600, sensitive_paths: ['auth/'], needs_packages: false, notes: ['Found package.json'],
}
const SAVED = { ...APP_CHECKABLE, id: 'app-9', name: 'Customer Portal' }
const DETECT = '/api/v1/pdlc/apps/detect'
const CREATE = '/api/v1/pdlc/apps'
const FIRST_CHECK = '/api/v1/pdlc/apps/app-9/baseline'

type Reply = unknown | Error
/** What the server answers to each POST; a list is one answer per call, the last one kept. */
function posts(replies: Record<string, Reply[]>) {
  api.post.mockImplementation(async (path: string) => {
    const list = replies[path]
    if (!list) throw new Error(`Unexpected POST ${path}`)
    const reply = list.length > 1 ? list.shift() : list[0]
    if (reply instanceof Error) throw reply
    return reply
  })
}
const sent = (path: string) => api.post.mock.calls.filter(([to]) => to === path).map(([, body]) => body)
const page = (repos: unknown[], more: Record<string, unknown> = {}) => ({ repos, page: 1, per_page: 100, ...more })

async function openList(repos: unknown[] = [REPO, OTHER], apps: unknown[] = [], status = STATUS_ON) {
  api.get.mockImplementation(answers({ [CREATE]: { items: apps, total: apps.length }, '/api/v1/pdlc/approval-policy': POLICY_SEPARATE }))
  api.listGithubRepos.mockResolvedValue(page(repos, { account: 'northwind-alex' }))
  render(<PdlcConnectPage status={status} />)
  await screen.findByText('northwind-alex')
}
async function pickAndLook() {
  fireEvent.click(screen.getByRole('radio', { name: /Customer Portal/ }))
  fireEvent.click(screen.getByRole('button', { name: 'Continue' }))
  await screen.findByRole('heading', { level: 1, name: 'Here is what we found' })
}
const row = (term: string) => screen.getByText(term).closest('div')?.querySelector('dd')?.textContent

describe('someone who may connect and set up an app', () => {
  beforeEach(() => { member.role = 'admin' })

  it('gets from the list to the first check with one choice and one button', async () => {
    await openList()
    expect(api.listGithubRepos).toHaveBeenCalledWith('ws-1', 1, 100)
    const next = screen.getByRole<HTMLButtonElement>('button', { name: 'Continue' })
    expect(next.disabled).toBe(true)
    expect(screen.getAllByRole('radio').map((one) => one.closest('label')?.textContent)).toEqual(['Customer PortalChanged in March 2020', 'Order TrackerChanged in March 2020'])
    expect(plainText()).not.toMatch(ENGINEERS_WORDS)
    expect(headingsInOrder()).toBe(true)

    posts({ [DETECT]: [DETECTED], [CREATE]: [SAVED], [FIRST_CHECK]: [{ status: 'running', run_id: 'run-1', app_id: 'app-9', commit: COMMIT_A }] })
    await pickAndLook()
    expect(document.activeElement).toBe(screen.getByRole('heading', { level: 1 }))
    expect(await screen.findByText('We run the tests your team already wrote.')).toBeTruthy()
    expect(sent(DETECT)).toEqual([{ repository: REPO.full_name, branch: 'trunk', folder: '.' }])
    expect(row('App')).toBe('Customer Portal')
    expect(row('Who approves')).toBe('Someone other than the person who made the change. Two people when the change is sensitive.')
    expect(plainText()).not.toMatch(ENGINEERS_WORDS)
    expect(plainText()).not.toContain('npm')
    expect(headingsInOrder()).toBe(true)
    expect(screen.queryByRole('textbox')).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'Connect and run the first check' }))
    await waitFor(() => expect(nav.push).toHaveBeenCalledWith(`/pdlc/apps/app-9?check=run-1&commit=${COMMIT_A}`))
    expect(sent(CREATE)).toEqual([expect.objectContaining({
      name: 'Customer Portal', repository: REPO.full_name, default_branch: 'trunk', check_command: 'npm test', setup_command: 'npm ci',
    })])
    expect(sent(CREATE)[0]).toHaveProperty('allow_public_registries', false)
    expect(sent(FIRST_CHECK)).toEqual([{}])
  })

  it('when the first check does not start, tries only that again: the app is not made twice', async () => {
    await openList()
    posts({
      [DETECT]: [DETECTED], [CREATE]: [SAVED],
      [FIRST_CHECK]: [refused(502, 'GitHub could not be read.'), { status: 'running', run_id: 'run-2', app_id: 'app-9', commit: COMMIT_A }],
    })
    await pickAndLook()
    fireEvent.click(await screen.findByRole('button', { name: 'Connect and run the first check' }))
    expect((await screen.findByRole('alert')).textContent).toMatch(/is connected, but its first check did not start|GitHub could not be read/)
    expect(screen.getByRole('link', { name: 'Open Customer Portal' })).toHaveAttribute('href', '/pdlc/apps/app-9')
    expect(screen.queryByRole('button', { name: 'Back' })).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'Try the first check again' }))
    await waitFor(() => expect(nav.push).toHaveBeenCalledWith(`/pdlc/apps/app-9?check=run-2&commit=${COMMIT_A}`))
    expect(sent(CREATE)).toHaveLength(1)
    expect(sent(FIRST_CHECK)).toHaveLength(2)
  })

  it('shows why it was refused, connects nothing, and can go back to pick another', async () => {
    await openList()
    posts({ [DETECT]: [DETECTED], [CREATE]: [refused(409, 'This app is connected already.')] })
    await pickAndLook()
    fireEvent.click(await screen.findByRole('button', { name: 'Connect and run the first check' }))
    expect(await screen.findByText(/This app is connected already\./)).toBeTruthy()
    expect(sent(FIRST_CHECK)).toEqual([])
    expect(nav.push).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'Back' }))
    expect(screen.getByRole<HTMLInputElement>('radio', { name: /Customer Portal/ }).checked).toBe(true)
  })

  it('is told when we could not look at the app, and can try that again', async () => {
    await openList()
    posts({ [DETECT]: [refused(502, 'GitHub could not be read.'), DETECTED] })
    await pickAndLook()
    const again = await screen.findByRole('button', { name: 'Try again' })
    expect(screen.queryByRole('button', { name: /^Connect/ })).toBeNull()
    fireEvent.click(again)
    expect(await screen.findByRole('button', { name: 'Connect and run the first check' })).toBeTruthy()
  })

  it('connects an app whose tests were not found, says so, and starts no check that can only fail', async () => {
    await openList()
    posts({ [DETECT]: [{ ...DETECTED, check_command: null }], [CREATE]: [SAVED] })
    await pickAndLook()
    expect(await screen.findByText(/^We could not work out how\./)).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Connect this app' }))
    await waitFor(() => expect(nav.push).toHaveBeenCalledWith('/pdlc/apps/app-9'))
    expect(sent(FIRST_CHECK)).toEqual([])
  })

  it('reads that packages are downloaded before agreeing to it', async () => {
    await openList()
    posts({ [DETECT]: [{ ...DETECTED, needs_packages: true }], [CREATE]: [SAVED], [FIRST_CHECK]: [{ status: 'running', run_id: 'run-1', app_id: 'app-9' }] })
    await pickAndLook()
    expect(await screen.findByText(/we download the software packages it uses from the internet/)).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Connect and run the first check' }))
    await waitFor(() => expect(sent(CREATE)).toEqual([expect.objectContaining({ allow_public_registries: true })]))
  })

  it('is asked where packages come from in the enterprise edition, where nothing is fetched by default', async () => {
    edition.isEnterprise = true
    await openList()
    posts({ [DETECT]: [{ ...DETECTED, needs_packages: true }], [CREATE]: [SAVED] })
    await pickAndLook()
    expect(await screen.findByText(/Someone who knows the code has to say where they come from first\./)).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Connect this app' }))
    await waitFor(() => expect(nav.push).toHaveBeenCalledWith('/pdlc/apps/app-9'))
    expect(sent(CREATE)[0]).toHaveProperty('allow_public_registries', false)
  })

  it('is offered no first check while checks are switched off', async () => {
    await openList([REPO], [], { ...STATUS_ON, sandboxes_enabled: false })
    expect(screen.getByText(/^Checks are switched off/)).toBeTruthy()
    posts({ [DETECT]: [DETECTED] })
    await pickAndLook()
    expect(await screen.findByRole('button', { name: 'Connect this app' })).toBeTruthy()
  })
})

describe('an editor', () => {
  it('reads one thing when nobody has signed in to GitHub: whom to ask', async () => {
    api.get.mockImplementation(answers({ [CREATE]: { items: [], total: 0 } }))
    api.listGithubRepos.mockRejectedValue(refused(424, 'GitHub is not connected.'))
    render(<PdlcConnectPage status={STATUS_ON} />)
    expect(await screen.findByText("This workspace is not signed in to GitHub yet, so we can't show you its apps.")).toBeTruthy()
    expect(screen.queryByText(/You can connect an app/)).toBeNull()
    expect(screen.queryByText(/^Sign in to GitHub first/)).toBeNull()
    expect(screen.queryByRole('link', { name: 'Open Tools' })).toBeNull()
  })

  it('is told before starting what an admin has to do, and sends nothing kept for admins', async () => {
    await openList()
    expect(screen.getByRole('note').textContent).toContain('a workspace admin has to confirm how it is tested')
    posts({ [DETECT]: [DETECTED], [CREATE]: [SAVED] })
    await pickAndLook()
    expect(await screen.findByText(/A workspace admin has to confirm this before the first check can run\./)).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Connect this app' }))
    await waitFor(() => expect(nav.push).toHaveBeenCalledWith('/pdlc/apps/app-9'))
    const [body] = sent(CREATE) as Record<string, unknown>[]
    expect(body).toMatchObject({ name: 'Customer Portal', repository: REPO.full_name })
    for (const kept of ['setup_command', 'check_command', 'sandbox_image', 'timeout_seconds', 'sensitive_paths', 'allow_public_registries']) {
      expect(body).not.toHaveProperty(kept)
    }
    expect(sent(FIRST_CHECK)).toEqual([])
  })
})

it('someone who may only look is told so, and GitHub is not asked', async () => {
  member.role = 'viewer'
  render(<PdlcConnectPage status={STATUS_ON} />)
  expect(screen.getByTestId('read-only-line')).toBeTruthy()
  expect(screen.queryByRole('button')).toBeNull()
  expect(api.listGithubRepos).not.toHaveBeenCalled()
})

describe('the list from GitHub', () => {
  beforeEach(() => {
    api.get.mockImplementation(answers({ [CREATE]: { items: [], total: 0 } }))
  })

  it('comes after signing in, when nobody has', async () => {
    api.listGithubRepos.mockRejectedValueOnce(refused(424, 'GitHub is not connected.')).mockResolvedValue(page([REPO]))
    render(<PdlcConnectPage status={STATUS_ON} />)
    const signIn = await screen.findByRole('button', { name: 'Sign in to GITHUB' })
    expect(screen.queryByRole('alert')).toBeNull()
    expect(screen.queryByRole('button', { name: 'Continue' })).toBeNull()
    fireEvent.click(signIn)
    expect(await screen.findByRole('radio', { name: /Customer Portal/ })).toBeTruthy()
    expect(screen.getByText('Signed in to GitHub')).toBeTruthy()
  })

  it('that is empty says so; one that failed says that instead, and loads on Try again', async () => {
    api.listGithubRepos.mockResolvedValueOnce(page([]))
    render(<PdlcConnectPage status={STATUS_ON} />)
    expect(await screen.findByText('Your GitHub account can see no apps.')).toBeTruthy()
    cleanup()

    api.listGithubRepos.mockRejectedValueOnce(refused(502, 'GitHub did not answer.')).mockResolvedValue(page([REPO]))
    render(<PdlcConnectPage status={STATUS_ON} />)
    const again = await screen.findByRole('button', { name: 'Try again' })
    expect(screen.queryByText(/can see no apps/)).toBeNull()
    fireEvent.click(again)
    expect(await screen.findByRole('radio', { name: /Customer Portal/ })).toBeTruthy()
  })

  it('is searched by name, and shows more pages', async () => {
    api.listGithubRepos
      .mockResolvedValueOnce({ repos: [REPO, OTHER], page: 1, per_page: 2 })
      .mockResolvedValueOnce({ repos: [{ ...REPO, full_name: 'northwind/labels', name: 'labels' }], page: 2, per_page: 2 })
    render(<PdlcConnectPage status={STATUS_ON} />)
    fireEvent.click(await screen.findByRole('button', { name: 'Show more apps' }))
    expect(await screen.findByRole('radio', { name: /Labels/ })).toBeTruthy()
    expect(api.listGithubRepos).toHaveBeenLastCalledWith('ws-1', 2, 100)
    expect(screen.queryByRole('button', { name: 'Show more apps' })).toBeNull()
  })

  it('narrows as someone types, and says when nothing is left', async () => {
    api.listGithubRepos.mockResolvedValue({ repos: [REPO, OTHER], page: 1, per_page: 2 })
    render(<PdlcConnectPage status={STATUS_ON} />)
    const search = await screen.findByLabelText('Find an app by its name')
    fireEvent.change(search, { target: { value: 'order tr' } })
    expect(screen.getAllByRole('radio')).toHaveLength(1)
    fireEvent.change(search, { target: { value: 'zebra' } })
    expect(screen.getByText(/^No app here matches that\. There may be more/)).toBeTruthy()
  })

  it("doesn't offer an app that is connected already, and says whose a name is when two have it", async () => {
    api.get.mockImplementation(answers({ [CREATE]: { items: [{ ...APP_CHECKABLE, repository: 'Northwind/Customer-Portal', folder: '.' }], total: 1 } }))
    api.listGithubRepos.mockResolvedValue(page([REPO, { ...REPO, full_name: 'contoso/customer-portal' }]))
    render(<PdlcConnectPage status={STATUS_ON} />)
    const mine = await screen.findByRole<HTMLInputElement>('radio', { name: /Customer Portal \(northwind\)/ })
    await waitFor(() => expect(mine.disabled).toBe(true))
    expect(mine.closest('label')?.textContent).toContain('Connected already')
    expect(screen.getByRole<HTMLInputElement>('radio', { name: /Customer Portal \(contoso\)/ }).disabled).toBe(false)
  })

  it('is not the only way: the full form is there for engineers, closed', async () => {
    api.listGithubRepos.mockResolvedValue(page([REPO]))
    render(<PdlcConnectPage status={STATUS_ON} />)
    const form = (await screen.findByText('Details for engineers')).closest('details') as HTMLDetailsElement
    expect(form.open).toBe(false)
    fireEvent.change(within(form).getByLabelText('App name'), { target: { value: 'Labels' } })
    fireEvent.change(within(form).getByLabelText(/^Repository/), { target: { value: 'northwind/labels' } })
    posts({ [CREATE]: [SAVED] })
    fireEvent.click(within(form).getByRole('button', { name: /^(Connect|Save) app$/ }))
    await waitFor(() => expect(nav.push).toHaveBeenCalledWith('/pdlc/apps/app-9'))
  })
})
