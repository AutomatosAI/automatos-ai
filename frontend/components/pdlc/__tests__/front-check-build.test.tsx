/** /pdlc/check and /pdlc/build: pick an app, then a change to check or something to build. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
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

import type { ReactElement } from 'react'
import { PdlcBuildPage } from '../front/build-page'
import { PdlcCheckPage } from '../front/check-page'
import { titleOf } from '../front/use-build'
import { ENGINEERS_WORDS, headingsInOrder, plainText } from './support/plain-page'
import { answers, APP_CHECKABLE, changeWords, refused, STATUS_ON } from './support/pdlc-fixtures'

beforeEach(() => {
  member.role = 'editor'
  nav.push.mockReset()
  nav.replace.mockReset()
  Object.values(api).forEach((call) => call.mockReset())
  window.history.replaceState(null, '', '/pdlc/check')
})
afterEach(cleanup)

const PORTAL = { ...APP_CHECKABLE, name: 'Customer Portal' }
const TRACKER = { ...APP_CHECKABLE, id: 'app-2', name: 'Order Tracker', repository: 'northwind/order-tracker', check_command: null }
const APPS = '/api/v1/pdlc/apps'
const PROVE = '/api/v1/pdlc/changes/prove'
const BUILD = '/api/v1/pdlc/changes/from-ticket'
const TICKET = { id: 901, title: 'Delivery day', workspace_seq: 42 }
const OPEN = [
  { pull: 17, title: 'Add card payments', made_by: 'Sam', updated_at: '2020-03-05T10:00:00Z', last_check: changeWords() },
  { pull: 18, title: 'New address form', made_by: 'Priya', updated_at: '2020-03-04T10:00:00Z', last_check: null },
]
const down = () => { throw refused(500, 'Internal Server Error') }

function show(page: ReactElement, apps: unknown[] = [PORTAL], more: Record<string, unknown> = {}) {
  api.get.mockImplementation(answers({
    [APPS]: { items: apps, total: apps.length },
    '/api/v1/pdlc/apps/app-1/open-changes': { items: OPEN },
    '/api/v1/pdlc/apps/app-2/open-changes': { items: [] },
    ...more,
  }))
  const client = new QueryClient({ defaultOptions: { mutations: { retry: false } } })
  render(<QueryClientProvider client={client}>{page}</QueryClientProvider>)
}

describe('checking a change', () => {
  it('takes a pick from the list, and opens the check', async () => {
    show(<PdlcCheckPage status={STATUS_ON} />)
    const change = await screen.findByRole('radio', { name: /New address form/ })
    expect(screen.getByText('Made by Sam. Changed in March 2020. Last check: Don\'t release this yet.')).toBeTruthy()
    const start = screen.getByRole<HTMLButtonElement>('button', { name: 'Check this change' })
    expect(start.disabled).toBe(true)
    fireEvent.click(change)
    api.post.mockResolvedValue({ run_id: 'run-7' })
    fireEvent.click(start)
    await waitFor(() => expect(nav.push).toHaveBeenCalledWith('/pdlc/changes/run-7'))
    expect(api.post).toHaveBeenCalledWith(PROVE, { app_id: 'app-1', repo: 'acme/checkout', pull: 18 })
    expect(headingsInOrder()).toBe(true)
    expect(plainText()).not.toMatch(ENGINEERS_WORDS)
  })

  it('opens on the app and the change a link names', async () => {
    window.history.replaceState(null, '', '/pdlc/check?app=app-1&change=17')
    show(<PdlcCheckPage status={STATUS_ON} />, [TRACKER, PORTAL])
    expect((await screen.findByRole<HTMLInputElement>('radio', { name: /Add card payments/ })).checked).toBe(true)
    expect(screen.getByRole<HTMLInputElement>('radio', { name: 'Customer Portal' }).checked).toBe(true)
  })

  it('takes a link to the change too, and names the app only when the link is of that app', async () => {
    show(<PdlcCheckPage status={STATUS_ON} />)
    const box = await screen.findByLabelText('The link to it on GitHub')
    api.post.mockResolvedValue({ run_id: 'run-7' })
    fireEvent.change(box, { target: { value: 'https://github.com/acme/checkout/pull/42' } })
    fireEvent.click(screen.getByRole('button', { name: 'Check it' }))
    await waitFor(() => expect(api.post).toHaveBeenLastCalledWith(PROVE, { pr_url: 'https://github.com/acme/checkout/pull/42', app_id: 'app-1' }))
    cleanup()
    show(<PdlcCheckPage status={STATUS_ON} />)
    fireEvent.change(await screen.findByLabelText('The link to it on GitHub'), { target: { value: 'https://github.com/acme/other/pull/1' } })
    fireEvent.click(screen.getByRole('button', { name: 'Check it' }))
    await waitFor(() => expect(api.post).toHaveBeenLastCalledWith(PROVE, { pr_url: 'https://github.com/acme/other/pull/1' }))
  })

  it("says why it was refused in the server's words, and keeps the pick", async () => {
    show(<PdlcCheckPage status={STATUS_ON} />)
    fireEvent.click(await screen.findByRole('radio', { name: /New address form/ }))
    api.post.mockRejectedValue({ message: 'Conflict', body: { detail: { message: 'Version 1 needs a second person to confirm before runs can start.' } } })
    fireEvent.click(screen.getByRole('button', { name: 'Check this change' }))
    expect(await screen.findByText(/Version 1 needs a second person to confirm before runs can start\./)).toBeTruthy()
    expect(screen.getByRole<HTMLInputElement>('radio', { name: /New address form/ }).checked).toBe(true)
    expect(nav.push).not.toHaveBeenCalled()
  })

  it('says a list that failed did, and one that is empty is', async () => {
    show(<PdlcCheckPage status={STATUS_ON} />, [PORTAL], { '/api/v1/pdlc/apps/app-1/open-changes': down })
    expect(await screen.findByRole('button', { name: 'Try again' })).toBeTruthy()
    expect(screen.queryByText(/has no change waiting/)).toBeNull()
    cleanup()
    show(<PdlcCheckPage status={STATUS_ON} />, [TRACKER])
    expect(await screen.findByText('Order Tracker has no change waiting to go in.')).toBeTruthy()
    expect(screen.getByRole('link', { name: 'Open Order Tracker to set that up' })).toHaveAttribute('href', '/pdlc/apps/app-2')
  })
})

it('offers no check of an app nobody has said how to test', async () => {
  show(<PdlcCheckPage status={STATUS_ON} />, [{ ...PORTAL, check_command: null }])
  expect(await screen.findByText('New address form')).toBeTruthy()
  expect(screen.queryByRole('button', { name: /^Check/ })).toBeNull()
  cleanup()
  // A link can be to another app, one that can be checked.
  show(<PdlcCheckPage status={STATUS_ON} />, [TRACKER, PORTAL])
  expect(await screen.findByRole('button', { name: 'Check it' })).toBeTruthy()
})

describe('building something new', () => {
  const text = 'Customers can choose a delivery day.\nA full day is greyed out.'
  const type = async () => fireEvent.change(await screen.findByLabelText('What do you want?'), { target: { value: text } })
  const press = (name: string) => fireEvent.click(screen.getByRole('button', { name }))
  const box = () => screen.getByLabelText<HTMLTextAreaElement>('What do you want?')

  it('saves what was typed as a ticket, and starts from it', async () => {
    show(<PdlcBuildPage status={STATUS_ON} />)
    await type()
    api.request.mockResolvedValue(TICKET)
    api.post.mockResolvedValue({ run_id: 'run-8' })
    press('Start')
    await waitFor(() => expect(nav.push).toHaveBeenCalledWith('/pdlc/changes/run-8'))
    const [path, init] = api.request.mock.calls[0]
    expect(path).toBe('/api/v1/tasks')
    expect(JSON.parse(init.body)).toEqual({ title: 'Customers can choose a delivery day.', description: text, priority: 'medium' })
    expect(api.post).toHaveBeenCalledWith(BUILD, { app_id: 'app-1', ticket_id: 42 })
    expect(plainText()).not.toMatch(ENGINEERS_WORDS)
    expect(headingsInOrder()).toBe(true)
  })

  it('keeps what was typed when no ticket could be made, and makes one on the next try', async () => {
    show(<PdlcBuildPage status={STATUS_ON} />)
    await type()
    api.request.mockRejectedValueOnce(refused(500, 'Internal Server Error')).mockResolvedValue(TICKET)
    api.post.mockResolvedValue({ run_id: 'run-8' })
    press('Start')
    expect((await screen.findByRole('alert')).textContent).toContain('What you wrote could not be saved as a ticket.')
    expect(box().value).toBe(text)
    expect(api.post).not.toHaveBeenCalled()
    press('Start')
    await waitFor(() => expect(nav.push).toHaveBeenCalledWith('/pdlc/changes/run-8'))
  })

  it('makes no second ticket when only the start failed, and says where the first one is', async () => {
    show(<PdlcBuildPage status={STATUS_ON} />)
    await type()
    api.request.mockResolvedValue(TICKET)
    api.post.mockRejectedValueOnce(refused(500, 'Internal Server Error')).mockResolvedValue({ run_id: 'run-8' })
    press('Start')
    expect((await screen.findByRole('alert')).textContent).toContain('is saved, but the work did not start.')
    expect(box().value).toBe(text)
    expect(screen.getByRole('link', { name: /^ticket/ }).getAttribute('href')).toContain('901')
    press('Try to start it again')
    await waitFor(() => expect(nav.push).toHaveBeenCalledWith('/pdlc/changes/run-8'))
    expect(api.request).toHaveBeenCalledTimes(1)
    expect(api.post).toHaveBeenCalledTimes(2)
  })

  it('asks for what is missing instead of sending it', async () => {
    show(<PdlcBuildPage status={STATUS_ON} />, [PORTAL, TRACKER])
    await screen.findByLabelText('What do you want?')
    press('Start')
    expect(screen.getByRole('alert').textContent).toBe('Write what you want first.')
    await type()
    press('Start')
    expect(screen.getByRole('alert').textContent).toBe('Pick an app first.')
    fireEvent.click(screen.getByRole('radio', { name: 'Order Tracker' }))
    press('Start')
    expect(screen.getByRole('alert').textContent).toBe('Someone has to say how Order Tracker is tested first.')
    expect(api.request).not.toHaveBeenCalled()
  })

  it('builds a ticket that is there already, asked for only once someone wants one', async () => {
    show(<PdlcBuildPage status={STATUS_ON} />)
    await screen.findByLabelText('What do you want?')
    expect(api.request).not.toHaveBeenCalled()
    api.request.mockResolvedValue({ tasks: [TICKET, { id: 902, title: 'A step of a mission', workspace_seq: null }] })
    const part = screen.getByText('Or pick a ticket you already have').closest('details') as HTMLDetailsElement
    part.open = true
    fireEvent(part, new Event('toggle'))
    fireEvent.click(await screen.findByRole('radio', { name: /Delivery day/ }))
    expect(screen.queryByRole('radio', { name: /A step of a mission/ })).toBeNull()
    api.post.mockResolvedValue({ run_id: 'run-8' })
    press('Build this ticket')
    await waitFor(() => expect(api.post).toHaveBeenCalledWith(BUILD, { app_id: 'app-1', ticket_id: 42 }))
  })

  it('says what is missing when a ticket cannot be built yet, instead of a button that does nothing', async () => {
    show(<PdlcBuildPage status={STATUS_ON} />, [PORTAL, TRACKER])
    api.request.mockResolvedValue({ tasks: [TICKET] })
    const part = (await screen.findByText('Or pick a ticket you already have')).closest('details') as HTMLDetailsElement
    part.open = true
    fireEvent(part, new Event('toggle'))
    const ticket = await screen.findByRole('radio', { name: /Delivery day/ })
    const alert = () => within(part).getByRole('alert').textContent
    press('Build this ticket')
    expect(alert()).toBe('Pick a ticket first.')
    fireEvent.click(ticket)
    expect(within(part).queryByRole('alert')).toBeNull()
    press('Build this ticket')
    expect(alert()).toBe('Pick an app first.')
    fireEvent.click(screen.getByRole('radio', { name: 'Order Tracker' }))
    press('Build this ticket')
    expect(alert()).toBe('Someone has to say how Order Tracker is tested first.')
    expect(api.post).not.toHaveBeenCalled()
  })

  it.each([
    ['Add a field. Then test it.', 'Add a field.'],
    ['One line\nand more', 'One line'],
    [`${'word '.repeat(40)}`, `${'word '.repeat(19).trim()}…`],
  ])('titles a ticket by its first sentence, cut at a word', (from, title) => {
    expect(titleOf(from)).toBe(title)
  })
})

describe.each([
  ['checking', <PdlcCheckPage key="check" status={STATUS_ON} />],
  ['building', <PdlcBuildPage key="build" status={STATUS_ON} />],
])('%s', (_name, page) => {
  it('asks for an app first when there is none', async () => {
    show(page, [])
    expect(await screen.findByRole('link', { name: 'Connect an app' })).toHaveAttribute('href', '/pdlc/connect')
  })

  it('says so when the apps could not be loaded', async () => {
    show(page, [], { [APPS]: down })
    expect(await screen.findByRole('button', { name: 'Try again' })).toBeTruthy()
    expect(screen.queryByText(/There is no app yet/)).toBeNull()
  })

  it('offers someone who may only look nothing to press, and says why', async () => {
    member.role = 'viewer'
    show(page)
    expect(screen.getByTestId('read-only-line')).toBeTruthy()
    expect(screen.queryByRole('button')).toBeNull()
    expect(api.get).not.toHaveBeenCalled()
  })
})

it.each([
  ['Check a change', <PdlcCheckPage key="check" status={{ ...STATUS_ON, sandboxes_enabled: false }} />],
  ['Build something new', <PdlcBuildPage key="build" status={{ ...STATUS_ON, sandboxes_enabled: false }} />],
])('%s offers nothing while checks are switched off, and says why: no ticket is made for nothing', async (title, page) => {
  show(page)
  expect(screen.getByRole('heading', { level: 1, name: title })).toBeTruthy()
  expect(screen.getByText(/^Checks are switched off on this installation/)).toBeTruthy()
  await new Promise((resolve) => setTimeout(resolve, 20))
  expect(screen.queryByRole('button')).toBeNull()
  expect(screen.queryByRole('textbox')).toBeNull()
})
