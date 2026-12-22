/**
 * PRD-293 US-407 (second half), D17 — Settings → Credentials on the section frame:
 * - the list from the read: name, type, when set, state in words, Test and Delete; the empty list with
 *   "Add a credential"; a failed read shows the failed card with Retry and no list;
 * - a secret value is never drawn, never prefilled; an empty one is never sent; one is saved alone, with the
 *   stored values kept for the other fields;
 * - the non-secret fields are saved with the section's Save, sending only what changed, and leaving asks;
 * - Delete asks first, with a tick, and names what uses the credential; Test says its result in words;
 * - the audit log link is in the side column.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  list: vi.fn(), types: vi.fn(), get: vi.fn(), type: vi.fn(), update: vi.fn(), del: vi.fn(), test: vi.fn(), create: vi.fn(),
}))
const nav = vi.hoisted(() => ({ search: '', replace: vi.fn(), push: vi.fn() }))

vi.mock('@/lib/api/credentials', () => ({
  listCredentials: api.list, listCredentialTypes: api.types, getCredential: api.get, getCredentialType: api.type,
  updateCredential: api.update, deleteCredential: api.del, testCredential: api.test, createCredential: api.create,
}))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
// The page's changes go through useStepUp (`useCredentialRequests`); credential-step-up.test.tsx proves the prompt.
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('@/hooks/use-workspace', () => ({ useWorkspace: () => ({ workspaceId: 'ws-a', loading: false, error: null }) }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: nav.push, replace: nav.replace }),
  usePathname: () => '/settings/credentials',
  useSearchParams: () => new URLSearchParams(nav.search),
}))
vi.mock('next/link', () => ({
  default: ({ href, children, ...rest }: { href: string; children: ReactNode; className?: string }) => (
    <a href={href} {...rest}>{children}</a>
  ),
}))

import { SECTION_LEAVE_DIALOG_TEST_ID, SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import { LIST_PAGE_SIZE } from '@/components/settings/parts/show-more'
import type { Credential, CredentialType } from '@/lib/api/credentials'
import { saveSecret } from '../credential-commands'
import { CredentialStoreHeadAction } from '../credential-store-head-action'
import { CredentialStoreSection } from '../credential-store-section'

const STORED_VALUE = 'value-kept-on-server'

const TYPE: CredentialType = {
  id: 7, name: 'postgres', display_name: 'PostgreSQL', category: 'database', icon: null, logo: null, description: null,
  schema_definition: [
    { displayName: 'Host', name: 'host', type: 'string', required: true },
    { displayName: 'Password', name: 'password', type: 'password', required: true },
  ],
  test_endpoint: null, documentation_url: null, is_system: true, is_active: true, created_at: '2026-09-01T00:00:00Z', updated_at: '2026-09-01T00:00:00Z',
}

function row(extra: Partial<Credential> & { used_by?: { name: string }[] } = {}): Credential {
  return {
    id: 1, name: 'Prod DB', credential_type_id: 7, credential_type_name: 'postgres', credential_type_display_name: 'PostgreSQL',
    environment: 'production', description: 'Primary database', tags: ['core'], is_active: true, expires_at: null,
    last_tested: '2026-12-01T10:00:00Z', test_status: 'passed', test_message: 'Connected', created_by: 'u-1',
    created_at: '2026-09-03T10:00:00Z', updated_at: '2026-09-03T10:00:00Z', has_credentials: true, field_names: ['host', 'password'], ...extra,
  }
}

function serve(rows: unknown) {
  if (rows instanceof Error) api.list.mockRejectedValue(rows)
  else api.list.mockResolvedValue({ items: rows, total: (rows as unknown[]).length, skip: 0, limit: 100, pages: 1, current_page: 1 })
  api.types.mockResolvedValue([TYPE])
  api.type.mockResolvedValue(TYPE)
  api.get.mockResolvedValue({ ...row(), credential_data: { host: 'db.example', password: STORED_VALUE } })
  api.update.mockResolvedValue(row())
}

function renderSection({ open = '', readOnly = false, extra }: { open?: string; readOnly?: boolean; extra?: ReactNode } = {}) {
  nav.search = open ? `open=${encodeURIComponent(open)}` : ''
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <div data-testid="head-action"><CredentialStoreHeadAction isOperator={false} readOnly={readOnly} /></div>
      <CredentialStoreSection isOperator={false} readOnly={readOnly} />
      {extra}
    </QueryClientProvider>,
  )
}

beforeEach(() => {
  Object.values(api).forEach((fn) => fn.mockReset())
  Object.values(nav).forEach((value) => typeof value === 'function' && (value as ReturnType<typeof vi.fn>).mockReset())
  nav.search = ''
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('the list', () => {
  it('draws each stored credential with its type, when it was set, its state in words, Test and Delete', async () => {
    serve([row(), row({ id: 2, name: 'Staging DB', environment: 'staging', test_status: null, last_tested: null })])
    renderSection()

    const first = within(await screen.findByTestId('credential-1'))
    expect(first.getByRole('link', { name: 'Prod DB' })).toHaveAttribute('href', '/settings/credentials?open=1')
    expect(first.getByTestId('credential-line')).toHaveTextContent('PostgreSQL · production · Set 3 September 2026')
    expect(first.getByTestId('credential-state')).toHaveTextContent('Test passed')
    expect(first.getByRole('button', { name: 'Test' })).toBeInTheDocument()
    expect(first.getByRole('button', { name: 'Delete Prod DB' })).toBeInTheDocument()
    expect(within(screen.getByTestId('credential-2')).getByTestId('credential-state')).toHaveTextContent('Not tested')
    expect(screen.getByTestId('credentials-facts')).toHaveTextContent('2 credentials stored')
    expect(screen.getByTestId('credentials-add-action')).toHaveAttribute('href', '/settings/credentials?open=new')
  })

  it('draws the description, the tags and the day of the last test where a credential has them', async () => {
    serve([row({ tags: ['core', 'billing'] }), row({ id: 2, name: 'Bare', description: null, tags: [], test_status: null, last_tested: null })])
    renderSection()

    const first = within(await screen.findByTestId('credential-1'))
    expect(first.getByTestId('credential-description')).toHaveTextContent('Primary database')
    expect(first.getByTestId('credential-tags')).toHaveTextContent('corebilling')
    expect(first.getByTestId('credential-last-test')).toHaveTextContent('1 December 2026')
    const bare = within(screen.getByTestId('credential-2'))
    expect(bare.queryByTestId('credential-description')).not.toBeInTheDocument()
    expect(bare.queryByTestId('credential-tags')).not.toBeInTheDocument()
    expect(bare.queryByTestId('credential-last-test')).not.toBeInTheDocument()
  })

  it('says nothing is stored on an empty workspace and offers "Add a credential"', async () => {
    serve([])
    renderSection()

    const empty = await screen.findByTestId('credentials-empty')
    expect(within(empty).getByText('No credentials are stored yet.')).toBeInTheDocument()
    expect(within(empty).getByRole('link', { name: 'Add a credential' })).toHaveAttribute('href', '/settings/credentials?open=new')
  })

  it('the search narrows the list by name', async () => {
    serve([row(), row({ id: 2, name: 'Staging DB' })])
    renderSection()
    await screen.findByTestId('credential-1')
    fireEvent.change(screen.getByLabelText('Search credentials'), { target: { value: 'stag' } })
    expect(screen.queryByTestId('credential-1')).not.toBeInTheDocument()
    expect(screen.getByTestId('credential-2')).toBeInTheDocument()
  })

  it('a long list shows its first rows, then Show more; the search goes through every credential (PRD-315 1.16)', async () => {
    const total = LIST_PAGE_SIZE + 3
    serve(Array.from({ length: total }, (_, index) => row({ id: index + 1, name: `DB ${index + 1} end` })))
    renderSection()
    await screen.findByTestId('credential-1')
    expect(screen.queryByTestId(`credential-${total}`)).not.toBeInTheDocument()
    expect(screen.getByTestId('credentials-more')).toHaveTextContent(`${LIST_PAGE_SIZE} of ${total} shown`)
    expect(screen.getByTestId('credentials-facts')).toHaveTextContent(`${total} credentials stored`)

    fireEvent.change(screen.getByLabelText('Search credentials'), { target: { value: `DB ${total} end` } })
    expect(screen.getByTestId(`credential-${total}`)).toBeInTheDocument()
    expect(screen.queryByTestId('credentials-more')).not.toBeInTheDocument()

    fireEvent.change(screen.getByLabelText('Search credentials'), { target: { value: '' } })
    fireEvent.click(screen.getByRole('button', { name: 'Show more' }))
    expect(screen.getByTestId(`credential-${total}`)).toBeInTheDocument()
    expect(screen.queryByTestId('credentials-more')).not.toBeInTheDocument()
  })

  it('has the audit log link in the side column', async () => {
    serve([row()])
    renderSection()
    const link = await screen.findByTestId('settings-audit-log-link')
    expect(within(screen.getByTestId('credential-audit')).getByTestId('settings-audit-log-link')).toBe(link)
    expect(within(link).getByRole('link', { name: 'Open the audit log' })).toBeInTheDocument()
  })
})

describe('a failed read', () => {
  it('shows the failed card, never an empty list, and Retry reads again', async () => {
    serve(new Error('Internal server error'))
    renderSection()

    const failed = await screen.findByTestId('load-failed-card')
    expect(screen.queryByTestId('credentials-list')).not.toBeInTheDocument()
    expect(screen.queryByTestId('credentials-empty')).not.toBeInTheDocument()

    serve([row()])
    fireEvent.click(within(failed).getByRole('button', { name: 'Retry' }))
    expect(await screen.findByTestId('credential-1')).toBeInTheDocument()
  })
})

describe('a credential opened in place', () => {
  it('draws a secret as Set and never draws its value', async () => {
    serve([row()])
    renderSection({ open: '1' })

    const secret = within(await screen.findByTestId('credential-secret-password'))
    expect(secret.getByTestId('secret-state')).toHaveTextContent('Set')
    expect(screen.getByLabelText(/^Host/)).toHaveValue('db.example')
    expect(screen.queryByText(STORED_VALUE)).not.toBeInTheDocument()
    const drawn = Array.from(document.querySelectorAll('input, textarea')).map((el) => (el as HTMLInputElement).value)
    expect(drawn).not.toContain(STORED_VALUE)
    expect(document.body.innerHTML).not.toContain(STORED_VALUE)
  })

  it('never sends an empty secret', async () => {
    serve([row()])
    renderSection({ open: '1' })
    const secret = within(await screen.findByTestId('credential-secret-password'))

    fireEvent.click(secret.getByRole('button', { name: 'Replace' }))
    expect(secret.getByRole('button', { name: 'Save key' })).toBeDisabled()
    fireEvent.change(secret.getByPlaceholderText('Paste the new value'), { target: { value: '   ' } })
    expect(secret.getByRole('button', { name: 'Save key' })).toBeDisabled()
    expect(api.update).not.toHaveBeenCalled()
    await expect(saveSecret(api.update, 1, 'password', '  ')).rejects.toThrow('An empty value is never saved')
    expect(api.update).not.toHaveBeenCalled()
  })

  it('saves a secret on its own, keeping the stored values of the other fields', async () => {
    serve([row()])
    renderSection({ open: '1' })
    const secret = within(await screen.findByTestId('credential-secret-password'))

    fireEvent.click(secret.getByRole('button', { name: 'Replace' }))
    fireEvent.change(secret.getByPlaceholderText('Paste the new value'), { target: { value: 'fresh-value-1' } })
    await act(async () => { fireEvent.click(secret.getByRole('button', { name: 'Save key' })) })

    await waitFor(() => expect(api.update).toHaveBeenCalledTimes(1))
    expect(api.update).toHaveBeenCalledWith(1, { credential_data: { password: 'fresh-value-1' } })
    expect(screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)).not.toBeInTheDocument()
  })

  it('saves the non-secret fields with the section Save, sending only what changed', async () => {
    serve([row()])
    renderSection({ open: '1' })
    fireEvent.change(await screen.findByLabelText('Name'), { target: { value: 'Prod DB 2' } })

    const bar = screen.getByTestId(SECTION_SAVE_BAR_TEST_ID)
    await act(async () => { fireEvent.click(within(bar).getByRole('button', { name: 'Save' })) })

    await waitFor(() => expect(api.update).toHaveBeenCalledTimes(1))
    expect(api.update).toHaveBeenCalledWith(1, { name: 'Prod DB 2' })
  })

  it('refuses a Save that leaves a required field empty, naming the field, and sends nothing', async () => {
    serve([row()])
    renderSection({ open: '1' })
    fireEvent.change(await screen.findByLabelText(/^Host/), { target: { value: '   ' } })

    const bar = screen.getByTestId(SECTION_SAVE_BAR_TEST_ID)
    await act(async () => { fireEvent.click(within(bar).getByRole('button', { name: 'Save' })) })

    expect(await within(bar).findByRole('alert')).toHaveTextContent('Fill in the required fields: Host.')
    expect(api.get).toHaveBeenCalledTimes(1)
    expect(api.update).not.toHaveBeenCalled()
    expect(screen.getByLabelText(/^Host/)).toHaveValue('   ')
  })

  it('asks before leaving the section with an unsaved non-secret change', async () => {
    serve([row()])
    renderSection({ open: '1', extra: <a href="/settings/profile">Profile</a> })
    fireEvent.change(await screen.findByLabelText('Name'), { target: { value: 'Prod DB 2' } })

    fireEvent.click(screen.getByText('Profile'))
    expect(screen.getByTestId(SECTION_LEAVE_DIALOG_TEST_ID)).toBeInTheDocument()
    expect(screen.getByText('Credentials has unsaved changes on Details. Save them before you leave?')).toBeInTheDocument()
  })

  it('shows the audit log link beside an opened credential', async () => {
    serve([row()])
    renderSection({ open: '1' })
    expect(within(await screen.findByTestId('credential-audit')).getByTestId('settings-audit-log-link')).toBeInTheDocument()
  })
})

describe('Delete and Test', () => {
  it('Delete asks first, names what uses the credential, and deletes only after the tick', async () => {
    serve([row({ used_by: [{ name: 'Billing Playbook' }] } as Partial<Credential>)])
    renderSection()
    fireEvent.click(await screen.findByRole('button', { name: 'Delete Prod DB' }))

    const box = within(await screen.findByTestId('confirm-with-tick'))
    expect(api.del).not.toHaveBeenCalled()
    expect(box.getByText('It is used by Billing Playbook, which will stop working.')).toBeInTheDocument()
    expect(box.getByRole('button', { name: 'Delete credential' })).toBeDisabled()

    fireEvent.click(box.getByRole('checkbox'))
    api.del.mockResolvedValue(undefined)
    await act(async () => { fireEvent.click(box.getByRole('button', { name: 'Delete credential' })) })
    await waitFor(() => expect(api.del).toHaveBeenCalledWith(1))
  })

  it('Delete surfaces 409 used_by conflict and confirms force=true detach on second submit', async () => {
    serve([row()])
    renderSection()
    fireEvent.click(await screen.findByRole('button', { name: 'Delete Prod DB' }))

    const box = within(await screen.findByTestId('confirm-with-tick'))
    fireEvent.click(box.getByRole('checkbox'))

    const conflictErr = Object.assign(new Error('Conflict'), {
      status: 409,
      body: {
        detail: {
          message: 'Credential is currently referenced by active resources. Pass ?force=true to detach and delete.',
          used_by: [{ kind: 'telemetry_datasource', id: 'ds-1', name: 'Prod Prom (prometheus)', href: '/tools#telemetry-datasources' }],
        },
      },
    })
    api.del.mockRejectedValueOnce(conflictErr)
    await act(async () => { fireEvent.click(box.getByRole('button', { name: 'Delete credential' })) })

    expect(await box.findByText(/It is used by Prod Prom/)).toBeInTheDocument()
    expect(box.getByRole('button', { name: 'Detach and delete' })).toBeEnabled()

    api.del.mockResolvedValueOnce(undefined)
    await act(async () => { fireEvent.click(box.getByRole('button', { name: 'Detach and delete' })) })
    await waitFor(() => expect(api.del).toHaveBeenCalledWith(1, { force: true }))
  })

  it('Test says its result in words', async () => {
    serve([row()])
    api.test.mockResolvedValue({ success: false, message: 'Connection refused', tested_at: '2026-12-05T09:00:00Z' })
    renderSection()
    const item = within(await screen.findByTestId('credential-1'))

    await act(async () => { fireEvent.click(item.getByRole('button', { name: 'Test' })) })
    expect(await item.findByTestId('credential-test-result')).toHaveTextContent('Test failed: Connection refused')
    expect(api.test).toHaveBeenCalledWith(1)
  })
})

describe('a credential opened in place, typing while a save is out', () => {
  it('keeps what was typed during the save, unsaved, and clears only what was sent', async () => {
    serve([row()])
    let finish: () => void = () => undefined
    api.update.mockReturnValue(new Promise((resolve) => { finish = () => resolve(row({ name: 'Prod DB 2' })) }))
    renderSection({ open: '1' })
    fireEvent.change(await screen.findByLabelText('Name'), { target: { value: 'Prod DB 2' } })
    await act(async () => { fireEvent.click(within(screen.getByTestId(SECTION_SAVE_BAR_TEST_ID)).getByRole('button', { name: 'Save' })) })
    fireEvent.change(screen.getByLabelText('Name'), { target: { value: 'Prod DB 3' } })
    await act(async () => { finish() })
    expect(api.update).toHaveBeenCalledWith(1, { name: 'Prod DB 2' })
    await waitFor(() => expect(screen.getByLabelText('Name')).toHaveValue('Prod DB 3'))
    expect(screen.getByTestId(SECTION_SAVE_BAR_TEST_ID)).toBeInTheDocument()
  })
})
