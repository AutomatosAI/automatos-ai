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
import { LIST_PAGE_SIZE } from '@/components/shared/fold/show-more'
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

  it('an emptied number is no 0: a required one is refused, an optional one goes back to its default', async () => {
    const withNumbers: CredentialType = {
      ...TYPE,
      schema_definition: [
        ...TYPE.schema_definition,
        { displayName: 'Port', name: 'port', type: 'number', required: true, default: 5432 },
        { displayName: 'Database number', name: 'database', type: 'number', default: 0 },
      ],
    }
    serve([row()])
    api.type.mockResolvedValue(withNumbers)
    api.get.mockResolvedValue({ ...row(), credential_data: { host: 'db.example', port: 6000, database: 4, password: STORED_VALUE } })
    renderSection({ open: '1' })
    const port = await screen.findByLabelText(/^Port/)
    fireEvent.change(port, { target: { value: '' } })
    fireEvent.change(screen.getByLabelText('Database number'), { target: { value: '' } })
    expect(port).toHaveValue(null)

    const bar = screen.getByTestId(SECTION_SAVE_BAR_TEST_ID)
    await act(async () => { fireEvent.click(within(bar).getByRole('button', { name: 'Save' })) })
    expect(await within(bar).findByRole('alert')).toHaveTextContent('Fill in the required fields: Port.')
    expect(api.update).not.toHaveBeenCalled()

    fireEvent.change(port, { target: { value: '6001' } })
    await act(async () => { fireEvent.click(within(bar).getByRole('button', { name: 'Save' })) })
    await waitFor(() => expect(api.update).toHaveBeenCalledWith(1, { credential_data: { port: 6001, database: 0 } }))
  })

  describe('an emptied number with no default', () => {
    const LIMIT = { displayName: 'Max connections', name: 'maxConnections', type: 'number' } as const

    async function emptyTheLimit(stored: Record<string, unknown>) {
      serve([row()])
      api.type.mockResolvedValue({ ...TYPE, schema_definition: [...TYPE.schema_definition, LIMIT] })
      api.get.mockResolvedValue({ ...row(), ...stored })
      renderSection({ open: '1' })
      fireEvent.change(await screen.findByLabelText('Max connections'), { target: { value: '' } })
      const bar = within(screen.getByTestId(SECTION_SAVE_BAR_TEST_ID))
      const save = () => act(async () => { fireEvent.click(bar.getByRole('button', { name: 'Save' })) })
      await save()
      return { bar, save }
    }

    it('is refused by name before anything is sent, and a number saves it with the other edits', async () => {
      const { bar, save } = await emptyTheLimit({ credential_data: { host: 'db.example', maxConnections: 20, password: STORED_VALUE } })
      expect(await bar.findByRole('alert')).toHaveTextContent('These fields cannot be saved empty: Max connections.')
      expect(api.update).not.toHaveBeenCalled()

      fireEvent.change(screen.getByLabelText('Max connections'), { target: { value: '10' } })
      fireEvent.change(screen.getByLabelText(/^Host/), { target: { value: 'db2.example' } })
      await save()
      await waitFor(() => expect(api.update).toHaveBeenCalledWith(1, { credential_data: { maxConnections: 10, host: 'db2.example' } }))
    })

    it('is saved empty where the values sit beside an external secret', async () => {
      const source = { secret_name: 'prod-db' }
      await emptyTheLimit({
        source_kind: 'azure_key_vault', external_source_config: source, secrets_set: ['password'],
        plain_fields: { host: 'db.example', maxConnections: '20' },
      })
      await waitFor(() => expect(api.update).toHaveBeenCalledWith(1, {
        external_source_config: { ...source, plain_fields: { host: 'db.example', maxConnections: null } },
      }))
    })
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
          message: 'This credential is used by a telemetry datasource. Deleting it detaches that datasource and blanks only the dashboard tiles that use it.',
          used_by: [{ kind: 'telemetry_datasource', id: 'ds-1', name: 'Prod Prom (prometheus)', href: '/tools#telemetry-datasources' }],
        },
      },
    })
    api.del.mockRejectedValueOnce(conflictErr)
    await act(async () => { fireEvent.click(box.getByRole('button', { name: 'Delete credential' })) })

    expect(await box.findByText(/It is used by Prod Prom/)).toBeInTheDocument()
    expect(box.getAllByText(/blanks only the dashboard tiles that use it/).length).toBeGreaterThanOrEqual(1)
    expect(box.queryByText(/\?force=true/)).not.toBeInTheDocument()
    expect(box.getByRole('button', { name: 'Detach and delete' })).toBeEnabled()

    api.del.mockResolvedValueOnce(undefined)
    await act(async () => { fireEvent.click(box.getByRole('button', { name: 'Detach and delete' })) })
    await waitFor(() => expect(api.del).toHaveBeenCalledWith(1, { force: true }))
  })

  it('Delete of database credential lists all six NL2SQL losses and never shows ?force=true', async () => {
    serve([row({ used_by: [{ kind: 'database_knowledge', id: 'db-1', name: 'Orders DB', href: '/documents/database' }] })])
    renderSection()
    fireEvent.click(await screen.findByRole('button', { name: 'Delete Prod DB' }))

    const box = within(await screen.findByTestId('confirm-with-tick'))
    const text = box.getByText(/Permanently deletes the database source/)
    for (const loss of ['metrics', 'dimensions', 'saved query templates', 'training examples', 'benchmark results', 'query history']) {
      expect(text.textContent).toContain(loss)
    }
    expect(screen.queryByText(/\?force=true/)).not.toBeInTheDocument()
  })

  it('Test says its result in words, and not_tested never says Test failed', async () => {
    serve([row()])
    api.test.mockResolvedValueOnce({ success: false, status: 'failed', message: 'Connection refused', tested_at: '2026-12-05T09:00:00Z' })
    renderSection()
    const item = within(await screen.findByTestId('credential-1'))

    await act(async () => { fireEvent.click(item.getByRole('button', { name: 'Test' })) })
    expect(await item.findByTestId('credential-test-result')).toHaveTextContent('Test failed: Connection refused')
    expect(api.test).toHaveBeenCalledWith(1)

    api.test.mockResolvedValueOnce({
      success: false,
      status: 'not_tested',
      message: 'Not tested: there is no test for this type',
      tested_at: '2026-12-05T09:01:00Z',
    })
    await act(async () => { fireEvent.click(item.getByRole('button', { name: 'Test' })) })
    expect(await item.findByTestId('credential-test-result')).toHaveTextContent('Not tested: there is no test for this type')
    expect(item.getByTestId('credential-test-result')).not.toHaveTextContent('Test failed')

    api.test.mockResolvedValueOnce({
      success: true,
      status: 'not_tested',
      message: 'Read from the vault; sign-in not tested',
      details: { vault_read: true, sign_in_tested: false, test_at_href: '/tools#telemetry-datasources' },
      tested_at: '2026-12-05T09:02:00Z',
    })
    await act(async () => { fireEvent.click(item.getByRole('button', { name: 'Test' })) })
    expect(await item.findByTestId('credential-test-result')).toHaveTextContent('Read from the vault; sign-in not tested')
    expect(item.getByRole('link', { name: /Test the datasource on Tools/i })).toHaveAttribute('href', '/tools#telemetry-datasources')

    api.test.mockResolvedValueOnce({
      success: false,
      status: 'expired',
      message: 'OAuth refresh rejected (invalid_grant); reconnect required.',
      tested_at: '2026-12-05T09:03:00Z',
    })
    await act(async () => { fireEvent.click(item.getByRole('button', { name: 'Test' })) })
    expect(await item.findByTestId('credential-test-result')).toHaveTextContent('Expired: OAuth refresh rejected')
    expect(item.getByTestId('credential-test-result')).not.toHaveTextContent('Test failed')
  })

  it('shows Expired when test_status is expired without expires_at, and formats SSH advisory cleanly on delete', async () => {
    serve([row({
      expires_at: null,
      test_status: 'expired',
      used_by: [{ kind: 'ssh_tool', id: 'ssh_credentials', name: 'Agents may use this', href: null }],
    })])
    renderSection()
    const item = within(await screen.findByTestId('credential-1'))
    expect(item.getByText('Expired')).toBeInTheDocument()

    fireEvent.click(item.getByRole('button', { name: 'Delete Prod DB' }))
    const box = within(await screen.findByTestId('confirm-with-tick'))
    expect(box.getByText('Agents may use this credential with the SSH tool, which will stop working.')).toBeInTheDocument()
    expect(box.queryByText(/It is used by Agents may use this/)).not.toBeInTheDocument()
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
