/**
 * PRD-293 US-407 — a field the type list marks as a password in any of its ways is a secret everywhere in
 * Settings → Credentials. The type list marks one in three ways: `type: 'password'`, `format: 'password'` (a type
 * stored as a JSON schema) and `typeOptions.password`. For each way:
 * - an opened credential never puts the stored value in an input, the page or the query cache;
 * - the field is in the Secrets card and is saved on its own, with the stored values kept for the other fields;
 * - the add form's box for it is masked.
 * Every value here is plainly fake.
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

import type { Credential, CredentialFieldDefinition, CredentialType } from '@/lib/api/credentials'
import { isSecretField, plainValues } from '../credential-model'
import { CredentialStoreSection } from '../credential-store-section'

const STORED_VALUE = 'fake-stored-value-not-a-key'
const HOST = { displayName: 'Host', name: 'host', type: 'string', required: true } as CredentialFieldDefinition

/** The three ways the type list marks a field as a password, each on a field typed `string` where it can be. */
const MARKS: readonly (readonly [string, CredentialFieldDefinition])[] = [
  ['type: password', { displayName: 'Token', name: 'token', type: 'password', required: true }],
  ['format: password', { displayName: 'Token', name: 'token', type: 'string', required: true, format: 'password' } as CredentialFieldDefinition],
  ['typeOptions.password', { displayName: 'Token', name: 'token', type: 'string', required: true, typeOptions: { password: true } }],
]

function typeWith(secret: CredentialFieldDefinition): CredentialType {
  return {
    id: 7, name: 'exampleApi', display_name: 'Example API', category: 'api', icon: null, logo: null, description: null,
    schema_definition: [HOST, secret], test_endpoint: null, documentation_url: null, is_system: true, is_active: true,
    created_at: '2026-09-01T00:00:00Z', updated_at: '2026-09-01T00:00:00Z',
  }
}

function row(): Credential {
  return {
    id: 1, name: 'Example', credential_type_id: 7, credential_type_name: 'exampleApi', credential_type_display_name: 'Example API',
    environment: 'production', description: null, tags: [], is_active: true, expires_at: null, last_tested: null, test_status: null,
    test_message: null, created_by: 'u-1', created_at: '2026-09-03T10:00:00Z', updated_at: '2026-09-03T10:00:00Z',
    has_credentials: true, field_names: ['host', 'token'],
  }
}

function serve(type: CredentialType) {
  api.list.mockResolvedValue({ items: [row()], total: 1, skip: 0, limit: 100, pages: 1, current_page: 1 })
  api.types.mockResolvedValue([type])
  api.type.mockResolvedValue(type)
  api.get.mockResolvedValue({ ...row(), credential_data: { host: 'db.example', token: STORED_VALUE } })
  api.update.mockResolvedValue(row())
}

function renderSection(open: string) {
  nav.search = `open=${open}`
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  render(<QueryClientProvider client={client}><CredentialStoreSection isOperator={false} readOnly={false} /></QueryClientProvider>)
  return client
}

beforeEach(() => {
  Object.values(api).forEach((fn) => fn.mockReset())
  nav.search = ''
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe.each(MARKS)('a field marked %s', (_mark, secret) => {
  it('is a secret, and its value is dropped from the plain values', () => {
    expect(isSecretField(secret)).toBe(true)
    expect(plainValues([HOST, secret], { host: 'db.example', token: STORED_VALUE })).toEqual({ host: 'db.example' })
  })

  it('never puts the stored value in an input, the page or the query cache', async () => {
    serve(typeWith(secret))
    const client = renderSection('1')

    const card = within(await screen.findByTestId('credential-secret-token'))
    expect(card.getByTestId('secret-state')).toHaveTextContent('Set')
    expect(screen.getByLabelText(/^Host/)).toHaveValue('db.example')
    expect(screen.queryByTestId('credential-field-token')).not.toBeInTheDocument()
    const drawn = Array.from(document.querySelectorAll('input, textarea')).map((el) => (el as HTMLInputElement).value)
    expect(drawn).not.toContain(STORED_VALUE)
    expect(document.body.innerHTML).not.toContain(STORED_VALUE)
    const cached = client.getQueryCache().getAll().map((query) => JSON.stringify(query.state.data ?? null))
    expect(cached.join('\n')).not.toContain(STORED_VALUE)
  })

  it('is saved on its own, keeping the stored values of the other fields', async () => {
    serve(typeWith(secret))
    renderSection('1')
    const card = within(await screen.findByTestId('credential-secret-token'))

    fireEvent.click(card.getByRole('button', { name: 'Replace' }))
    fireEvent.change(card.getByPlaceholderText('Paste the new value'), { target: { value: 'fake-new-value' } })
    await act(async () => { fireEvent.click(card.getByRole('button', { name: 'Save key' })) })

    await waitFor(() => expect(api.update).toHaveBeenCalledTimes(1))
    expect(api.update).toHaveBeenCalledWith(1, { credential_data: { token: 'fake-new-value' } })
  })

  it('has a masked box in the add form', async () => {
    serve(typeWith(secret))
    renderSection('new')
    const form = within(await screen.findByTestId('credential-add'))

    fireEvent.change(form.getByLabelText(/^Type/), { target: { value: '7' } })
    const input = form.getByTestId('credential-field-token').querySelector('input')
    expect(input).not.toBeNull()
    expect(input).toHaveAttribute('type', 'password')
    expect(input).toHaveValue('')
  })
})
