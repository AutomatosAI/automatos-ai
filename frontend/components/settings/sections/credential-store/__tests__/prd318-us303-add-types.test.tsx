/**
 * PRD-318 US-303 (D3) — Settings -> Credentials Add list:
 *  - Groups offered credential types by use (<optgroup>) and hides unused types (offer_in_add: false).
 *  - Shows a link to Settings -> Models when model keys are not offered in this workspace.
 *  - Typing Slack, Stripe, Telegram, or OpenAI points to Tools & Integrations, Channels, or Models.
 *  - Saved credentials of hidden types (e.g. stripeApi) still render, open, edit, and delete cleanly.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  list: vi.fn(),
  types: vi.fn(),
  get: vi.fn(),
  type: vi.fn(),
  update: vi.fn(),
  del: vi.fn(),
  test: vi.fn(),
  create: vi.fn(),
}))
const nav = vi.hoisted(() => ({ search: '', replace: vi.fn(), push: vi.fn() }))
const apiClientMock = vi.hoisted(() => ({ get: vi.fn(), requestBlob: vi.fn() }))
const workspace = vi.hoisted(() => ({ workspaceId: 'ws-a' as string | null, loading: false, error: null as string | null }))

vi.mock('@/lib/api/credentials', () => ({
  listCredentials: api.list,
  listCredentialTypes: api.types,
  getCredential: api.get,
  getCredentialType: api.type,
  updateCredential: api.update,
  deleteCredential: api.del,
  testCredential: api.test,
  createCredential: api.create,
}))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('@/lib/api-client', () => ({ apiClient: apiClientMock }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('@/hooks/use-workspace', () => ({ useWorkspace: () => workspace }))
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

import type { Credential, CredentialType } from '@/lib/api/credentials'
import { CredentialStoreSection } from '../credential-store-section'

function makeType(overrides: Partial<CredentialType>): CredentialType {
  return {
    id: 1,
    name: 'postgres_credentials',
    display_name: 'PostgreSQL',
    category: 'database',
    icon: null,
    logo: null,
    description: null,
    schema_definition: [{ displayName: 'Host', name: 'host', type: 'string', required: true }],
    test_endpoint: null,
    documentation_url: null,
    is_system: true,
    is_active: true,
    created_at: '2026-12-23T00:00:00Z',
    updated_at: '2026-12-23T00:00:00Z',
    use_group: 'databases',
    use_group_label: 'Databases',
    offer_in_add: true,
    ...overrides,
  }
}

const PG = makeType({ id: 1, name: 'postgres_credentials', display_name: 'PostgreSQL', use_group: 'databases', use_group_label: 'Databases', offer_in_add: true })
const GEN = makeType({ id: 2, name: 'generic_api', display_name: 'Generic API', use_group: 'connectors', use_group_label: 'Custom connectors', offer_in_add: true })
const SSH = makeType({ id: 3, name: 'sshPassword', display_name: 'SSH Password', use_group: 'ssh', use_group_label: 'SSH', offer_in_add: true })
const STRIPE_HIDDEN = makeType({ id: 4, name: 'stripeApi', display_name: 'Stripe', use_group: null, use_group_label: null, offer_in_add: false })
const OPENAI_HIDDEN = makeType({ id: 5, name: 'openai_api', display_name: 'OpenAI', use_group: null, use_group_label: null, offer_in_add: false })
const OPENAI_OFFERED = makeType({ id: 5, name: 'openai_api', display_name: 'OpenAI', use_group: 'models', use_group_label: 'AI models (install keys)', offer_in_add: true })

function renderSection(open: string) {
  nav.search = open ? `open=${encodeURIComponent(open)}` : ''
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <CredentialStoreSection isOperator={false} readOnly={false} />
    </QueryClientProvider>,
  )
}

beforeEach(() => {
  Object.values(api).forEach((fn) => fn.mockReset())
  nav.search = ''
  workspace.workspaceId = 'ws-a'
  workspace.loading = false
  workspace.error = null
  api.list.mockResolvedValue({ items: [], total: 0 })
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('PRD-318 US-303 Add credential grouped list and pointers', () => {
  it('groups addable types by use, hides unused types, and shows the Settings -> Models pointer on non-install workspaces', async () => {
    api.types.mockResolvedValue([PG, GEN, SSH, STRIPE_HIDDEN, OPENAI_HIDDEN])
    renderSection('new')

    const form = await screen.findByTestId('credential-add-form')
    const select = within(form).getByRole('combobox', { name: /Type/i }) as HTMLSelectElement
    const groups = Array.from(select.querySelectorAll('optgroup')).map((g) => g.label)
    expect(groups).toEqual(['Custom connectors', 'Databases', 'SSH'])

    const optionLabels = Array.from(select.options).map((o) => o.textContent)
    expect(optionLabels).toContain('Generic API')
    expect(optionLabels).toContain('PostgreSQL')
    expect(optionLabels).toContain('SSH Password')
    expect(optionLabels).not.toContain('Stripe')
    expect(optionLabels).not.toContain('OpenAI')

    const modelsHint = screen.getByTestId('credential-models-hint')
    expect(within(modelsHint).getByRole('link', { name: 'Settings → Models' })).toHaveAttribute('href', '/settings/models')
  })

  it('offers model types and omits the Settings -> Models redirect line when the server marks models as addable', async () => {
    api.types.mockResolvedValue([PG, OPENAI_OFFERED, STRIPE_HIDDEN])
    renderSection('new')

    const form = await screen.findByTestId('credential-add-form')
    const select = within(form).getByRole('combobox', { name: /Type/i }) as HTMLSelectElement
    expect(Array.from(select.querySelectorAll('optgroup')).map((g) => g.label)).toEqual(['Databases', 'AI models (install keys)'])
    expect(screen.queryByTestId('credential-models-hint')).toBeNull()
  })

  it('points Slack, Stripe, Telegram, and OpenAI searches to Tools, Channels, or Models (US-303.3)', async () => {
    api.types.mockResolvedValue([PG, GEN, STRIPE_HIDDEN, OPENAI_HIDDEN])
    renderSection('new')

    const filter = await screen.findByLabelText('Filter credential types')

    fireEvent.change(filter, { target: { value: 'slack api' } })
    let hint = screen.getByTestId('credential-elsewhere-hint')
    expect(within(hint).getByRole('link', { name: 'Tools & Integrations' })).toHaveAttribute('href', '/tools')
    expect(within(hint).getByRole('link', { name: 'Settings → Channels' })).toHaveAttribute('href', '/settings/channels')

    fireEvent.change(filter, { target: { value: 'stripe' } })
    hint = screen.getByTestId('credential-elsewhere-hint')
    expect(within(hint).getByRole('link', { name: 'Tools & Integrations' })).toHaveAttribute('href', '/tools')

    fireEvent.change(filter, { target: { value: 'telegram' } })
    hint = screen.getByTestId('credential-elsewhere-hint')
    expect(within(hint).getByRole('link', { name: 'Settings → Channels' })).toHaveAttribute('href', '/settings/channels')

    fireEvent.change(filter, { target: { value: 'openai' } })
    hint = screen.getByTestId('credential-elsewhere-hint')
    expect(within(hint).getByRole('link', { name: 'Settings → Models' })).toHaveAttribute('href', '/settings/models')

    // Even after selecting a type, typing an unmatched filter still shows the no-match guidance.
    const select = screen.getByRole('combobox', { name: /Type/i })
    fireEvent.change(filter, { target: { value: '' } })
    fireEvent.change(select, { target: { value: String(PG.id) } })
    fireEvent.change(filter, { target: { value: 'zoom' } })
    expect(screen.getByTestId('credential-no-match-hint')).toHaveTextContent(/No credential types match/i)
  })

  it('does not trigger false elsewhere hints for real offered type queries, and still points gemini/openrouter to Models on install workspaces', async () => {
    const TEL = makeType({ id: 6, name: 'telemetry_bearer_token', display_name: 'Telemetry Bearer', use_group: 'telemetry', use_group_label: 'Telemetry datasources', offer_in_add: true })
    const LINKEDIN = makeType({ id: 7, name: 'linkedInCommunityManagementOAuth2Api', display_name: 'LinkedIn', use_group: 'shops_and_social', use_group_label: 'Shops and social', offer_in_add: true })
    const SHOPIFY = makeType({ id: 8, name: 'shopifyAccessTokenApi', display_name: 'Shopify', use_group: 'shops_and_social', use_group_label: 'Shops and social', offer_in_add: true })
    api.types.mockResolvedValue([PG, GEN, SSH, TEL, LINKEDIN, SHOPIFY, OPENAI_OFFERED])
    renderSection('new')

    const filter = await screen.findByLabelText('Filter credential types')
    for (const realQuery of ['ssh', 'postgres', 'telemetry', 'tele', 'shopify', 'linkedin', 'lin', 'generic', 'database', 'connector', 'bearer', 'sl', 'ai', 'op']) {
      fireEvent.change(filter, { target: { value: realQuery } })
      expect(screen.queryByTestId('credential-elsewhere-hint'), `false hint for "${realQuery}"`).toBeNull()
    }

    for (const modelQuery of ['gemini', 'openrouter']) {
      fireEvent.change(filter, { target: { value: modelQuery } })
      const hint = screen.getByTestId('credential-elsewhere-hint')
      expect(within(hint).getByRole('link', { name: 'Settings → Models' })).toHaveAttribute('href', '/settings/models')
    }
  })

  it('still opens an already-saved credential of a hidden type (stripeApi) for viewing, editing, and deletion (D3)', async () => {
    const savedStripe: Credential = {
      id: 77,
      name: 'Legacy Stripe',
      credential_type_id: 4,
      credential_type_name: 'stripeApi',
      credential_type_display_name: 'Stripe',
      environment: 'production',
      description: 'Saved before D3',
      tags: [],
      is_active: true,
      expires_at: null,
      last_tested: null,
      test_status: null,
      test_message: null,
      created_by: 'u-1',
      created_at: '2026-09-01T00:00:00Z',
      updated_at: '2026-09-01T00:00:00Z',
      has_credentials: true,
      field_names: ['host'],
    }
    api.types.mockResolvedValue([PG, STRIPE_HIDDEN])
    api.list.mockResolvedValue({ items: [savedStripe], total: 1 })
    api.get.mockResolvedValue({ ...savedStripe, plain_fields: { host: 'api.stripe.com' }, secrets_set: [] })
    api.type.mockResolvedValue(STRIPE_HIDDEN)

    renderSection('77')
    expect(await screen.findByDisplayValue('Legacy Stripe')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Delete/i })).toBeInTheDocument()
  })

  it('suppresses exact-word elsewhere hints when an offered type matches, and waits for workspace discovery before loading types', async () => {
    const HUBSPOT_MCP = makeType({
      id: 9,
      name: 'hubspot_api',
      display_name: 'HubSpot',
      use_group: 'mcp',
      use_group_label: 'MCP servers',
      offer_in_add: true,
    })
    api.types.mockResolvedValue([PG, HUBSPOT_MCP])
    renderSection('new')

    const filter = await screen.findByLabelText('Filter credential types')
    fireEvent.change(filter, { target: { value: 'hubspot' } })
    expect(screen.queryByTestId('credential-elsewhere-hint')).toBeNull()
    cleanup()

    // While workspace discovery is still loading, types query does not fire yet
    api.types.mockClear()
    workspace.workspaceId = null
    workspace.loading = true
    workspace.error = null
    renderSection('new')
    expect(api.types).not.toHaveBeenCalled()
    expect(screen.queryByTestId('credential-add-form')).toBeNull()
    cleanup()

    // When workspace discovery fails, surface the error state instead of spinning forever
    workspace.workspaceId = null
    workspace.loading = false
    workspace.error = 'Failed to load workspace configuration'
    renderSection('new')
    expect(await screen.findByTestId('credential-types-failed')).toBeInTheDocument()
  })


  it('renders AwsAmplifySetupSection in Settings CredentialAdd when aws_amplify_hosting is pre-selected or chosen (#2256)', async () => {
    const AMPLIFY = makeType({
      id: 430,
      name: 'aws_amplify_hosting',
      display_name: 'AWS Amplify Hosting',
      category: 'deploy_target',
      use_group: 'deploy_target',
      use_group_label: 'Deploy targets',
      offer_in_add: true,
    })
    api.types.mockResolvedValue([PG, AMPLIFY])
    apiClientMock.get.mockResolvedValue({
      provider: 'aws_amplify_hosting',
      external_id: 'amts-ws-settings-2256',
      quick_create_available: false,
      quick_create_url: null,
      default_region: 'eu-north-1',
      recommended_regions: ['eu-north-1'],
      template_download_url: '/api/v1/pdlc/deploy-targets/aws-amplify/cloudformation-template',
      cli_deploy_command: 'aws cloudformation deploy --region eu-north-1',
    })

    // Direct link ?open=new&type=aws_amplify_hosting pre-selects Amplify and renders setup card
    nav.search = 'open=new&type=aws_amplify_hosting'
    render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <CredentialStoreSection isOperator readOnly={false} />
      </QueryClientProvider>,
    )
    expect(await screen.findByTestId('aws-amplify-setup-section')).toBeInTheDocument()
    expect(screen.getByTestId('aws-amplify-external-id')).toHaveTextContent('amts-ws-settings-2256')
    expect(screen.getByTestId('aws-amplify-download-yaml')).toBeInTheDocument()

    // Switching away to PostgreSQL hides the Amplify setup card
    fireEvent.change(screen.getByLabelText(/Type/), { target: { value: String(PG.id) } })
    expect(screen.queryByTestId('aws-amplify-setup-section')).toBeNull()
  })
})
