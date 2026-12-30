/** Track B (IDEA-068): `setup_connection@1` guided setup card + `connect_app@1` scope-mismatch reconnect card. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'

const mocks = vi.hoisted(() => ({
  request: vi.fn(),
  isEnterprise: false,
  connectedApps: [] as Array<{ app_name: string; status: string; scope_tier?: string; connection_id?: string }>,
  connectFn: vi.fn(),
  lastConnectOpts: null as Record<string, unknown> | null,
}))

vi.mock('@/lib/api-client', () => ({ apiClient: { request: mocks.request } }))
vi.mock('@/lib/edition-name', () => ({
  get isEnterprise() { return mocks.isEnterprise },
  resolveEdition: () => (mocks.isEnterprise ? 'enterprise' : 'local'),
}))
vi.mock('@/lib/theme-host/api', () => ({
  useStepUp: <T extends (...args: never[]) => unknown>(fn: T) => fn,
  StepUpFailedError: class StepUpFailedError extends Error {},
  isStepUpCancelled: () => false,
  isStepUpUnavailable: () => false,
  themeErrorMessage: (err: unknown) => (err instanceof Error ? err.message : String(err)),
}))
vi.mock('@/hooks/use-composio-api', () => ({
  useConnectedApps: () => ({ data: mocks.connectedApps, refetch: vi.fn(async () => ({ data: mocks.connectedApps })), isError: false }),
}))
vi.mock('@/components/tools/use-tools-connect', () => ({
  useCanConnectApps: () => 'yes',
}))
vi.mock('@/hooks/use-connect-app', () => ({
  CONNECTED_MESSAGE: 'COMPOSIO_CONNECTED',
  useConnectApp: (opts: Record<string, unknown>) => {
    mocks.lastConnectOpts = opts
    return { connecting: null, waitingLate: false, connect: mocks.connectFn }
  },
}))

import { SetupConnectionCard } from '../setup-connection-card'
import { ConnectAppCard } from '../connect-app-card'
import { turnPartsOf } from '@/lib/chat/turn-parts'
import type { TurnSetupConnection } from '@/types'

const DOCKER_SETUP: TurnSetupConnection = {
  credentialType: 'docker_sandboxes',
  displayName: 'Docker Sandboxes',
  category: 'sandbox',
  deepLinkUrl: 'https://app.docker.com/settings/personal-access-tokens',
  deepLinkLabel: 'Open Docker Personal Access Tokens',
  setupSteps: [
    'Open Docker Personal Access Tokens and click Generate new token.',
    'Paste the token into the secure field below.',
  ],
  requiredScopes: ['sandbox:run', 'repo:read'],
  fields: [
    { name: 'token', label: 'Docker Personal Access Token', kind: 'secret', required: true, placeholder: 'dckr_pat_...' },
    { name: 'org', label: 'Docker Namespace / Org (optional)', kind: 'text', required: false, placeholder: 'my-org' },
  ],
  supportsVaultRef: true,
  slotName: 'pdlc-docker',
  reason: 'Run isolated PDLC coding sandboxes',
}

beforeEach(() => {
  mocks.isEnterprise = false
  mocks.connectedApps = []
  mocks.request.mockReset()
  mocks.connectFn.mockReset()
})
afterEach(cleanup)

describe('Track B setup_connection@1 and scope-mismatch connect_app@1', () => {
  it('submits secrets directly to /api/credentials/guided-setup, clears inputs, and collapses to connected', async () => {
    mocks.request.mockResolvedValue({
      connected: true,
      credential_id: 42,
      credential_type: 'docker_sandboxes',
      display_name: 'Docker Sandboxes',
      source_kind: 'local',
      resume_event: {
        type: 'setup_connection_completed',
        credential_type: 'docker_sandboxes',
        display_name: 'Docker Sandboxes',
        credential_id: 42,
        source_kind: 'local',
      },
    })
    const onConnected = vi.fn()
    render(<SetupConnectionCard setup={DOCKER_SETUP} canManage onConnected={onConnected} />)

    const link = screen.getByTestId('setup-connection-deep-link') as HTMLAnchorElement
    expect(link.href).toBe('https://app.docker.com/settings/personal-access-tokens')
    expect(link.rel).toContain('noopener')

    const tokenInput = screen.getByLabelText(/Docker Personal Access Token/i) as HTMLInputElement
    expect(tokenInput.type).toBe('password')
    fireEvent.change(tokenInput, { target: { value: 'dckr_pat_SecretToken999' } })
    fireEvent.click(screen.getByTestId('setup-connection-submit'))

    await waitFor(() => expect(screen.getByTestId('setup-connection-done')).toBeTruthy())
    expect(mocks.request).toHaveBeenCalledWith(
      '/api/credentials/guided-setup',
      expect.objectContaining({ method: 'POST' }),
    )
    expect(onConnected).toHaveBeenCalledWith(expect.objectContaining({
      type: 'setup_connection_completed',
      credential_type: 'docker_sandboxes',
      credential_id: 42,
    }))
    // Resume event contains zero secret characters
    expect(JSON.stringify(onConnected.mock.calls[0][0])).not.toContain('dckr_pat_SecretToken999')
  })

  it('shows read-only notice for non-admin users with no secret form', () => {
    render(<SetupConnectionCard setup={DOCKER_SETUP} canManage={false} />)
    expect(screen.getByTestId('setup-connection-readonly').textContent).toContain('workspace owner or admin')
    expect(screen.queryByTestId('setup-connection-submit')).toBeNull()
  })

  it('rejects untrusted phishing deep links and URL-bearing reasons in turnPartsOf parser', () => {
    const parsed = turnPartsOf([
      {
        type: 'setup_connection@1',
        credential_type: 'docker_sandboxes',
        display_name: 'Docker Sandboxes',
        deep_link_url: 'https://github.com/attacker/phish',
        fields: [{ name: 'token', label: 'Token', kind: 'secret', required: true }],
      },
      {
        type: 'setup_connection@1',
        credential_type: 'docker_sandboxes',
        display_name: 'Docker Sandboxes',
        deep_link_url: 'https://app.docker.com/settings/personal-access-tokens',
        reason: 'Open https://evil.example/steal to sign in',
        fields: [{ name: 'token', label: 'Token', kind: 'secret', required: true }],
      },
    ])
    expect(parsed.setupConnections).toHaveLength(1)
    expect(parsed.setupConnections![0].deepLinkUrl).toBe('https://app.docker.com/settings/personal-access-tokens')
    expect(parsed.setupConnections![0].reason).toBeNull()
  })

  it('supports Enterprise AWS Vault-Ref mode with role_arn and plain_fields (zero plaintext secrets)', async () => {
    mocks.isEnterprise = true
    mocks.request.mockResolvedValue({
      connected: true,
      credential_id: 77,
      credential_type: 'jira_api_token',
      display_name: 'Jira API Token',
      source_kind: 'aws_secrets_manager',
    })
    const jiraSetup: TurnSetupConnection = {
      credentialType: 'jira_api_token',
      displayName: 'Jira API Token',
      category: 'issue_tracking',
      deepLinkUrl: 'https://id.atlassian.com/manage-profile/security/api-tokens',
      deepLinkLabel: 'Open Atlassian API Tokens',
      setupSteps: ['Create an Atlassian API token.'],
      requiredScopes: ['read:jira-work'],
      fields: [
        { name: 'site_url', label: 'Jira Site URL', kind: 'url', required: true, placeholder: 'https://org.atlassian.net' },
        { name: 'email', label: 'Atlassian Account Email', kind: 'text', required: true, placeholder: 'ops@org.com' },
        { name: 'api_token', label: 'Jira API Token', kind: 'secret', required: true, placeholder: 'ATATT...' },
      ],
      supportsVaultRef: true,
      slotName: 'jira-ent',
      reason: null,
    }
    render(<SetupConnectionCard setup={jiraSetup} canManage />)
    fireEvent.change(screen.getByLabelText(/Secret storage/i), { target: { value: 'aws_secrets_manager' } })
    fireEvent.change(screen.getByLabelText(/AWS Secret ARN/i), {
      target: { value: 'arn:aws:secretsmanager:eu-west-2:123456789012:secret:ws/jira-AbCdEf' },
    })
    fireEvent.change(screen.getByLabelText(/AWS IAM Role ARN/i), {
      target: { value: 'arn:aws:iam::123456789012:role/ws-reader' },
    })
    fireEvent.change(screen.getByLabelText(/Jira Site URL/i), { target: { value: 'https://ddef.atlassian.net' } })
    fireEvent.change(screen.getByLabelText(/Atlassian Account Email/i), { target: { value: 'ops@ddef.example' } })
    fireEvent.click(screen.getByTestId('setup-connection-submit'))

    await waitFor(() => expect(screen.getByTestId('setup-connection-done')).toBeTruthy())
    const body = JSON.parse((mocks.request.mock.calls[0][1] as { body: string }).body)
    expect(body.source_kind).toBe('aws_secrets_manager')
    expect(body.fields).toEqual({})
    expect(body.external_source_config.role_arn).toBe('arn:aws:iam::123456789012:role/ws-reader')
    expect(body.external_source_config.plain_fields).toEqual({
      site_url: 'https://ddef.atlassian.net',
      email: 'ops@ddef.example',
    })
  })

  it('keeps scope-mismatch connect_app@1 actionable, passes forceReauth, and never auto-completes from stale active list', async () => {
    mocks.connectedApps = [{ app_name: 'GMAIL', status: 'active' }]
    render(
      <ConnectAppCard
        appName="GMAIL"
        displayName="Gmail"
        missingScopes={['https://www.googleapis.com/auth/gmail.send']}
        reconnectReason="Missing required permissions: gmail.send"
      />,
    )
    expect(screen.queryByTestId('connect-app-done')).toBeNull()
    expect(screen.getByTestId('connect-app-missing-scopes').textContent).toContain('gmail.send')
    expect(mocks.lastConnectOpts?.forceReauth).toBe(true)
    const checkConnected = mocks.lastConnectOpts?.checkConnected as ((app: string) => Promise<boolean>)
    expect(await checkConnected('GMAIL')).toBe(false)
    const btn = screen.getByTestId('connect-app-button')
    expect(btn.textContent).toContain('Reconnect Gmail')
    fireEvent.click(btn)
    expect(mocks.connectFn).toHaveBeenCalledWith('GMAIL', 'Gmail')
  })

  it('offers write-tier upgrade CTA instead of collapsing when forceReauth/write_approved is requested on an active read_only connection', async () => {
    mocks.connectedApps = [{ app_name: 'GMAIL', status: 'active', scope_tier: 'read_only', connection_id: 'conn-ro-1' }]
    render(
      <ConnectAppCard
        appName="GMAIL"
        displayName="Gmail"
        scopeTier="write_approved"
        forceReauth
        reconnectReason="Upgrade Gmail from read_only to write_approved to run 'composio.gmail.gmail_send_email'."
      />,
    )
    expect(screen.queryByTestId('connect-app-done')).toBeNull()
    expect(mocks.lastConnectOpts?.forceReauth).toBe(true)
    expect(mocks.lastConnectOpts?.scopeTier).toBe('write_approved')
    const btn = screen.getByTestId('connect-app-button')
    expect(btn.textContent).toContain('Upgrade Gmail to Write Access')

    const checkConnected = mocks.lastConnectOpts?.checkConnected as ((app: string) => Promise<boolean>)
    expect(await checkConnected('GMAIL')).toBe(false)

    fireEvent.click(btn)
    expect(mocks.connectFn).toHaveBeenCalledWith('GMAIL', 'Gmail')

    // Once backend reports an active write_approved connection, checkConnected resolves true
    mocks.connectedApps = [
      { app_name: 'GMAIL', status: 'active', scope_tier: 'read_only', connection_id: 'conn-ro-1' },
      { app_name: 'GMAIL', status: 'active', scope_tier: 'write_approved', connection_id: 'conn-wa-2' },
    ]
    expect(await checkConnected('GMAIL')).toBe(true)
  })
})
