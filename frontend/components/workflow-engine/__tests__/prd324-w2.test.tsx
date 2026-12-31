/** PRD-324 Wave 2 (US-203): webhook signature profiles, secret set/rotation, dry-run test, deliveries & replay. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'

const page = vi.hoisted(() => ({ request: vi.fn(), canAct: true, workspace: undefined as { workspace?: { role?: string } } | undefined }))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn(), replace: vi.fn() }), useSearchParams: () => new URLSearchParams() }))
vi.mock('@/lib/api-client', () => ({ apiClient: { request: page.request, getBaseUrl: () => 'https://api.example.com' } }))
vi.mock('@/components/command-center/use-can-act', () => ({ useCanAct: () => page.canAct }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspaceOptional: () => page.workspace }))
vi.mock('@/lib/theme-host/api', () => ({ useStepUp: <T,>(action: T): T => action }))

import type { ReactElement } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import type { ByItself, WebhookDelivery, Workflow } from '@/types/workflows'
import { StartsByItself } from '../by-itself'
import { show, WORKFLOW } from './stand-ins'

function showWrapped(node: ReactElement) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
    logger: { log: () => {}, warn: () => {}, error: () => {} },
  })
  const view = show(<QueryClientProvider client={client}>{node}</QueryClientProvider>)
  return {
    ...view,
    rerenderNode: (next: ReactElement) =>
      view.rerender(<QueryClientProvider client={client}>{next}</QueryClientProvider>),
  }
}

const WEBHOOK_OFF: ByItself = {
  sort: 'webhook',
  says: 'A signed call from another system',
  on: false,
  problem: null,
  last_problem: null,
  lost: [],
  turned_on_by: null,
  turned_on_at: null,
  next: null,
  address: null,
  can_turn_on: true,
  why_not: null,
  can_turn_off: false,
  signature_profile: 'standard_webhooks',
  secret_configured: false,
  grace_expires_at: null,
  replay_retention_days: 7,
}

const WEBHOOK_ON: ByItself = {
  ...WEBHOOK_OFF,
  on: true,
  turned_on_by: 'Kim',
  turned_on_at: '2026-12-29T10:00:00Z',
  address: '/api/workflow-calls/start-1',
  can_turn_on: false,
  can_turn_off: true,
  signature_profile: 'github_hmac',
  secret_configured: true,
}

const DELIVERIES: WebhookDelivery[] = [
  {
    id: 'dlv-1',
    received_at: '2026-12-29T11:00:00Z',
    signature_profile: 'github_hmac',
    delivery_key: 'gh-abc-123',
    outcome: 'accepted',
    http_status: 202,
    run_id: 'run-42',
    error: null,
    payload_preview: { action: 'opened', secret: '[REDACTED]' },
    can_replay: true,
    replayed_at: null,
  },
  {
    id: 'dlv-2',
    received_at: '2026-12-29T11:05:00Z',
    signature_profile: 'github_hmac',
    delivery_key: null,
    outcome: 'rejected_auth',
    http_status: 401,
    run_id: null,
    error: 'Invalid signature',
    payload_preview: null,
    can_replay: false,
    replayed_at: null,
  },
  {
    id: 'dlv-3',
    received_at: '2026-12-29T11:10:00Z',
    signature_profile: 'github_hmac',
    delivery_key: 'gh-bad-1',
    outcome: 'rejected_payload',
    http_status: 422,
    run_id: null,
    error: 'Missing required fact',
    payload_preview: { action: 'opened' },
    can_replay: false,
    replayed_at: null,
  },
  {
    id: 'dlv-4',
    received_at: '2026-12-29T11:15:00Z',
    signature_profile: 'github_hmac',
    delivery_key: 'gh-fail-1',
    outcome: 'failed_start',
    http_status: 500,
    run_id: null,
    error: 'Engine unavailable',
    payload_preview: { action: 'opened' },
    can_replay: true,
    replayed_at: null,
  },
]

const workflow = (by_itself: ByItself): Workflow => ({ ...WORKFLOW, by_itself })

let calls: Array<{ path: string; body: unknown }>
let handlers: Record<string, (path: string, body: unknown) => unknown>

beforeEach(() => {
  page.canAct = true
  page.workspace = undefined
  calls = []
  handlers = {
    '/webhook/deliveries': () => ({ deliveries: DELIVERIES }),
  }
  page.request.mockReset().mockImplementation(async (path: string, init?: { body?: string }) => {
    const body = init?.body ? JSON.parse(init.body) : undefined
    calls.push({ path, body })
    const key = Object.keys(handlers)
      .filter((match) => path.includes(match))
      .sort((a, b) => (a === '/replay' ? -1 : b === '/replay' ? 1 : b.length - a.length))[0]
    if (key) return handlers[key](path, body)
    return {}
  })
})

afterEach(cleanup)

describe('PRD-324 W2 webhook configuration and secret management', () => {
  it('lets operator pick a signature profile and optional vendor secret when turning on', async () => {
    handlers['/turn-on'] = () => ({ id: 'start-1', address: '/api/workflow-calls/start-1', secret: null })
    show(<StartsByItself workflow={workflow(WEBHOOK_OFF)} itself={WEBHOOK_OFF} />)

    fireEvent.change(screen.getByLabelText('Signature profile'), { target: { value: 'stripe_v1' } })
    fireEvent.change(screen.getByLabelText('Vendor secret (required)'), { target: { value: 'whsec_stripe_123' } })
    fireEvent.click(screen.getByRole('button', { name: 'Turn on' }))

    await waitFor(() => {
      const turnOnCall = calls.find((c) => c.path.endsWith('/turn-on'))
      expect(turnOnCall?.body).toEqual({ signature_profile: 'stripe_v1', secret: 'whsec_stripe_123' })
    })
  })

  it('saves vendor secret without re-displaying it and shows Secret configured badge', async () => {
    handlers['/webhook/set-secret'] = () => ({
      ok: true,
      signature_profile: 'shopify_hmac',
      secret_configured: true,
      secret: null,
      grace_expires_at: null,
    })
    show(<StartsByItself workflow={workflow(WEBHOOK_ON)} itself={WEBHOOK_ON} />)

    expect(screen.getByText('Secret configured')).toBeInTheDocument()
    const secretInput = screen.getByLabelText('Vendor secret') as HTMLInputElement
    expect(secretInput.type).toBe('password')

    fireEvent.change(screen.getByLabelText('Signature profile'), { target: { value: 'shopify_hmac' } })
    fireEvent.change(secretInput, { target: { value: 'shpss_super_secret' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save secret' }))

    expect(await screen.findByText('Secret saved.')).toBeInTheDocument()
    expect(secretInput.value).toBe('')
    expect(screen.queryByText('shpss_super_secret')).toBeNull()
    const call = calls.find((c) => c.path.endsWith('/webhook/set-secret'))
    expect(call?.body).toEqual({ secret: 'shpss_super_secret', signature_profile: 'shopify_hmac' })
  })

  it.each([
    ['shopify_hmac', /Settings, Notifications, Webhooks/],
    ['github_hmac', /when you add the webhook in GitHub/],
    ['stripe_v1', /signing secret is on your endpoint/],
  ])('says %s needs its own secret, where it is, and holds Turn on until it is given', (profile, where) => {
    show(<StartsByItself workflow={workflow(WEBHOOK_OFF)} itself={WEBHOOK_OFF} />)
    const turnOn = screen.getByRole('button', { name: 'Turn on' })
    expect(turnOn).toBeEnabled()

    fireEvent.change(screen.getByLabelText('Signature profile'), { target: { value: profile } })
    const secret = screen.getByLabelText('Vendor secret (required)')
    expect(secret).toHaveAccessibleDescription(where)
    expect(turnOn).toBeDisabled()
    fireEvent.change(secret, { target: { value: 'x'.repeat(15) } })
    expect(turnOn).toBeDisabled()
    fireEvent.change(secret, { target: { value: 'x'.repeat(16) } })
    expect(turnOn).toBeEnabled()
  })

  it('can show the secret being typed, and hides the next one', () => {
    show(<StartsByItself workflow={workflow(WEBHOOK_ON)} itself={WEBHOOK_ON} />)
    const box = screen.getByLabelText('Vendor secret') as HTMLInputElement
    fireEvent.change(box, { target: { value: 'a_long_password_1' } })
    fireEvent.click(screen.getByRole('button', { name: 'Show vendor secret' }))
    expect(box.type).toBe('text')
    fireEvent.change(box, { target: { value: '' } })
    fireEvent.change(box, { target: { value: 'x' } })
    expect(box.type).toBe('password')
  })

  it('says to use a stand-in address only while the workflow has none', () => {
    show(<StartsByItself workflow={workflow(WEBHOOK_OFF)} itself={WEBHOOK_OFF} />)
    fireEvent.change(screen.getByLabelText('Signature profile'), { target: { value: 'stripe_v1' } })
    expect(screen.getByLabelText('Vendor secret (required)')).toHaveAccessibleDescription(/temporary https address on a site you control/)
    cleanup()
    const on = { ...WEBHOOK_ON, signature_profile: 'stripe_v1' }
    show(<StartsByItself workflow={workflow(on)} itself={on} />)
    expect(screen.getByLabelText('Vendor secret')).not.toHaveAccessibleDescription(/temporary https address/)
  })

  it('holds a rotation until the sending system\'s own secret is given', () => {
    show(<StartsByItself workflow={workflow(WEBHOOK_ON)} itself={WEBHOOK_ON} />)
    fireEvent.click(screen.getByRole('button', { name: 'Rotate secret' }))
    expect(screen.getByRole('button', { name: 'Confirm rotate secret' })).toBeDisabled()
  })

  it('rotates secret with grace_minutes and displays one-time auto-generated secret', async () => {
    handlers['/webhook/rotate-secret'] = () => ({
      ok: true,
      signature_profile: 'standard_webhooks',
      secret_configured: true,
      secret: 'whsec_rotated_once',
      grace_expires_at: '2026-12-29T12:00:00Z',
    })
    const itself = { ...WEBHOOK_ON, signature_profile: 'standard_webhooks' }
    show(<StartsByItself workflow={workflow(itself)} itself={itself} />)

    fireEvent.click(screen.getByRole('button', { name: 'Rotate secret' }))
    const region = screen.getByRole('region', { name: 'Rotate webhook secret' })
    fireEvent.change(within(region).getByLabelText('Grace window'), { target: { value: '15' } })
    fireEvent.click(within(region).getByRole('button', { name: 'Confirm rotate secret' }))

    expect(await within(region).findByText('whsec_rotated_once')).toBeInTheDocument()
    const call = calls.find((c) => c.path.endsWith('/webhook/rotate-secret'))
    expect(call?.body).toEqual({ grace_minutes: 15 })
  })

  it('does not show copy box when rotate-secret returns null secret', async () => {
    handlers['/webhook/rotate-secret'] = () => ({
      ok: true,
      signature_profile: 'github_hmac',
      secret_configured: true,
      secret: null,
      grace_expires_at: null,
    })
    show(<StartsByItself workflow={workflow(WEBHOOK_ON)} itself={WEBHOOK_ON} />)

    fireEvent.click(screen.getByRole('button', { name: 'Rotate secret' }))
    const region = screen.getByRole('region', { name: 'Rotate webhook secret' })
    fireEvent.change(within(region).getByLabelText('Grace window'), { target: { value: '0' } })
    fireEvent.change(within(region).getByLabelText('New secret (required)'), { target: { value: 'my_custom_key_16' } })
    fireEvent.click(within(region).getByRole('button', { name: 'Confirm rotate secret' }))

    expect(await within(region).findByText(/Previous secret revoked immediately/)).toBeInTheDocument()
    expect(within(region).queryByText('my_custom_key_16')).toBeNull()
    expect((within(region).getByLabelText('New secret (required)') as HTMLInputElement).value).toBe('')
  })
})

describe('PRD-324 W2 dry-run test payload and delivery receipts', () => {
  it('sends test payload and renders mapped facts, ran, skipped, and transformed outputs', async () => {
    handlers['/webhook/test'] = () => ({
      ok: true,
      mapped_facts: { order_id: 'ORD-9', total: 250 },
      ran: ['shape-order', 'notify'],
      skipped: ['escalate'],
      transformed: { 'shape-order': { tier: 'standard' } },
      error: null,
    })
    show(<StartsByItself workflow={workflow(WEBHOOK_ON)} itself={WEBHOOK_ON} />)

    fireEvent.change(screen.getByLabelText('Test payload JSON'), { target: { value: '{"id":"ORD-9","total":250}' } })
    fireEvent.change(screen.getByLabelText('Optional headers JSON'), { target: { value: '{"X-Event":"orders/create"}' } })
    fireEvent.click(screen.getByRole('button', { name: 'Send test payload' }))

    const result = await screen.findByLabelText('Webhook test result')
    expect(result.textContent).toContain('Dry-run succeeded')
    expect(result.textContent).toContain('shape-order, notify')
    expect(result.textContent).toContain('escalate')
    expect(result.textContent).toContain('"order_id": "ORD-9"')
    expect(result.textContent).toContain('"tier": "standard"')
    const call = calls.find((c) => c.path.endsWith('/webhook/test'))
    expect(call?.body).toEqual({ payload: { id: 'ORD-9', total: 250 }, headers: { 'X-Event': 'orders/create' } })
  })

  it('shows validation error for invalid test payload JSON without calling API', async () => {
    show(<StartsByItself workflow={workflow(WEBHOOK_ON)} itself={WEBHOOK_ON} />)
    fireEvent.change(screen.getByLabelText('Test payload JSON'), { target: { value: '[1,2,3]' } })
    fireEvent.click(screen.getByRole('button', { name: 'Send test payload' }))

    expect((await screen.findByRole('alert')).textContent).toContain('Payload must be a JSON object.')
    expect(calls.find((c) => c.path.endsWith('/webhook/test'))).toBeUndefined()
  })

  it('lists deliveries, expands redacted payload preview, and replays with 1 click or override JSON', async () => {
    handlers['/replay'] = () => ({ ok: true, run_id: 'run-99', delivery_id: 'dlv-1' })
    show(<StartsByItself workflow={workflow(WEBHOOK_ON)} itself={WEBHOOK_ON} />)

    expect(await screen.findByText('run-42')).toBeInTheDocument()
    expect(screen.getByText('accepted')).toBeInTheDocument()
    expect(screen.getByText('rejected_auth')).toBeInTheDocument()
    expect(screen.getByText('rejected_payload')).toBeInTheDocument()
    expect(screen.getByText('failed_start')).toBeInTheDocument()
    expect(screen.getByText(/Redacted payloads retained for 7 days\./)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Replay delivery dlv-2' })).toBeNull()
    expect(screen.getByText('Signature was wrong')).toBeInTheDocument()
    expect(screen.getByText('Not kept')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Replay delivery dlv-4' })).not.toBeDisabled()

    // Expand payload preview
    fireEvent.click(screen.getByRole('button', { name: 'Inspect delivery dlv-1' }))
    expect(screen.getByLabelText('Payload preview for dlv-1').textContent).toContain('[REDACTED]')

    // 1-click replay
    fireEvent.click(screen.getByRole('button', { name: 'Replay delivery dlv-1' }))
    expect(await screen.findByText('Replayed delivery dlv-1 as run run-99.')).toBeInTheDocument()
    expect(calls.find((c) => c.path.includes('/dlv-1/replay'))?.body).toEqual({})

    // Replay with overrides
    fireEvent.change(screen.getByLabelText('Optional override JSON for replay'), { target: { value: '{"priority":"high"}' } })
    fireEvent.click(screen.getByRole('button', { name: 'Replay with overrides' }))
    await waitFor(() => {
      const replayCalls = calls.filter((c) => c.path.includes('/dlv-1/replay'))
      expect(replayCalls[1]?.body).toEqual({ override_fields: { priority: 'high' } })
    })
  })

  it('says a list of calls that could not load failed, not that there were none', async () => {
    handlers['/webhook/deliveries'] = () => { throw Object.assign(new Error('Internal Server Error'), { status: 500 }) }
    show(<StartsByItself workflow={workflow(WEBHOOK_ON)} itself={WEBHOOK_ON} />)
    expect(await screen.findByRole('button', { name: 'Try again' })).toBeInTheDocument()
    expect(screen.queryByText('No webhook deliveries recorded yet.')).toBeNull()
  })

  it('filters deliveries by exact backend outcome values', async () => {
    show(<StartsByItself workflow={workflow(WEBHOOK_ON)} itself={WEBHOOK_ON} />)
    await screen.findByText('run-42')
    const filter = screen.getByLabelText('Filter deliveries by outcome')
    const values = Array.from(filter.querySelectorAll('option')).map((opt) => opt.getAttribute('value'))
    expect(values).toEqual([
      '',
      'accepted',
      'duplicate',
      'rejected_auth',
      'rejected_payload',
      'rate_limited',
      'forbidden_edition',
      'failed_start',
    ])
    fireEvent.change(filter, { target: { value: 'rejected_auth' } })
    await waitFor(() => {
      expect(calls.some((c) => c.path.includes('outcome=rejected_auth'))).toBe(true)
    })
  })

  it('does not fetch or render delivery receipts or test panel for viewers', () => {
    page.canAct = false
    show(<StartsByItself workflow={workflow(WEBHOOK_ON)} itself={WEBHOOK_ON} />)
    expect(screen.queryByText('Delivery receipts')).toBeNull()
    expect(screen.queryByText('Send test payload')).toBeNull()
    expect(calls.some((c) => c.path.includes('/webhook/deliveries'))).toBe(false)
  })

  it('hides webhook management controls for non-manager workspace roles (editor) and allows owner/admin', async () => {
    page.canAct = true
    page.workspace = { workspace: { role: 'editor' } }
    const view = showWrapped(<StartsByItself workflow={workflow(WEBHOOK_ON)} itself={WEBHOOK_ON} />)
    expect(screen.queryByLabelText('Vendor secret')).toBeNull()
    expect(screen.queryByRole('button', { name: 'Rotate secret' })).toBeNull()
    expect(screen.queryByText('Send test payload')).toBeNull()
    expect(screen.queryByText('Delivery receipts')).toBeNull()
    expect(calls.some((c) => c.path.includes('/webhook/deliveries'))).toBe(false)

    page.workspace = { workspace: { role: 'admin' } }
    view.rerenderNode(<StartsByItself workflow={workflow(WEBHOOK_ON)} itself={WEBHOOK_ON} />)
    expect(screen.getByLabelText('Vendor secret')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Rotate secret' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Send test payload' })).toBeInTheDocument()
    expect(await screen.findByText('run-42')).toBeInTheDocument()
  })

  it('syncs profile picker when signature_profile changes and clears one-time activation secret on set/rotate', async () => {
    handlers['/turn-on'] = () => ({ id: 'start-1', address: WEBHOOK_ON.address, secret: 'whsec_activation_once' })
    handlers['/webhook/set-secret'] = () => ({
      ok: true,
      signature_profile: 'stripe_v1',
      secret_configured: true,
      secret: null,
      grace_expires_at: null,
    })
    handlers['/webhook/rotate-secret'] = () => ({
      ok: true,
      signature_profile: 'stripe_v1',
      secret_configured: true,
      secret: null,
      grace_expires_at: null,
    })

    const view = showWrapped(<StartsByItself workflow={workflow(WEBHOOK_OFF)} itself={WEBHOOK_OFF} />)
    expect((screen.getByLabelText('Signature profile') as HTMLSelectElement).value).toBe('standard_webhooks')
    view.rerenderNode(<StartsByItself workflow={workflow({ ...WEBHOOK_OFF, signature_profile: 'stripe_v1' })} itself={{ ...WEBHOOK_OFF, signature_profile: 'stripe_v1' }} />)
    expect((screen.getByLabelText('Signature profile') as HTMLSelectElement).value).toBe('stripe_v1')

    // Turn on -> receive activation secret -> save secret clears banner
    fireEvent.change(screen.getByLabelText(/^Vendor secret \(/), { target: { value: 'whsec_stripe_1234' } })
    fireEvent.click(screen.getByRole('button', { name: 'Turn on' }))
    view.rerenderNode(<StartsByItself workflow={workflow(WEBHOOK_ON)} itself={WEBHOOK_ON} />)
    expect(await screen.findByText('whsec_activation_once')).toBeInTheDocument()
    expect((screen.getByLabelText('Signature profile') as HTMLSelectElement).value).toBe('github_hmac')

    fireEvent.change(screen.getByLabelText('Vendor secret'), { target: { value: 'new_vendor_secret' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save secret' }))
    await waitFor(() => expect(screen.queryByText('whsec_activation_once')).toBeNull())

    // Turn on again -> confirm banner visible -> rotate secret clears banner
    view.rerenderNode(<StartsByItself workflow={workflow(WEBHOOK_OFF)} itself={WEBHOOK_OFF} />)
    fireEvent.change(screen.getByLabelText(/^Vendor secret \(/), { target: { value: 'whsec_stripe_1234' } })
    fireEvent.click(screen.getByRole('button', { name: 'Turn on' }))
    view.rerenderNode(<StartsByItself workflow={workflow(WEBHOOK_ON)} itself={WEBHOOK_ON} />)
    expect(await screen.findByText('whsec_activation_once')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'Rotate secret' }))
    fireEvent.change(screen.getByLabelText('New secret (required)'), { target: { value: 'another_vendor_secret' } })
    fireEvent.click(screen.getByRole('button', { name: 'Confirm rotate secret' }))
    await waitFor(() => expect(screen.queryByText('whsec_activation_once')).toBeNull())
    expect(screen.getByText(/Previous secret/)).toBeInTheDocument()
  })
})
