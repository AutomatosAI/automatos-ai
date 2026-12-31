/**
 * PRD-326 Wave 2A (US-202, US-203) — Vitest unit tests covering:
 * - `blueprint_approval@1` wire parsing (`blueprint-approval-part.ts`, `turn-parts.ts`, `source_run_id`) & `ThreadCards`
 * - `BlueprintApprovalCard` (PR/Scorecard badge, image digest, companion workflow summary,
 *   `connect_app_needed` prompt, structured `409` `{ message, connect_app_card }` error display,
 *   `POST .../approve-prod` success & error handling)
 * - `PdlcBlueprintPanel` (human confirmation check + allowlist confirmation input when `allowlist_count > 0`
 *   before `POST .../stage`, `POST .../approve-prod`, and `connect_app_needed` gating)
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'

const api = vi.hoisted(() => ({
  get: vi.fn(),
  post: vi.fn(),
  put: vi.fn(),
  patch: vi.fn(),
  delete: vi.fn(),
}))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))

import { BlueprintApprovalCard } from '@/components/chatbot/blueprint-approval-card'
import { ThreadCards } from '@/components/proactive/thread-cards'
import type {
  BlueprintApprovalCardPayload,
  PdlcBlueprintRecord,
} from '@/lib/api/pdlc-blueprints'
import { blueprintApprovalOfPart } from '@/lib/chat/blueprint-approval-part'
import { blueprintApprovalOfMessage, turnPartsOf } from '@/lib/chat/turn-parts'
import type { FoundBuild } from '@/types/pdlc-build'
import { PdlcBlueprintPanel } from '../pdlc-blueprint-panel'

const APP_ID = '11111111-1111-4111-8111-111111111111'
const RUN_ID = '22222222-2222-4222-8222-222222222222'
const BLUEPRINT_ID = '33333333-3333-4333-8333-333333333333'
const DIGEST = `sha256:${'a'.repeat(64)}`
const COMMIT_SHA = 'b'.repeat(40)
const RELEASE_ID = '44444444-4444-4444-8444-444444444444'

const BUILD: FoundBuild = {
  available: true,
  image_digest: DIGEST,
  commit_sha: COMMIT_SHA,
  source_run_id: RUN_ID,
  release_id: RELEASE_ID,
  built_at: '2026-12-30T10:00:00+00:00',
  change_title: 'Email the customer when a parcel arrives',
  newer_build_skipped: null,
}
const NOTHING_SIGNED = 'There is no signed build of this change yet. Start a signed release first.'

const SAMPLE_CARD: BlueprintApprovalCardPayload = {
  schema_version: 'blueprint_approval@1',
  blueprint_id: BLUEPRINT_ID,
  app_id: APP_ID,
  app_name: 'acme-factory-sim',
  trigger_event: 'shipment.received',
  webhook_profile: 'ddef_hmac',
  connector_action: 'composio.gmail.gmail_send_email',
  required_scope_tier: 'write_approved',
  connection_ready: true,
  llm_tokens_at_runtime: 0,
  redact_fields: ['recipient_email', 'shipping_address'],
  stg_verified: true,
  prod_namespace: 'acme-prod',
  prod_replicas: 2,
  source_run_id: RUN_ID,
  image_digest: DIGEST,
  scorecard_verified: true,
  status: 'awaiting_prod_approval',
  approval_grant_id: 914,
  connect_app_needed: false,
  build: BUILD,
  app_rollout: 'record_only',
  needs_another_person: false,
}

const DRAFT_BLUEPRINT: PdlcBlueprintRecord = {
  id: BLUEPRINT_ID,
  app_id: APP_ID,
  app_name: 'acme-factory-sim',
  source_run_id: RUN_ID,
  trigger_event: 'shipment.received',
  webhook_profile: 'ddef_hmac',
  connector_action: 'composio.gmail.gmail_send_email',
  allowlist_count: 2,
  allowlist_sha256: 'c'.repeat(64),
  redact_fields: ['recipient_email', 'shipping_address'],
  secret_delivery_mode: 'external_secrets',
  status: 'draft',
}

beforeEach(() => {
  api.get.mockReset()
  api.post.mockReset()
  api.put.mockReset()
  api.patch.mockReset()
  api.delete.mockReset()
})

afterEach(cleanup)

describe('blueprint_approval@1 wire parser & ThreadCards integration', () => {
  it('parses valid parts including source_run_id, drops malformed parts, ignores user messages, and passes source_run_id via ThreadCards', () => {
    const rawPart = { type: 'blueprint_approval@1', ...SAMPLE_CARD }
    const parsedPart = blueprintApprovalOfPart(rawPart)
    expect(parsedPart?.blueprint_id).toBe(BLUEPRINT_ID)
    expect(parsedPart?.source_run_id).toBe(RUN_ID)
    expect(blueprintApprovalOfPart({ type: 'blueprint_approval@1', blueprint_id: BLUEPRINT_ID })).toBeUndefined()
    expect(blueprintApprovalOfPart({ type: 'other@1', ...SAMPLE_CARD })).toBeUndefined()

    const parsed = turnPartsOf([rawPart])
    expect(parsed.blueprintApproval?.connector_action).toBe('composio.gmail.gmail_send_email')
    expect(parsed.blueprintApproval?.llm_tokens_at_runtime).toBe(0)
    expect(parsed.blueprintApproval?.source_run_id).toBe(RUN_ID)

    const userMsg = blueprintApprovalOfMessage({
      role: 'user',
      parts: [rawPart] as unknown as import('@/types').ChatMessage['parts'],
    })
    expect(userMsg).toBeUndefined()

    const assistantMsg = blueprintApprovalOfMessage({
      role: 'assistant',
      parts: [rawPart] as unknown as import('@/types').ChatMessage['parts'],
    })
    expect(assistantMsg?.prod_namespace).toBe('acme-prod')

    render(
      <ThreadCards
        brief={null}
        suggestionIds={[]}
        blueprintApproval={{ card: assistantMsg! }}
      />,
    )
    expect(screen.getByTestId('thread-blueprint-approval')).toBeInTheDocument()
    expect(screen.getByTestId('blueprint-approval-card')).toBeInTheDocument()
    expect(assistantMsg?.build).toEqual(BUILD)
    expect(screen.getByTestId('build-in-words').textContent).toContain(COMMIT_SHA.slice(0, 7))
    expect(screen.getByLabelText('Source run ID for acme-factory-sim')).toHaveValue(RUN_ID)
  })
})

describe('BlueprintApprovalCard', () => {
  it('displays scorecard, attested digest, companion workflow badges, staging proof, and submits approve-prod', async () => {
    const onApproved = vi.fn()
    api.post.mockResolvedValueOnce({
      blueprint: { ...DRAFT_BLUEPRINT, status: 'active' },
      prod_workflow_id: 'wf-prod-1',
      approval_grant_id: 914,
      promotion: { status: 'pr_opened' },
      secret_fingerprint_sha256: 'f'.repeat(64),
    })

    render(
      <BlueprintApprovalCard card={SAMPLE_CARD} onApproved={onApproved} />,
    )

    const card = screen.getByTestId('blueprint-approval-card')
    expect(card.textContent).toContain('PR & Scorecard verified')
    expect(card.textContent).toContain('ddef_hmac')
    expect(card.textContent).toContain('composio.gmail.gmail_send_email')
    expect(card.textContent).toContain('write_approved ready')
    expect(card.textContent).toContain('0 LLM tokens')
    expect(card.textContent).toContain('recipient_email')
    expect(card.textContent).toContain('shipping_address')
    expect(card.textContent).toContain('Staging verified')
    expect(card.textContent).toContain('acme-prod · 2 replicas')
    expect(screen.getByTestId('blueprint-image-digest').textContent).toContain('sha256:aaaa')

    fireEvent.click(screen.getByTestId('blueprint-approve-prod-btn'))

    await waitFor(() =>
      expect(api.post).toHaveBeenCalledWith(
        `/api/v1/pdlc/blueprints/${encodeURIComponent(BLUEPRINT_ID)}/approve-prod`,
        {
          image_digest: DIGEST,
          commit_sha: COMMIT_SHA,
          source_run_id: RUN_ID,
          release_id: RELEASE_ID,
          approval_grant_id: 914,
          confirm_approve: true,
        },
      ),
    )
    expect(screen.getByTestId('blueprint-approved-status').textContent).toContain('wf-prod-1')
    expect(onApproved).toHaveBeenCalledTimes(1)
  })

  it('shows write OAuth prompt and disables prod approval when connect_app_needed is true', () => {
    render(
      <BlueprintApprovalCard
        card={{ ...SAMPLE_CARD, connection_ready: false, connect_app_needed: true }}
      />,
    )

    expect(screen.getByTestId('blueprint-connect-app-warning').textContent).toContain(
      'Write OAuth authorization',
    )
    expect(screen.getByTestId('blueprint-approve-prod-btn')).toBeDisabled()
  })

  it('surfaces backend string detail and structured 409 { message, connect_app_card } detail on approve-prod error', async () => {
    api.post
      .mockRejectedValueOnce({
        body: { detail: 'Self-approval is blocked under independent approval policy.' },
      })
      .mockRejectedValueOnce({
        status: 409,
        body: {
          detail: {
            message: 'Gmail connection is read_only; authorize write_approved before production.',
            connect_app_card: { type: 'connect_app@1', app_name: 'gmail', scope_tier: 'write_approved' },
          },
        },
      })

    render(
      <BlueprintApprovalCard card={SAMPLE_CARD} />,
    )

    fireEvent.click(screen.getByTestId('blueprint-approve-prod-btn'))
    await waitFor(() =>
      expect(screen.getByRole('alert').textContent).toContain('Self-approval is blocked'),
    )

    fireEvent.click(screen.getByTestId('blueprint-approve-prod-btn'))
    await waitFor(() =>
      expect(screen.getByRole('alert').textContent).toContain(
        'Gmail connection is read_only; authorize write_approved before production.',
      ),
    )
  })
})

describe('the build on the approval card', () => {
  const manual = () => screen.getByTestId('build-by-hand') as HTMLDetailsElement

  it('says in plain words what is approved and what happens to the app, with nothing to type', () => {
    render(<BlueprintApprovalCard card={SAMPLE_CARD} />)
    const words = screen.getByTestId('blueprint-approval-card').textContent ?? ''
    expect(screen.getByRole('heading').textContent).toContain('Approve the automation')
    expect(words).toContain('when shipment.received happens, it uses Gmail to send email.')
    expect(words).toContain('It does not release acme-factory-sim itself.')
    expect(words).toContain('Email the customer when a parcel arrives')
    expect(words).toContain('Commit bbbbbbb')
    expect(manual().open).toBe(false)
    expect(screen.getByRole('button', { name: 'Approve automation' })).toBeEnabled()
  })

  it.each([
    ['deploys_now', 'puts this build of acme-factory-sim into production right away', 'Approve automation and deploy app'],
    ['pull_request', 'opens a pull request that puts this build of acme-factory-sim into production', 'Approve automation'],
    [null, 'can release the app itself', 'Approve automation'],
  ] as const)('says what %s does to the app', (app_rollout, says, button) => {
    render(<BlueprintApprovalCard card={{ ...SAMPLE_CARD, app_rollout }} />)
    expect(screen.getByTestId('blueprint-approval-card').textContent).toContain(says)
    expect(screen.getByTestId('blueprint-approve-prod-btn').textContent).toBe(button)
  })

  it('holds the button back when there is no build, says why, and looks again when asked', async () => {
    api.get.mockResolvedValueOnce({ blueprint: DRAFT_BLUEPRINT, approval_card: SAMPLE_CARD })
    render(<BlueprintApprovalCard card={{ ...SAMPLE_CARD, image_digest: null, build: { available: false, reason: NOTHING_SIGNED } }} />)
    expect(screen.getByTestId('no-build-yet').textContent).toContain(NOTHING_SIGNED)
    expect(screen.getByTestId('blueprint-approve-prod-btn')).toBeDisabled()

    fireEvent.click(screen.getByRole('button', { name: 'Check again' }))
    expect(await screen.findByTestId('build-in-words')).toBeInTheDocument()
    expect(api.get).toHaveBeenCalledWith(`/api/v1/pdlc/blueprints/${BLUEPRINT_ID}`)
    expect(screen.getByTestId('blueprint-approve-prod-btn')).toBeEnabled()
    expect(api.post).not.toHaveBeenCalled()
  })

  it('offers nothing on a card saved before builds were offered, nor for a build that lost one of its codes', () => {
    const { rerender } = render(<BlueprintApprovalCard card={{ ...SAMPLE_CARD, build: undefined }} />)
    expect(screen.getByTestId('blueprint-approve-prod-btn')).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Check again' })).toBeInTheDocument()

    const broken = blueprintApprovalOfPart({ type: 'blueprint_approval@1', ...SAMPLE_CARD, build: { ...BUILD, commit_sha: 'main' } })
    expect(broken?.build).toBeNull()
    rerender(<BlueprintApprovalCard card={{ ...SAMPLE_CARD, build: { ...BUILD, source_run_id: null } }} />)
    expect(screen.getByTestId('blueprint-approve-prod-btn')).toBeDisabled()
  })

  it('sends what was typed by hand only from the form it was typed in', async () => {
    api.post.mockRejectedValue({ body: { detail: 'No verified build provenance attestation found.' } })
    render(<BlueprintApprovalCard card={{ ...SAMPLE_CARD, build: { available: false, reason: NOTHING_SIGNED } }} />)
    const typed = `sha256:${'9'.repeat(64)}`
    fireEvent.change(screen.getByLabelText('Image digest for acme-factory-sim'), { target: { value: typed } })
    const send = within(manual()).getByRole('button', { name: 'Approve automation with these details', hidden: true })
    expect(send).toBeDisabled()
    fireEvent.change(screen.getByLabelText('Commit SHA for acme-factory-sim'), { target: { value: COMMIT_SHA } })
    expect(screen.getByTestId('blueprint-approve-prod-btn')).toBeDisabled()
    fireEvent.click(send)
    await waitFor(() => expect(api.post).toHaveBeenCalledTimes(1))
    expect(api.post.mock.calls[0]?.[1]).toMatchObject({ image_digest: typed, commit_sha: COMMIT_SHA, source_run_id: RUN_ID })
    expect((await screen.findByRole('alert')).textContent).toContain('No verified build provenance')
  })

  it('says that somebody else has to approve, and that a newer build was passed over', () => {
    render(
      <BlueprintApprovalCard
        card={{ ...SAMPLE_CARD, needs_another_person: true, build: { ...BUILD, newer_build_skipped: 'The change has not passed all its checks yet.' } }}
      />,
    )
    const words = screen.getByTestId('blueprint-approval-card').textContent
    expect(words).toContain('wants a second person')
    expect(words).toContain('There is a newer build, but it is not offered. The change has not passed all its checks yet.')
  })
})

describe('PdlcBlueprintPanel', () => {
  it('requires explicit allowlist emails when allowlist_count > 0 and human confirmation before stage, then supports approve-prod', async () => {
    api.get.mockResolvedValueOnce({ blueprints: [DRAFT_BLUEPRINT] })
    api.post
      .mockResolvedValueOnce({
        blueprint: { ...DRAFT_BLUEPRINT, status: 'awaiting_prod_approval' },
        stg_workflow_id: 'wf-stg-1',
        approval_card: SAMPLE_CARD,
      })
      .mockResolvedValueOnce({
        blueprint: { ...DRAFT_BLUEPRINT, status: 'active' },
        prod_workflow_id: 'wf-prod-1',
        approval_grant_id: 914,
        promotion: { status: 'pr_opened' },
        secret_fingerprint_sha256: 'e'.repeat(64),
      })

    render(<PdlcBlueprintPanel appId={APP_ID} appName="Factory Sim" canManage />)

    await waitFor(() => expect(screen.getByTestId(`blueprint-row-${BLUEPRINT_ID}`)).toBeInTheDocument())
    expect(api.get).toHaveBeenCalledWith(`/api/v1/pdlc/blueprints?app_id=${encodeURIComponent(APP_ID)}`)

    fireEvent.click(screen.getByRole('button', { name: 'Review Staging' }))
    const stageForm = screen.getByTestId(`blueprint-stage-form-${BLUEPRINT_ID}`)
    expect(stageForm.textContent).toContain('2 recipient(s)')
    expect(stageForm.textContent).toContain('composio.gmail.gmail_send_email')
    expect(stageForm.textContent).toContain('recipient_email')

    const stageSubmit = within(stageForm).getByRole('button', { name: 'Stage for Staging' })
    expect(stageSubmit).toBeDisabled()

    // Checking the box alone keeps submit disabled while allowlist_count > 0 and allowlist input is empty
    fireEvent.click(screen.getByTestId(`blueprint-stage-confirm-${BLUEPRINT_ID}`))
    expect(stageSubmit).toBeDisabled()

    fireEvent.change(within(stageForm).getByLabelText('Confirm staging allowlist emails'), {
      target: { value: 'ops-stg@acme.example, qa@acme.example' },
    })
    expect(stageSubmit).not.toBeDisabled()
    fireEvent.click(stageSubmit)

    await waitFor(() =>
      expect(api.post).toHaveBeenCalledWith(
        `/api/v1/pdlc/blueprints/${encodeURIComponent(BLUEPRINT_ID)}/stage`,
        {
          confirmed: true,
          confirmed_connector_action: 'composio.gmail.gmail_send_email',
          confirmed_allowlist: ['ops-stg@acme.example', 'qa@acme.example'],
          confirmed_redact_fields: ['recipient_email', 'shipping_address'],
          confirmed_webhook_profile: 'ddef_hmac',
        },
      ),
    )

    // After staging succeeds, the unified BlueprintApprovalCard opens automatically
    const approvalCard = await screen.findByTestId('blueprint-approval-card')
    fireEvent.click(within(approvalCard).getByTestId('blueprint-approve-prod-btn'))

    await waitFor(() =>
      expect(api.post).toHaveBeenCalledWith(
        `/api/v1/pdlc/blueprints/${encodeURIComponent(BLUEPRINT_ID)}/approve-prod`,
        {
          image_digest: DIGEST,
          commit_sha: COMMIT_SHA,
          source_run_id: RUN_ID,
          release_id: RELEASE_ID,
          approval_grant_id: 914,
          confirm_approve: true,
        },
      ),
    )
    expect(screen.getByText(/Approved production workflow wf-prod-1/)).toBeInTheDocument()
  })

  it('loads approval card via GET when opening a staged blueprint with connect_app_needed', async () => {
    const stagedBp: PdlcBlueprintRecord = { ...DRAFT_BLUEPRINT, status: 'staged' }
    api.get
      .mockResolvedValueOnce({ blueprints: [stagedBp] })
      .mockResolvedValueOnce({
        blueprint: stagedBp,
        approval_card: { ...SAMPLE_CARD, connection_ready: false, connect_app_needed: true },
      })

    render(<PdlcBlueprintPanel appId={APP_ID} appName="Factory Sim" canManage />)
    await waitFor(() => expect(screen.getByRole('button', { name: 'Approve automation' })).toBeInTheDocument())

    fireEvent.click(screen.getByRole('button', { name: 'Approve automation' }))
    await waitFor(() =>
      expect(api.get).toHaveBeenCalledWith(`/api/v1/pdlc/blueprints/${encodeURIComponent(BLUEPRINT_ID)}`),
    )
    expect(await screen.findByTestId('blueprint-connect-app-warning')).toBeInTheDocument()
    expect(screen.getByTestId('blueprint-approve-prod-btn')).toBeDisabled()
  })
})
