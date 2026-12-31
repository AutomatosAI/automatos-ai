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
  newer_build_note: null,
}
const PULL_REQUEST = 'https://github.com/acme/gitops/pull/9'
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
  app_rollout: 'not_by_automatos',
  app_rollout_says: 'Automatos does not put acme-factory-sim into prod itself: it only records the promotion.',
  needs_another_person: false,
  viewer: { may_approve: true, reason: null },
}

const APPROVED_CARD: BlueprintApprovalCardPayload = {
  ...SAMPLE_CARD,
  status: 'active',
  build: null,
  approved_build: { image_digest: DIGEST, commit_sha: COMMIT_SHA },
  app_rollout: null,
  app_rollout_says: null,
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

const approvalAnswer = (more: Record<string, unknown> = {}) => ({
  blueprint: { ...DRAFT_BLUEPRINT, status: 'active' },
  prod_workflow_id: 'wf-prod-1',
  approval_grant_id: 914,
  renewed: false,
  promotion: { status: 'pending', gitops_pr_url: null },
  secret_fingerprint_sha256: 'f'.repeat(64),
  approval_card: APPROVED_CARD,
  ...more,
})
const approveButton = () => screen.getByTestId('blueprint-approve-prod-btn')

/** Draws the card. The server's fresh copy is the same one, unless a test says otherwise. */
async function drawCard(
  card: BlueprintApprovalCardPayload,
  { fresh = card, onApproved }: { fresh?: BlueprintApprovalCardPayload; onApproved?: () => void } = {},
) {
  api.get.mockResolvedValue({ blueprint: DRAFT_BLUEPRINT, approval_card: fresh })
  const drawn = render(<BlueprintApprovalCard blueprintId={BLUEPRINT_ID} card={card} onApproved={onApproved} />)
  await screen.findByRole('button', { name: 'Check again' })
  return drawn
}

describe('blueprint_approval@1 wire parser & ThreadCards integration', () => {
  it('parses valid parts including source_run_id, drops malformed parts, ignores user messages, and passes source_run_id via ThreadCards', async () => {
    api.get.mockResolvedValue({ blueprint: DRAFT_BLUEPRINT, approval_card: SAMPLE_CARD })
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
    expect(assistantMsg?.app_rollout_says).toBe(SAMPLE_CARD.app_rollout_says)
    expect(blueprintApprovalOfPart({ type: 'blueprint_approval@1', ...APPROVED_CARD })?.approved_build).toEqual(APPROVED_CARD.approved_build)
    expect((await screen.findByTestId('build-in-words')).textContent).toContain(COMMIT_SHA.slice(0, 7))
    expect(api.get).toHaveBeenCalledWith(`/api/v1/pdlc/blueprints/${BLUEPRINT_ID}`)
    expect(screen.getByLabelText('Source run ID for acme-factory-sim')).toHaveValue(RUN_ID)
  })
})

describe('BlueprintApprovalCard', () => {
  it('says what helps to decide in words, keeps the codes in closed details, and submits approve-prod', async () => {
    const onApproved = vi.fn()
    api.post.mockResolvedValueOnce(approvalAnswer({ promotion: { status: 'pr_opened', gitops_pr_url: 'https://github.com/acme/gitops/pull/9' } }))
    await drawCard(SAMPLE_CARD, { onApproved })

    const card = screen.getByTestId('blueprint-approval-card')
    expect(within(card).getByTestId('blueprint-facts').textContent).toBe([
      'It was turned on in staging. That does not say whether anybody tried it there.',
      'The checks and the review of the change passed.',
      'Gmail is connected, with permission to act.',
      'Hidden in the delivery receipts: recipient email, shipping address. The automation itself still uses them.',
    ].join(''))
    const technical = within(card).getByTestId('blueprint-technical-details') as HTMLDetailsElement
    expect(technical.open).toBe(false)
    const CODES = ['ddef_hmac', 'composio.gmail.gmail_send_email', 'write_approved ready', '0 LLM tokens', 'recipient_email, shipping_address', 'acme-prod · 2 replicas']
    for (const code of CODES) {
      expect(technical.textContent).toContain(code)
      expect(card.textContent?.split(code)).toHaveLength(2) // there, and nowhere in view
    }
    expect(screen.getByTestId('build-image-digest').textContent).toBe(DIGEST)
    expect(screen.getByTestId('build-commit').textContent).toBe(COMMIT_SHA)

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
    const said = await screen.findByTestId('blueprint-approved-status')
    expect(said.textContent).toContain('The automation is on in production.')
    expect(said.textContent).not.toMatch(/wf-prod-1|fff|914/)
    const details = within(screen.getByTestId('build-details'))
    expect(details.getByTestId('build-workflow').textContent).toBe('wf-prod-1')
    expect(details.getByTestId('build-secret-fingerprint').textContent).toBe('f'.repeat(64))
    expect(details.getByTestId('build-approval-number').textContent).toBe('914')
    expect(within(said).getByRole('link', { name: 'Open the pull request' })).toHaveAttribute('href', 'https://github.com/acme/gitops/pull/9')
    expect(onApproved).toHaveBeenCalledTimes(1)
    // On now: nothing is left to say yes to, and what was approved stays there to compare.
    expect(screen.queryByTestId('blueprint-approve-prod-btn')).toBeNull()
    expect(screen.queryByTestId('build-by-hand')).toBeNull()
    expect(screen.getByTestId('build-image-digest').textContent).toBe(DIGEST)
  })

  it('shows write OAuth prompt and disables prod approval when connect_app_needed is true, and says which app to connect and where', async () => {
    await drawCard({ ...SAMPLE_CARD, connection_ready: false, connect_app_needed: true })

    const warning = screen.getByTestId('blueprint-connect-app-warning')
    expect(warning.textContent).toContain('Gmail is not connected here with permission to act')
    expect(within(warning).getByRole('link', { name: 'Tools & Integrations' })).toHaveAttribute('href', '/tools?app=gmail')
    expect(screen.getByTestId('blueprint-approve-prod-btn')).toBeDisabled()
  })

  it('surfaces backend string detail and structured 409 { message, connect_app_card } detail on approve-prod error', async () => {
    api.post
      .mockRejectedValueOnce({
        status: 403,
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

    await drawCard(SAMPLE_CARD)

    fireEvent.click(screen.getByTestId('blueprint-approve-prod-btn'))
    await waitFor(() =>
      expect(screen.getByRole('alert').textContent).toContain('Self-approval is blocked'),
    )
    await waitFor(() => expect(approveButton()).toBeEnabled())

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

  it('says in plain words what is approved and what happens to the app, with nothing to type', async () => {
    await drawCard(SAMPLE_CARD)
    const words = screen.getByTestId('blueprint-approval-card').textContent ?? ''
    expect(screen.getByRole('heading').textContent).toContain('Approve the automation')
    expect(words).toContain('when shipment.received happens, it uses Gmail to send email.')
    expect(words).toContain(SAMPLE_CARD.app_rollout_says)
    expect(words).toContain('Email the customer when a parcel arrives')
    expect(words).toContain('Commit bbbbbbb')
    expect(manual().open).toBe(false)
    expect(screen.getByRole('button', { name: 'Approve automation' })).toBeEnabled()
  })

  it.each([
    ['deploys_now', 'Approve automation and deploy app'],
    ['pull_request', 'Approve automation'],
    ['needs_repository', 'Approve automation'],
  ] as const)('shows the server’s own words for %s', async (app_rollout, button) => {
    await drawCard({ ...SAMPLE_CARD, app_rollout, app_rollout_says: 'What happens to the app.' })
    expect(screen.getByTestId('blueprint-approval-card').textContent).toContain('What happens to the app.')
    expect(approveButton().textContent).toBe(button)
  })

  it('holds the button back when there is no build, says why, and looks again when asked', async () => {
    await drawCard({ ...SAMPLE_CARD, image_digest: null, build: { available: false, reason: NOTHING_SIGNED } })
    expect(screen.getByTestId('no-build-yet').textContent).toContain(NOTHING_SIGNED)
    expect(screen.getByTestId('no-build-yet').closest('[role="status"]')).not.toBeNull()
    api.get.mockResolvedValue({ blueprint: DRAFT_BLUEPRINT, approval_card: SAMPLE_CARD })
    expect(screen.getByTestId('blueprint-approve-prod-btn')).toBeDisabled()

    fireEvent.click(screen.getByRole('button', { name: 'Check again' }))
    expect(await screen.findByTestId('build-in-words')).toBeInTheDocument()
    expect(api.get).toHaveBeenCalledWith(`/api/v1/pdlc/blueprints/${BLUEPRINT_ID}`)
    expect(screen.getByTestId('blueprint-approve-prod-btn')).toBeEnabled()
    expect(api.post).not.toHaveBeenCalled()
  })

  it('offers nothing for a build that lost one of its codes', async () => {
    const broken = blueprintApprovalOfPart({ type: 'blueprint_approval@1', ...SAMPLE_CARD, build: { ...BUILD, commit_sha: 'main' } })
    expect(broken?.build).toBeNull()
    await drawCard({ ...SAMPLE_CARD, build: { ...BUILD, source_run_id: null } })
    expect(approveButton()).toBeDisabled()
  })

  it('sends what was typed by hand only from the form it was typed in', async () => {
    api.post.mockRejectedValue({ status: 422, body: { detail: 'No verified build provenance attestation found.' } })
    await drawCard({ ...SAMPLE_CARD, build: { available: false, reason: NOTHING_SIGNED } })
    const typed = `sha256:${'9'.repeat(64)}`
    fireEvent.change(screen.getByLabelText('Image digest for acme-factory-sim'), { target: { value: typed } })
    const send = within(manual()).getByRole('button', { name: 'Approve these details', hidden: true })
    expect(send).toBeDisabled()
    fireEvent.change(screen.getByLabelText('Commit SHA for acme-factory-sim'), { target: { value: COMMIT_SHA } })
    expect(screen.getByTestId('blueprint-approve-prod-btn')).toBeDisabled()
    fireEvent.click(send)
    await waitFor(() => expect(api.post).toHaveBeenCalledTimes(1))
    expect(api.post.mock.calls[0]?.[1]).toMatchObject({ image_digest: typed, commit_sha: COMMIT_SHA, source_run_id: RUN_ID })
    expect((await screen.findByRole('alert')).textContent).toContain('No verified build provenance')
  })

  it('says that somebody else has to approve, and why it is not the newest build', async () => {
    const note = 'A newer build failed or was rolled back. This one is older. Approve it only if you want that version.'
    await drawCard({ ...SAMPLE_CARD, needs_another_person: true, build: { ...BUILD, newer_build_note: note } })
    const words = screen.getByTestId('blueprint-approval-card').textContent
    expect(words).toContain('wants a second person')
    expect(words).toContain(note)
  })
})

describe('a fresh copy before anybody says yes', () => {
  const NEWER = `sha256:${'d'.repeat(64)}`
  const OLD_CHAT_CARD = { ...SAMPLE_CARD, build: undefined, viewer: undefined }

  it('asks the server when it is drawn, and holds the button until the answer is there', async () => {
    let answer: (value: unknown) => void = () => undefined
    api.get.mockReturnValue(new Promise((resolve) => { answer = resolve }))
    render(<BlueprintApprovalCard blueprintId={BLUEPRINT_ID} card={SAMPLE_CARD} />)
    expect(approveButton()).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Checking…' })).toHaveAttribute('aria-busy', 'true')
    expect(screen.queryByTestId('build-in-words')).toBeNull() // what it was on the day it was sent is not offered

    answer({ blueprint: DRAFT_BLUEPRINT, approval_card: { ...SAMPLE_CARD, build: { ...BUILD, image_digest: NEWER } } })
    await waitFor(() => expect(approveButton()).toBeEnabled())
    api.post.mockResolvedValueOnce(approvalAnswer())
    fireEvent.click(approveButton())
    await waitFor(() => expect(api.post.mock.calls[0]?.[1]).toMatchObject({ image_digest: NEWER }))
  })

  it('brings a card up to date that was saved before builds were offered', async () => {
    await drawCard(OLD_CHAT_CARD, { fresh: SAMPLE_CARD })
    expect(approveButton()).toBeEnabled()
  })

  it('does not ask for one that is on, and offers no button there', () => {
    render(<BlueprintApprovalCard blueprintId={BLUEPRINT_ID} card={{ ...APPROVED_CARD, approved_build: null, image_digest: null }} />)
    expect(api.get).not.toHaveBeenCalled()
    expect(screen.queryByTestId('blueprint-approve-prod-btn')).toBeNull()
    expect(screen.getByTestId('blueprint-approval-card').textContent).not.toMatch(/Pending|This turns on/)
    expect(screen.getByRole('button', { name: 'Check again' })).toBeEnabled()
  })

  it('shows one that was turned on by somebody else since', async () => {
    await drawCard(SAMPLE_CARD, { fresh: APPROVED_CARD })
    expect(screen.queryByTestId('blueprint-approve-prod-btn')).toBeNull()
    expect(screen.getByTestId('build-commit').textContent).toBe(COMMIT_SHA)
  })

  it('keeps what is on screen and what was typed when a later look fails', async () => {
    await drawCard(SAMPLE_CARD)
    const typed = screen.getByLabelText('Commit SHA for acme-factory-sim')
    fireEvent.change(typed, { target: { value: 'abc' } })
    api.get.mockRejectedValueOnce({ status: 503, message: 'Service Unavailable' })
    fireEvent.click(screen.getByRole('button', { name: 'Check again' }))
    expect((await screen.findByRole('alert')).textContent).toMatch(/^Could not reload\./)
    expect(screen.getByTestId('build-in-words')).toBeInTheDocument()
    expect(typed).toHaveValue('abc')
    expect(approveButton()).toBeEnabled()

    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    await waitFor(() => expect(screen.queryByRole('alert')).toBeNull())
    expect(typed).toHaveValue('abc')
  })

  it('never lets anybody approve what it could not check at all', async () => {
    api.get.mockRejectedValue({ status: 503, message: 'Service Unavailable' })
    render(<BlueprintApprovalCard blueprintId={BLUEPRINT_ID} card={SAMPLE_CARD} />)
    expect((await screen.findByRole('alert')).textContent).toMatch(/^Could not reload\./)
    expect(approveButton()).toBeDisabled()
  })

  it('shows the server’s refusal when the build changed after the look, and looks again by itself', async () => {
    await drawCard(SAMPLE_CARD)
    const reason = 'This build failed. Start a new signed release first.'
    api.get.mockResolvedValue({ blueprint: DRAFT_BLUEPRINT, approval_card: { ...SAMPLE_CARD, build: { available: false, reason } } })
    api.post.mockRejectedValueOnce({ status: 422, body: { detail: 'This build failed or was rolled back. Start a new signed release first.' } })
    fireEvent.click(approveButton())
    expect((await screen.findByRole('alert')).textContent).toContain('This build failed or was rolled back.')
    expect(screen.queryByTestId('blueprint-approved-status')).toBeNull()
    expect((await screen.findByTestId('no-build-yet')).textContent).toBe(reason)
    expect(approveButton()).toBeDisabled()
    expect(screen.getByRole('alert').textContent).toContain('This build failed or was rolled back.') // still there after the look
  })

  it('says a refusal once when the newest look gives the same reason', async () => {
    await drawCard(SAMPLE_CARD)
    const reason = 'This build failed or was rolled back. Start a new signed release first.'
    api.get.mockResolvedValue({ blueprint: DRAFT_BLUEPRINT, approval_card: { ...SAMPLE_CARD, build: { available: false, reason } } })
    api.post.mockRejectedValueOnce({ status: 422, body: { detail: reason } })
    fireEvent.click(approveButton())
    expect((await screen.findByTestId('no-build-yet')).textContent).toBe(reason)
    expect(screen.getAllByText(reason)).toHaveLength(1)
  })
})

describe('who may say yes, and what is over', () => {
  it('gives the reason in place of the button to someone who may not approve', async () => {
    const reason = 'Only an owner or admin of this workspace can approve this automation.'
    await drawCard({ ...SAMPLE_CARD, viewer: { may_approve: false, reason } })
    expect(screen.getByTestId('blueprint-may-not-approve').textContent).toBe(reason)
    expect(screen.queryByTestId('blueprint-approve-prod-btn')).toBeNull()
    expect(screen.queryByTestId('build-by-hand')).toBeNull()
  })

  it.each(['superseded', 'failed'])('promises nothing on one that is %s', async (status) => {
    const reason = 'This automation was replaced or did not work, so it cannot be approved. Make a new one.'
    await drawCard({ ...SAMPLE_CARD, status, build: { available: false, reason } })
    const words = screen.getByTestId('blueprint-approval-card').textContent
    expect(words).toContain(reason)
    expect(words).not.toContain('This turns on')
    expect(screen.queryByTestId('blueprint-approve-prod-btn')).toBeNull()
    expect(screen.queryByTestId('build-by-hand')).toBeNull()
  })

  it('says plainly, without anything to open, what is not ready', async () => {
    await drawCard({ ...SAMPLE_CARD, stg_verified: false, scorecard_verified: false, connection_ready: false, redact_fields: [] })
    expect(screen.getByTestId('blueprint-facts').textContent).toBe([
      'It was not turned on in staging yet.',
      'The checks and the review of the change have not all passed.',
      'Gmail is not connected with permission to act.',
      'No personal details were named to be hidden in the delivery receipts.',
    ].join(''))
  })

  it('keeps the link to the pull request of one that is on', () => {
    const pull_request = 'https://github.com/acme/gitops/pull/9'
    expect(blueprintApprovalOfPart({ type: 'blueprint_approval@1', ...APPROVED_CARD, pull_request })?.pull_request).toBe(pull_request)
    expect(blueprintApprovalOfPart({ type: 'blueprint_approval@1', ...APPROVED_CARD, pull_request: 'javascript:alert(1)' })?.pull_request).toBeNull()
    render(<BlueprintApprovalCard blueprintId={BLUEPRINT_ID} card={{ ...APPROVED_CARD, pull_request }} />)
    expect(screen.getByRole('link', { name: 'Open the pull request' })).toHaveAttribute('href', pull_request)
  })

  it('says that a renewal deployed nothing', async () => {
    await drawCard(SAMPLE_CARD)
    api.post.mockResolvedValueOnce(approvalAnswer({ renewed: true, promotion: { gitops_pr_url: 'https://github.com/acme/gitops/pull/9' } }))
    fireEvent.click(approveButton())
    const said = await screen.findByTestId('blueprint-approved-status')
    expect(said.textContent).toContain('Its approval was renewed, and nothing new was deployed.')
    expect(within(said).queryByRole('link')).toBeNull()
  })

  it('has no button that is wider than a phone', async () => {
    await drawCard({ ...SAMPLE_CARD, app_rollout: 'deploys_now' })
    for (const button of [approveButton(), screen.getByRole('button', { name: 'Approve these details', hidden: true })]) {
      expect(button).toHaveClass('whitespace-normal', 'max-w-full')
    }
  })
})

describe('PdlcBlueprintPanel', () => {
  it('requires explicit allowlist emails when allowlist_count > 0 and human confirmation before stage, then supports approve-prod', async () => {
    api.get.mockResolvedValueOnce({ blueprints: [DRAFT_BLUEPRINT] }).mockResolvedValue({ blueprint: DRAFT_BLUEPRINT, approval_card: SAMPLE_CARD })
    api.post
      .mockResolvedValueOnce({
        blueprint: { ...DRAFT_BLUEPRINT, status: 'awaiting_prod_approval' },
        stg_workflow_id: 'wf-stg-1',
        approval_card: SAMPLE_CARD,
      })
      .mockResolvedValueOnce(approvalAnswer({
        promotion: { gitops_pr_url: PULL_REQUEST }, approval_card: { ...APPROVED_CARD, pull_request: PULL_REQUEST },
      }))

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
    await waitFor(() => expect(within(approvalCard).getByTestId('blueprint-approve-prod-btn')).toBeEnabled())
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
    expect((await screen.findByTestId('blueprint-approved-status')).textContent).toContain('The automation is on in production.')
    expect(screen.getAllByRole('link', { name: 'Open the pull request' })).toHaveLength(1)

    // Opened again, it is the approved one: no button to approve it a second time, and nothing to look up first.
    const looks = api.get.mock.calls.length
    fireEvent.click(screen.getByRole('button', { name: 'Hide details' }))
    fireEvent.click(screen.getByRole('button', { name: 'Show details' }))
    expect(screen.queryByTestId('blueprint-approve-prod-btn')).toBeNull()
    expect(screen.getByTestId('build-image-digest').textContent).toBe(DIGEST)
    expect(screen.getByRole('link', { name: 'Open the pull request' })).toHaveAttribute('href', PULL_REQUEST)
    expect(api.get).toHaveBeenCalledTimes(looks)
  })

  it('tells people who may not approve who can, once, in place of the buttons, and goes by the server’s word', async () => {
    const reason = 'Only an owner or admin of this workspace can approve this automation.'
    const second = { ...DRAFT_BLUEPRINT, id: '55555555-5555-4555-8555-555555555555', status: 'staged' }
    api.get.mockResolvedValue({ blueprints: [DRAFT_BLUEPRINT, second], viewer: { may_approve: false, reason } })
    render(<PdlcBlueprintPanel appId={APP_ID} appName="Factory Sim" canManage />)
    expect((await screen.findByTestId('who-can-approve')).textContent).toBe(reason)
    expect(screen.queryByRole('button', { name: /^Review/ })).toBeNull()
    cleanup()

    api.get.mockResolvedValue({ blueprints: [{ ...second, status: 'active' }], viewer: { may_approve: false, reason } })
    render(<PdlcBlueprintPanel appId={APP_ID} appName="Factory Sim" canManage={false} />)
    await screen.findByText('shipment.received')
    expect(screen.queryByTestId('who-can-approve')).toBeNull() // nothing is left to approve
    cleanup()

    api.get.mockResolvedValue({ blueprints: [second], viewer: { may_approve: true, reason: null } })
    render(<PdlcBlueprintPanel appId={APP_ID} appName="Factory Sim" canManage={false} />)
    expect(await screen.findByRole('button', { name: 'Review approval' })).toBeEnabled()
    expect(screen.queryByTestId('who-can-approve')).toBeNull()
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
    await waitFor(() => expect(screen.getByRole('button', { name: 'Review approval' })).toBeInTheDocument())

    fireEvent.click(screen.getByRole('button', { name: 'Review approval' }))
    expect(screen.getByRole('status').textContent).toBe('Loading this approval…')
    await waitFor(() =>
      expect(api.get).toHaveBeenCalledWith(`/api/v1/pdlc/blueprints/${encodeURIComponent(BLUEPRINT_ID)}`),
    )
    expect(await screen.findByTestId('blueprint-connect-app-warning')).toBeInTheDocument()
    expect(screen.getByTestId('blueprint-approve-prod-btn')).toBeDisabled()
  })
})
