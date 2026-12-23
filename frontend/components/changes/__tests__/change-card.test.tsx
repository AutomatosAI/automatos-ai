/**
 * PRD-316 §4.3, §7 — a change on its ticket: read here, hashed here, and signed only when both match.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'

import type { ChangeDetail, ChangeSummary } from '@/lib/api/changes'
import { HASH_DIFFERS, challengeOf } from '@/lib/changes/approval'
import { openAt } from '@/lib/changes/passkeys'

const { api, toast, host } = vi.hoisted(() => ({
  api: { get: vi.fn(), post: vi.fn(), delete: vi.fn() },
  toast: { success: vi.fn(), warning: vi.fn(), error: vi.fn() },
  host: { role: 'owner' as string },
}))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspaceOptional: () => ({ workspace: { id: 'ws', role: host.role }, isLoading: false, canEdit: host.role !== 'viewer' }),
}))

import { ChangeCard } from '../change-card'
import { CHANGE_ID, DETAIL, EXAMPLES, SIGNING, SUMMARY, challengeBytes, stubPasskeys, withQueries } from './helpers'

const SIGN = { name: 'Sign and approve' }
const NO = 'Declined. Nothing was applied.'
const LATE = 'The approval was taken back after the Executor had collected it, so the change may still be applied.'
let passkey: ReturnType<typeof stubPasskeys>

function show(over: Partial<ChangeDetail> = {}, opened = false) {
  const detail = { ...DETAIL, ...over }
  api.get.mockResolvedValue({ change: detail })
  const { document: _document, signing: _signing, ...summary } = detail
  return withQueries(<ChangeCard change={summary as ChangeSummary} opened={opened} />)
}
const step = (state: ChangeSummary['state']) => ({ ...SUMMARY.history[0], state })

beforeEach(() => { passkey = stubPasskeys(); host.role = 'owner' })
afterEach(() => { cleanup(); vi.clearAllMocks(); vi.unstubAllGlobals() })

describe('a change that waits for a signature', () => {
  it('opens for an approver with every part of it, the undo and the record included', async () => {
    show()
    const facts = await screen.findByTestId('change-facts')
    const { document } = EXAMPLES.proposal
    for (const text of [document.target.resource, ...document.target.paths, document.blast_radius, document.verify.query, document.verify.pass_if]) {
      expect(within(facts).getAllByText(text, { exact: false }).length).toBeGreaterThan(0)
    }
    const [change, undo] = screen.getAllByTestId('change-diff')
    expect(change).toHaveTextContent('Removed: -replicas: 4')
    expect(change).toHaveTextContent('Added: +replicas: 12')
    expect(undo).toHaveTextContent('Added: +replicas: 4')
    expect(JSON.parse(screen.getByTestId('change-record').textContent ?? '')).toEqual(document)
    for (const text of [EXAMPLES.proposal.hash, document.change.patch, document.rollback.patch]) expect(facts).toHaveTextContent(text)
  })

  it('sends the approval of the change on the page, over which the passkey was asked', async () => {
    api.post.mockResolvedValue({ change: { ...SUMMARY, state: 'signed' } })
    show()
    fireEvent.click(await screen.findByRole('button', SIGN))
    await waitFor(() => expect(toast.success).toHaveBeenCalledWith('Signed. The Executor applies it on its next pass.'))
    const [address, body] = api.post.mock.calls[0]
    expect(address).toBe(`/api/v1/changes/${CHANGE_ID}/sign`)
    expect(body).toMatchObject({ keyid: 'pk-mine', sig: 'AQ==', authenticator_data: 'Ag==', client_data_json: 'Aw==' })
    expect(JSON.parse(body.payload)).toMatchObject({ proposal_hash: EXAMPLES.proposal.hash, grant_id: SIGNING.grant_id, approver: SIGNING.approver })
    const [options] = passkey.get.mock.calls[0]
    expect(challengeBytes(options)).toEqual(await challengeOf(body.payload))
    expect(options.publicKey?.userVerification).toBe('required')
  })

  it('has nothing to press when the document is not the one the server named', async () => {
    show({ hash: `sha256:${'0'.repeat(64)}` })
    expect(await screen.findByText(HASH_DIFFERS)).toBeInTheDocument()
    expect(screen.queryByRole('button', SIGN)).toBeNull()
    expect(screen.queryByTestId('change-facts')).toBeNull()
  })

  it('says so and sends nothing when the person closes the passkey prompt', async () => {
    passkey.get.mockRejectedValueOnce(new DOMException('no', 'NotAllowedError'))
    show()
    fireEvent.click(await screen.findByRole('button', SIGN))
    expect(await screen.findByText(/The passkey was not used/)).toBeInTheDocument()
    expect(api.post).not.toHaveBeenCalled()
  })

  it("shows the server's words when it refuses the signature", async () => {
    api.post.mockRejectedValue(Object.assign(new Error('HTTP 409'), { status: 409, body: { detail: 'This change was decided a moment ago. Open it again.' } }))
    show()
    fireEvent.click(await screen.findByRole('button', SIGN))
    expect(await screen.findByText('This change was decided a moment ago. Open it again.')).toBeInTheDocument()
  })

  it('names the Executor the approval is for', async () => {
    show()
    expect(await screen.findByText(new RegExp(`for the Executor ${SIGNING.audience}, and nothing else`))).toBeInTheDocument()
  })

  it('keeps every character of the change where it was written', async () => {
    show()
    const [change] = await screen.findAllByTestId('change-diff')
    for (const part of [...change.children, screen.getByTestId('change-record')]) expect(part.className).toContain('bidi-override')
  })

  it('declines', async () => {
    api.post.mockResolvedValue({ change: { ...SUMMARY, state: 'declined', outcome: { code: null, detail: NO } } })
    show()
    fireEvent.click(await screen.findByRole('button', { name: 'Decline' }))
    await waitFor(() => expect(toast.success).toHaveBeenCalledWith(NO))
    expect(api.post).toHaveBeenCalledWith(`/api/v1/changes/${CHANGE_ID}/decline`)
  })
})

describe('who cannot sign, and why', () => {
  it.each([
    ['the reason the server gave', { why_not: 'You asked for this change, and it is medium risk, so someone else has to approve it.' }, /someone else has to approve it/],
    ['a page at another address', { site: 'https://automatos.example' }, openAt('https://automatos.example')],
    ['no key yet', { keys: [] }, /You need an approval key to sign/],
    ['a key the Executor does not know', { keys: [{ ...SIGNING.keys[0], problem: 'The Executor does not know this key yet.' }] }, /Work laptop: The Executor does not know this key yet/],
  ])('%s', async (_name, over, text) => {
    show({ signing: { ...SIGNING, ...over } })
    expect(await screen.findByText(text)).toBeInTheDocument()
    expect(screen.queryByRole('button', SIGN)).toBeNull()
    expect(screen.getByRole('button', { name: 'Decline' })).toBeInTheDocument()
  })

  it('a browser with no passkeys', async () => {
    vi.stubGlobal('isSecureContext', false)
    show()
    expect(await screen.findByText(/Signing needs a secure page/)).toBeInTheDocument()
    expect(screen.queryByRole('button', SIGN)).toBeNull()
  })

  it.each(['member', 'viewer'])('a %s reads it, with no button that answers it', async (role) => {
    host.role = role
    show({ signing: null })
    expect(screen.queryByTestId('change-facts')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Read the change' }))
    expect(await screen.findByTestId('change-facts')).toBeInTheDocument()
    expect(screen.getByText(/An owner, admin or editor of this workspace can sign/)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Sign|Decline/ })).toBeNull()
  })
})

describe('what the ticket says', () => {
  const quiet = { ...SUMMARY.executor, quiet: true }
  it.each<[string, Partial<ChangeDetail>, RegExp]>([
    ['the Executor has gone quiet', { executor: quiet }, /has not been in touch since 22 Dec/],
    ['one of two has signed', { signers_needed: 2, signatures: [{ keyid: 'pk-1', name: 'Maya', at: '' }] }, /Maya signed\. It still needs one more person/],
    ['the values were outside the limits', { state: 'refused', hash: null, outcome: { code: 'params_out_of_bounds', detail: 'replicas must be from 2 to 20' } }, /Nothing was drafted/],
    ['the repository moved', { state: 'refused', history: [step('signed')], outcome: { code: 'target_state_changed', detail: null } }, /The repository changed after you approved this\. Nothing was applied\./],
    ['the check failed', { state: 'rolled_back', history: [step('signed')], outcome: { code: null, detail: 'errors were 0.07, over 0.01' } }, /the change was undone/],
    ['nobody has signed yet', {}, /The exact change is written\. It needs one signature\./],
    ['two people have to sign', { signers_needed: 2 }, /It needs the signatures of 2 people\./],
    ['the Executor found its time had run out', { state: 'refused', history: [step('signed')], outcome: { code: 'expired', detail: null } }, /Not applied in time\. Nothing was changed\./],
  ])('%s', (_name, over, text) => {
    show(over)
    expect(screen.getByTestId('change-card')).toHaveTextContent(text)
    if (over.outcome?.detail) expect(screen.getByText(over.outcome.detail)).toBeInTheDocument()
  })

  it.each<[string, Partial<ChangeDetail>]>([
    ['a person took it back late', { state: 'declined', collected: true, history: [step('signed')], outcome: { code: null, detail: LATE } }],
    ['nobody signed it', { state: 'expired', outcome: { code: null, detail: 'Nobody signed this change in time.' } }],
  ])("says how it ended in core's words, once, when %s", (_name, over) => {
    show(over)
    expect(screen.getAllByText(over.outcome?.detail ?? '')).toHaveLength(1)
  })

  it('does not blame a quiet Executor once a change has ended', () => {
    show({ state: 'verified', executor: quiet })
    expect(screen.queryByText(/has not been in touch/)).toBeNull()
  })

  it.each<[string, Partial<ChangeDetail>]>([
    ['it ran out of time', { state: 'expired' }],
    ['the Executor found its time had run out', { state: 'refused', history: [step('signed')], outcome: { code: 'expired', detail: null } }],
    ['the repository moved', { state: 'refused', history: [step('signed')], outcome: { code: 'target_state_changed', detail: null } }],
  ])('asks for the same change again when %s', async (_name, over) => {
    api.post.mockResolvedValue({ change: SUMMARY })
    show(over)
    fireEvent.click(screen.getByRole('button', { name: 'Draft again' }))
    await waitFor(() => expect(api.post).toHaveBeenCalled())
    const { ticket: _ticket, option: _option, ...asked } = SUMMARY.asked
    expect(api.post).toHaveBeenCalledWith('/api/v1/changes', { ...asked, task_id: 142, executor_id: SUMMARY.executor.id })
  })

  it('offers to take back a signed change', () => {
    show({ state: 'signed', signing: null, history: [step('signed')], approval_ends_at: 1797940000 })
    expect(screen.getByRole('button', { name: 'Take back the approval' })).toBeInTheDocument()
  })

  it('warns when the approval was taken back after the Executor had it', async () => {
    api.post.mockResolvedValue({ change: { ...SUMMARY, state: 'declined', collected: true, outcome: { code: null, detail: LATE } } })
    show({ state: 'signed', signing: null, history: [step('signed')], approval_ends_at: 1797940000 })
    fireEvent.click(screen.getByRole('button', { name: 'Take back the approval' }))
    await waitFor(() => expect(toast.warning).toHaveBeenCalledWith(LATE))
    expect(toast.success).not.toHaveBeenCalled()
  })
})
