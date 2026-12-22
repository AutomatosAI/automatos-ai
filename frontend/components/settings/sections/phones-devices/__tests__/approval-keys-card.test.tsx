/**
 * PRD-316 §4.2, §11.5 — a person's approval keys in Settings: drawn only where they are used, added with a passkey
 * that proves itself, and removed.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, screen, waitFor } from '@testing-library/react'

const { api } = vi.hoisted(() => ({ api: { get: vi.fn(), post: vi.fn(), delete: vi.fn() } }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (action: unknown) => action }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspaceOptional: () => ({ workspace: { id: 'ws' } }) }))

import { CREDENTIAL, SITE, challengeBytes, stubPasskeys, withQueries } from '@/components/changes/__tests__/helpers'
import type { ApproverKey, ApproverKeys } from '@/lib/api/changes'
import { fromBase64Url, keyIdOf, statementChallenge } from '@/lib/changes/passkeys'
import { ApprovalKeysCard } from '../approval-keys-card'

const KEY: ApproverKey = {
  id: 'k-1', keyid: 'pk-3f', credential_id: 'BQYH', name: 'Work laptop', synced: false, public_key: 'AAEC', subject: 'user:12',
  created_at: '2026-12-01T09:00:00Z', last_used_at: null, known_to: ['prod-eu-1'],
}
const MINE: ApproverKeys = { keys: [KEY], executors: ['prod-eu-1'], site: SITE, now: 1_797_940_000, workspace: 'ws-1', subject: 'user:12' }
const press = (name: string) => fireEvent.click(screen.getByRole('button', { name }))

function show(over: Partial<ApproverKeys> = {}, readOnly = false) {
  api.get.mockResolvedValue({ ...MINE, ...over })
  return withQueries(<ApprovalKeysCard readOnly={readOnly} />)
}
const settled = () => waitFor(() => expect(api.get).toHaveBeenCalledWith('/api/v1/approver-keys'))
let passkey: ReturnType<typeof stubPasskeys>

beforeEach(() => { passkey = stubPasskeys(KEY.public_key) })
afterEach(() => { cleanup(); vi.clearAllMocks(); vi.unstubAllGlobals() })

describe('when the card is drawn', () => {
  it('is not, where no Executor is connected and the person has no key', async () => {
    const { container } = show({ keys: [], executors: [] })
    await settled()
    expect(container).toBeEmptyDOMElement()
  })

  it('is not, for a sign-in that is not a person', async () => {
    api.get.mockRejectedValue(Object.assign(new Error('no'), { status: 403 }))
    const { container } = withQueries(<ApprovalKeysCard readOnly={false} />)
    await settled()
    await waitFor(() => expect(container).toBeEmptyDOMElement())
  })

  it('says so when the keys could not be read, and reads again', async () => {
    api.get.mockRejectedValueOnce(Object.assign(new Error('no'), { status: 500 })).mockResolvedValue(MINE)
    withQueries(<ApprovalKeysCard readOnly={false} />)
    await screen.findByText('Could not load your approval keys.')
    press('Try again')
    expect(await screen.findByText('Work laptop')).toBeInTheDocument()
  })
})

describe('a key', () => {
  it('says what it is and who knows it, and gives no lines to copy again', async () => {
    show({ executors: ['prod-eu-1', 'prod-us-1'] })
    const item = await screen.findByTestId('approval-key-pk-3f')
    expect(item).toHaveTextContent('Added 1 Dec 2026 · Never used · Stays on one device')
    expect(item).toHaveTextContent('Not in the configuration of prod-us-1 yet')
    expect(item).toHaveTextContent('Key id pk-3f')
    expect(item).toHaveTextContent('If they were lost, remove this key and add a new one.')
    expect(item).not.toHaveTextContent('public_key')
  })

  it('is removed only after the question is answered', async () => {
    api.delete.mockResolvedValue({ removed: KEY.keyid })
    show()
    await screen.findByText('Work laptop')
    press('Remove Work laptop')
    expect(api.delete).not.toHaveBeenCalled()
    expect(screen.getByText(/Take its lines out of the Executor’s configuration too/)).toBeInTheDocument()
    press('Remove')
    await waitFor(() => expect(api.delete).toHaveBeenCalledWith('/api/v1/approver-keys/k-1'))
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  })

  it('cannot be changed while the section is read-only', async () => {
    show({}, true)
    await screen.findByText('Work laptop')
    expect(screen.queryByRole('button', { name: /Remove|Add/ })).toBeNull()
  })
})

describe('adding one', () => {
  async function made(name = ' Phone ') {
    show()
    await screen.findByText('Work laptop')
    press('Add an approval key')
    fireEvent.change(screen.getByLabelText('Name'), { target: { value: name } })
    press('Make the passkey')
  }

  it('makes a passkey, then has it sign who it is for, and shows the lines to pass on', async () => {
    const keyid = await keyIdOf(KEY.public_key)
    api.post.mockResolvedValue({ key: { ...KEY, id: 'k-2', keyid, name: 'Phone', known_to: [] } })
    await made()
    fireEvent.click(await screen.findByRole('button', { name: 'Use it and add it' }))
    expect(await screen.findByText('One more step: tell the Executor')).toBeInTheDocument()
    for (const line of ['[[approvers]]', `keyid = "${keyid}"`, 'subject = "user:12"', 'type = "passkey"', 'public_key = "AAEC"', 'max_risk = "low"', `site = "${SITE}"`]) {
      expect(screen.getByRole('dialog')).toHaveTextContent(line)
    }

    const [address, body] = api.post.mock.calls[0]
    expect(address).toBe('/api/v1/approver-keys')
    expect(body).toMatchObject({ name: 'Phone', public_key: KEY.public_key, credential_id: CREDENTIAL })
    expect(body.issued_at).toBeGreaterThanOrEqual(MINE.now)
    const statement = { workspace: 'ws-1', subject: 'user:12', publicKey: KEY.public_key, name: 'Phone', issuedAt: body.issued_at }
    expect(challengeBytes(passkey.get.mock.calls[0][0])).toEqual(await statementChallenge(statement))

    const [{ publicKey: options }] = passkey.create.mock.calls[0]
    expect(options?.authenticatorSelection?.userVerification).toBe('required')
    expect(options?.excludeCredentials?.map((one) => new Uint8Array(one.id as ArrayBuffer))).toEqual([fromBase64Url(KEY.credential_id)])
  })

  it.each([
    ['another key', { public_key: 'AAED' }],
    ['another id for it', { keyid: 'pk-other' }],
  ])('gives nobody lines to pass on when the server answers with %s', async (_name, over) => {
    api.post.mockResolvedValue({ key: { ...KEY, keyid: await keyIdOf(KEY.public_key), ...over } })
    await made()
    fireEvent.click(await screen.findByRole('button', { name: 'Use it and add it' }))
    expect(await screen.findByText(/a different key from the one your device made/)).toBeInTheDocument()
    expect(screen.queryByText(/\[\[approvers\]\]/)).toBeNull()
  })

  it('adds no key for somebody the server words as more than a person', async () => {
    api.get.mockResolvedValue({ ...MINE, subject: 'user:12"\nmax_risk = "high' })
    withQueries(<ApprovalKeysCard readOnly={false} />)
    await screen.findByText('Work laptop')
    press('Add an approval key')
    fireEvent.change(screen.getByLabelText('Name'), { target: { value: 'Phone' } })
    press('Make the passkey')
    fireEvent.click(await screen.findByRole('button', { name: 'Use it and add it' }))
    expect(await screen.findByText(/did not say who this key is for/)).toBeInTheDocument()
    expect(api.post).not.toHaveBeenCalled()
  })

  it('needs a name', async () => {
    await made('  ')
    expect(await screen.findByText('Give the key a name.')).toBeInTheDocument()
    expect(passkey.create).not.toHaveBeenCalled()
  })

  it('says so when this device already holds one', async () => {
    passkey.create.mockRejectedValueOnce(new DOMException('held', 'InvalidStateError'))
    await made()
    expect(await screen.findByText('This device already holds one of your approval keys.')).toBeInTheDocument()
    expect(api.post).not.toHaveBeenCalled()
  })

  it('is not offered at another address than the one the keys belong to', async () => {
    show({ site: 'https://automatos.example' })
    expect(await screen.findByText(/belong to https:\/\/automatos\.example/)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Add an approval key' })).toBeNull()
  })
})
