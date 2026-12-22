/**
 * PRD-316 §4.3 — the browser writes the same bytes as core and the Executor.
 *
 * The examples are the one file all three are tested against. A change to any of them is a change to the contract.
 */
import { createPublicKey, verify, webcrypto } from 'node:crypto'
import { readFileSync } from 'node:fs'
import path from 'node:path'
import { beforeAll, describe, expect, it, vi } from 'vitest'

import { HASH_DIFFERS, OTHER_APPROVAL, approvalText, challengeOf, readChange } from '../approval'
import type { ApprovalTerms } from '../approval'
import { CanonicalError, canonicalText, domainHash, readCanonical } from '../canonical'
import type { Json } from '../canonical'
import { keyIdOf, statementChallenge, toBase64Url } from '../passkeys'

const EXAMPLES = JSON.parse(readFileSync(
  path.resolve(__dirname, '../../../../orchestrator/tests/fixtures/signed_approvals/examples.json'), 'utf8'))
const { fields } = EXAMPLES.grant
const TERMS: ApprovalTerms = {
  grant_id: fields.grant_id, audience: fields.audience, approver: fields.approver, now: fields.issued_at,
  lifetime_seconds: 3_600, payload: null,
}

beforeAll(() => { if (!globalThis.crypto?.subtle) vi.stubGlobal('crypto', webcrypto) })

describe('the canonical form', () => {
  it.each(EXAMPLES.canonical.accepted as { name: string; value: Json; text: string; hash: string }[])(
    'writes $name as the shared text, with the shared hash', async ({ value, text, hash }) => {
      expect(canonicalText(value)).toBe(text)
      expect(await domainHash(EXAMPLES.canonical.domain, value)).toBe(hash)
      expect(readCanonical(text)).toEqual(value)
    })

  it.each(EXAMPLES.canonical.refused as { name: string; text: string }[])('refuses $name', ({ text }) => {
    expect(() => readCanonical(text)).toThrow(CanonicalError)
  })

  it('refuses a text that is not exactly its own canonical form', () => {
    for (const text of ['{"b":1,"a":2}', '{ "a":1}', '{"a":1,"a":1}', '{"a":1.0}', '{"a":-0}', '"\\u0061"', '']) {
      expect(() => readCanonical(text), text).toThrow(CanonicalError)
    }
  })
})

describe('the change on the page', () => {
  it('has the shared hash, worked out here', async () => {
    const read = await readChange(EXAMPLES.proposal.text, EXAMPLES.proposal.hash)
    expect(read.hash).toBe(EXAMPLES.proposal.hash)
    expect(read.document).toEqual(EXAMPLES.proposal.document)
  })

  it('cannot be signed when the server names another hash, or when a field would not be shown', async () => {
    await expect(readChange(EXAMPLES.proposal.text, `sha256:${'0'.repeat(64)}`)).rejects.toThrow(HASH_DIFFERS)
    await expect(readChange(EXAMPLES.proposal.text, null)).rejects.toThrow(HASH_DIFFERS)
    for (const extra of [{ note: 'also restart the ledger' }, { target: { ...EXAMPLES.proposal.document.target, also: 'x' } }]) {
      const text = canonicalText({ ...EXAMPLES.proposal.document, ...extra })
      await expect(readChange(text, EXAMPLES.proposal.hash)).rejects.toThrow('cannot show')
    }
  })
})

describe('the approval', () => {
  it('is the shared text, and its challenge the shared one', async () => {
    const payload = approvalText(fields.proposal_hash, TERMS, 0)
    expect(payload).toBe(EXAMPLES.grant.payload)
    expect(toBase64Url(await challengeOf(payload))).toBe(EXAMPLES.grant.challenge)
  })

  it('is what the shared passkey signed', async () => {
    const { public_key: spki, signature } = EXAMPLES.passkey
    const clientData = Buffer.from(signature.client_data_json, 'base64')
    const covered = Buffer.concat([
      Buffer.from(signature.authenticator_data, 'base64'), Buffer.from(await webcrypto.subtle.digest('SHA-256', clientData))])
    const key = createPublicKey({ key: Buffer.from(spki, 'base64'), format: 'der', type: 'spki' })
    expect(verify('sha256', covered, key, Buffer.from(signature.sig, 'base64'))).toBe(true)
    expect(JSON.parse(clientData.toString()).challenge).toBe(toBase64Url(await challengeOf(EXAMPLES.grant.payload)))
  })

  it('starts at the server’s time plus how long the page was open, and lives at most an hour', () => {
    const said = JSON.parse(approvalText(fields.proposal_hash, { ...TERMS, lifetime_seconds: 9_999 }, 42.7))
    expect([said.issued_at - TERMS.now, said.expires_at - said.issued_at]).toEqual([42, 3_600])
    expect(JSON.parse(approvalText(fields.proposal_hash, { ...TERMS, lifetime_seconds: 60 }, -5)).expires_at).toBe(TERMS.now + 60)
  })

  it('is the first person’s own text for the second, when it approves the change on this page', () => {
    const second = { ...TERMS, approver: 'user:99', payload: EXAMPLES.grant.payload }
    expect(approvalText(fields.proposal_hash, second, 500)).toBe(EXAMPLES.grant.payload)
    expect(() => approvalText(`sha256:${'0'.repeat(64)}`, second, 0)).toThrow(OTHER_APPROVAL)
    expect(() => approvalText(fields.proposal_hash, { ...second, grant_id: 'chg-other' }, 0)).toThrow(OTHER_APPROVAL)
    expect(() => approvalText(fields.proposal_hash, { ...second, audience: 'staging' }, 0)).toThrow(OTHER_APPROVAL)
  })
})

describe('a new key', () => {
  it('has the shared id, worked out here', async () => {
    expect(await keyIdOf(EXAMPLES.passkey.public_key)).toBe(EXAMPLES.passkey.keyid)
  })

  it('signs the shared statement', async () => {
    const { statement, challenge } = EXAMPLES.approver_key
    expect(toBase64Url(await statementChallenge({
      workspace: statement.workspace, subject: statement.subject, publicKey: statement.public_key, name: statement.name,
      issuedAt: statement.issued_at,
    }))).toBe(challenge)
  })
})
