/** PRD-316 — the shared example change, an API that answers with it, and a passkey, for the web tests. */
import { webcrypto } from 'node:crypto'
import { readFileSync } from 'node:fs'
import path from 'node:path'
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render } from '@testing-library/react'
import { vi } from 'vitest'

import type { ChangeDetail, ChangeSummary, ChangeTemplate, SigningPart } from '@/lib/api/changes'
import { fromBase64Url } from '@/lib/changes/passkeys'

export const EXAMPLES = JSON.parse(readFileSync(
  path.resolve(__dirname, '../../../../orchestrator/tests/fixtures/signed_approvals/examples.json'), 'utf8'))
const { fields } = EXAMPLES.grant
const { document } = EXAMPLES.proposal

export const CHANGE_ID = '5f0c1c5e-0000-4000-8000-000000000001'
export const SITE = window.location.origin
export const CREDENTIAL = 'AQIDBA'

export const SUMMARY: ChangeSummary = {
  id: CHANGE_ID, task_id: 142, state: 'drafted',
  asked: {
    ticket: document.ticket, option: document.option, template: document.template, params: document.params,
    resource: document.target.resource, paths: document.target.paths, pass_if: document.verify.pass_if,
    window_seconds: document.verify.window_seconds, blast_radius: document.blast_radius,
  },
  asked_by: { agent: 'Scout', person: null },
  executor: { id: fields.audience, last_seen_at: '2026-12-22T14:03:00Z', quiet: false, paused: false },
  risk: 'low', hash: EXAMPLES.proposal.hash, approval_grant_id: 77, signatures: [], signers_needed: 1, approval_ends_at: null,
  collected: false,
  outcome: { code: null, detail: null },
  history: [
    { state: 'requested', at: '2026-12-22T14:00:00Z', by: 'agent:12', name: null, code: null, detail: null },
    { state: 'drafted', at: '2026-12-22T14:03:00Z', by: 'module:executor', name: null, code: null, detail: null },
  ],
  created_at: '2026-12-22T14:00:00Z',
}

export const SIGNING: SigningPart = {
  why_not: null, site: SITE, payload: null, grant_id: fields.grant_id, audience: fields.audience, approver: fields.approver,
  now: fields.issued_at, lifetime_seconds: fields.expires_at - fields.issued_at,
  keys: [{ keyid: 'pk-mine', credential_id: CREDENTIAL, name: 'Work laptop', problem: null }],
}

export const DETAIL: ChangeDetail = { ...SUMMARY, document: EXAMPLES.proposal.text, signing: SIGNING }

export const TEMPLATE: ChangeTemplate = {
  name: 'scale-service', risk: 'low', resources: ['acme/payments'], path_globs: ['deploy/*.yaml'],
  params: [{ name: 'service', type: 'enum', values: ['payments-api', 'ledger'] }, { name: 'replicas', type: 'int', min: 2, max: 20 }],
  pass_if: { ops: ['<'], threshold_min: '0.001', threshold_max: '0.05' }, window_seconds: { min: 300, max: 3_600 },
}
export const EXECUTOR = { ...SUMMARY.executor, templates: [TEMPLATE] }

export function withQueries(children: ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  return render(<QueryClientProvider client={client}>{children}</QueryClientProvider>)
}

/** A browser with passkeys: `get` answers as the passkey `CREDENTIAL` would, `create` with the shared example's key. */
export function stubPasskeys(publicKey = 'AAEC') {
  const bytes = (...values: number[]) => new Uint8Array(values).buffer
  const get = vi.fn(async (_options: CredentialRequestOptions) => ({
    rawId: fromBase64Url(CREDENTIAL).buffer,
    response: { signature: bytes(1), authenticatorData: bytes(2), clientDataJSON: bytes(3) },
  }))
  const create = vi.fn(async (_options: CredentialCreationOptions) => ({
    rawId: fromBase64Url(CREDENTIAL).buffer,
    response: { getPublicKey: () => Uint8Array.from(atob(publicKey), (letter) => letter.charCodeAt(0)).buffer, getPublicKeyAlgorithm: () => -7 },
  }))
  vi.stubGlobal('isSecureContext', true)
  vi.stubGlobal('PublicKeyCredential', class {})
  if (!globalThis.crypto?.subtle) vi.stubGlobal('crypto', webcrypto)
  Object.defineProperty(window.navigator, 'credentials', { configurable: true, value: { get, create } })
  return { get, create }
}

export const challengeBytes = (options: CredentialRequestOptions): Uint8Array =>
  new Uint8Array(options.publicKey?.challenge as ArrayBuffer)
