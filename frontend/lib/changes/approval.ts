/**
 * PRD-316 §4.3, §11.4 — what a person signs, built in the browser from the document it shows.
 *
 * The hash in the approval is worked out here from the document on the screen, never taken from the server.
 * `readChange` refuses a document whose hash is not the one the server gave, and one with a field this page would
 * not show, so the button cannot sign what the person did not see.
 */
import { CanonicalError, canonicalText, domainHash, isObject, readCanonical, sha256, utf8 } from './canonical'
import type { Json, JsonObject } from './canonical'

export const PAYLOAD_TYPE = 'application/vnd.automatos.grant+json'
export const APPROVAL_SCHEMA = 'automatos.grant.v1'
export const DOCUMENT_SCHEMA = 'automatos.fix-proposal.v1'
export const MAX_LIFETIME_SECONDS = 3_600

export type Risk = 'low' | 'medium' | 'high'

export interface ChangePatch {
  readonly patch: string
  readonly rendered: string
}

/** The exact change, as the Executor wrote it. */
export interface ChangeDocument {
  readonly schema: string
  readonly ticket: string
  readonly option: string
  readonly proposed_by: string
  readonly template: string
  readonly params: Readonly<Record<string, string | number>>
  readonly target: { readonly adapter: string; readonly resource: string; readonly paths: readonly string[]; readonly expects: string }
  readonly change: ChangePatch
  readonly rollback: ChangePatch
  readonly verify: { readonly query: string; readonly pass_if: string; readonly window_seconds: number }
  readonly risk: Risk
  readonly blast_radius: string
}

/** A checked document and the hash worked out from it here. */
export interface ReadChange {
  readonly document: ChangeDocument
  readonly hash: string
}

/** What the server says this person's approval must name. */
export interface ApprovalTerms {
  readonly grant_id: string
  readonly audience: string
  readonly approver: string
  /** The server's clock when it answered, in Unix seconds. */
  readonly now: number
  readonly lifetime_seconds: number
  /** What the first person signed, for the second to sign too. */
  readonly payload: string | null
}

const SHOWN: Readonly<Record<string, readonly string[]>> = {
  '': ['blast_radius', 'change', 'option', 'params', 'proposed_by', 'risk', 'rollback', 'schema', 'target', 'template',
    'ticket', 'verify'],
  target: ['adapter', 'expects', 'paths', 'resource'],
  change: ['patch', 'rendered'],
  rollback: ['patch', 'rendered'],
  verify: ['pass_if', 'query', 'window_seconds'],
}
const NOT_SHOWN = 'This change holds something this page cannot show, so it cannot be signed here.'
export const HASH_DIFFERS = 'The change on this page is not the one the server named. Do not sign it; reload the page.'
export const OTHER_APPROVAL = 'The first signature is for a different change. Do not sign it; reload the page.'

function hasOnlyShownFields(document: JsonObject): boolean {
  return Object.entries(SHOWN).every(([part, names]) => {
    const value = part === '' ? document : document[part]
    return isObject(value) && Object.keys(value).sort().join() === names.join()
  })
}

/** The document `text` holds, once its hash is worked out here and is the one the server gave. */
export async function readChange(text: string, serverHash: string | null): Promise<ReadChange> {
  const value: Json = readCanonical(text)
  if (!isObject(value) || value.schema !== DOCUMENT_SCHEMA || !hasOnlyShownFields(value)) throw new CanonicalError(NOT_SHOWN)
  const hash = await domainHash(DOCUMENT_SCHEMA, value)
  if (hash !== serverHash) throw new CanonicalError(HASH_DIFFERS)
  return { document: value as unknown as ChangeDocument, hash }
}

function sameApproval(payload: string, hash: string, terms: ApprovalTerms): boolean {
  const value = readCanonical(payload)
  return isObject(value) && value.schema === APPROVAL_SCHEMA && value.kind === 'standard' && value.proposal_hash === hash
    && value.grant_id === terms.grant_id && value.audience === terms.audience
}

/**
 * The approval's exact text. A second person signs the first person's text, once it is checked to approve the
 * change on this page. `elapsedSeconds` is how long ago the server answered, so this device's clock is not used.
 */
export function approvalText(hash: string, terms: ApprovalTerms, elapsedSeconds: number): string {
  if (terms.payload !== null) {
    if (!sameApproval(terms.payload, hash, terms)) throw new CanonicalError(OTHER_APPROVAL)
    return terms.payload
  }
  const issued = terms.now + Math.max(0, Math.floor(elapsedSeconds))
  return canonicalText({
    schema: APPROVAL_SCHEMA, kind: 'standard', grant_id: terms.grant_id, proposal_hash: hash, audience: terms.audience,
    approver: terms.approver, issued_at: issued, expires_at: issued + Math.min(terms.lifetime_seconds, MAX_LIFETIME_SECONDS),
  })
}

/** What the passkey is asked to sign: SHA-256 over DSSE's encoding of the approval's text. */
export async function challengeOf(payload: string): Promise<Uint8Array> {
  const body = utf8(payload)
  const head = utf8(`DSSEv1 ${utf8(PAYLOAD_TYPE).length} ${PAYLOAD_TYPE} ${body.length} `)
  const bytes = new Uint8Array(head.length + body.length)
  bytes.set(head)
  bytes.set(body, head.length)
  return sha256(bytes)
}
