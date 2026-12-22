/**
 * PRD-316 §4.2, §11.4, §11.5 — the approval passkey: making one, and signing with one.
 *
 * It is the browser's own passkey API and no library. The private half never leaves the person's device, and
 * nothing here can sign without them: every call asks for a fingerprint, a face or the device's PIN
 * (`userVerification: 'required'`). A passkey belongs to the site it was made on, so a page at another address
 * is told where to go.
 */
import { domainBytes, sha256 } from './canonical'

const ES256 = -7
const ASK_FOR_MS = 120_000
const APPROVER_KEY_SCHEMA = 'automatos.approver-key.v1'
const USER_ID_BYTES = 32
const MAKE_CHALLENGE_BYTES = 32
const KEY_ID_DIGITS = 32

export const NEEDS_HTTPS = 'Signing needs a secure page. Open Automatos over HTTPS, or on localhost, to sign.'
export const NO_PASSKEYS = 'This browser cannot use passkeys. Use a current version of Chrome, Edge, Safari or Firefox.'
export const CANCELLED = 'The passkey was not used. Nothing was sent. Try again when you are ready.'
export const ALREADY_HERE = 'This device already holds one of your approval keys.'
export const UNUSABLE_KEY = 'This device made a kind of key that cannot be used here. Try another device or a security key.'
export const PASSKEY_FAILED = 'The passkey could not be used. Try again.'
export const openAt = (site: string) => `Your approval keys belong to ${site}. Open Automatos there to sign.`

/** A refusal in words meant for the person. */
export class PasskeyProblem extends Error {}

/** What a passkey made, as the server reads it. */
export interface SignatureParts {
  readonly sig: string
  readonly authenticator_data: string
  readonly client_data_json: string
}

export interface NewPasskey {
  /** DER SubjectPublicKeyInfo, in base64. */
  readonly publicKey: string
  /** In base64url. */
  readonly credentialId: string
}

export function toBase64(bytes: ArrayBuffer | Uint8Array): string {
  return btoa(Array.from(new Uint8Array(bytes), (byte) => String.fromCharCode(byte)).join(''))
}

export function toBase64Url(bytes: ArrayBuffer | Uint8Array): string {
  return toBase64(bytes).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')
}

export function fromBase64Url(text: string): Uint8Array {
  return Uint8Array.from(atob(text.replace(/-/g, '+').replace(/_/g, '/')), (letter) => letter.charCodeAt(0))
}

/** A public key's id: `pk-` and the first 32 hex digits of its SHA-256 (§11.4). */
export async function keyIdOf(publicKey: string): Promise<string> {
  const digest = await sha256(Uint8Array.from(atob(publicKey), (letter) => letter.charCodeAt(0)))
  return `pk-${Array.from(digest, (byte) => byte.toString(16).padStart(2, '0')).join('').slice(0, KEY_ID_DIGITS)}`
}

/** Why this page cannot use an approval key of `site`; null when it can. */
export function whyNoPasskeys(site: string): string | null {
  if (!window.isSecureContext) return NEEDS_HTTPS
  if (typeof window.PublicKeyCredential === 'undefined' || !navigator.credentials) return NO_PASSKEYS
  return window.location.origin === site ? null : openAt(site)
}

function inWords(error: unknown): PasskeyProblem {
  if (error instanceof PasskeyProblem) return error
  const name = error instanceof Error || error instanceof DOMException ? error.name : ''
  if (name === 'NotAllowedError' || name === 'AbortError') return new PasskeyProblem(CANCELLED)
  if (name === 'InvalidStateError') return new PasskeyProblem(ALREADY_HERE)
  console.error('[changes] the passkey failed', error)
  return new PasskeyProblem(PASSKEY_FAILED)
}

const described = (ids: readonly string[]): PublicKeyCredentialDescriptor[] =>
  ids.map((id) => ({ type: 'public-key', id: fromBase64Url(id) }))

const randomBytes = (count: number) => crypto.getRandomValues(new Uint8Array(count))

/** Make a new passkey called `name`, on a device that holds none of `existing`. */
export async function makePasskey(name: string, existing: readonly string[]): Promise<NewPasskey> {
  try {
    const made = (await navigator.credentials.create({
      publicKey: {
        rp: { name: 'Automatos approvals', id: window.location.hostname },
        // A user id of its own, so a new key never takes the place of an older one or of a sign-in passkey.
        user: { id: randomBytes(USER_ID_BYTES), name, displayName: name },
        challenge: randomBytes(MAKE_CHALLENGE_BYTES),
        pubKeyCredParams: [{ type: 'public-key', alg: ES256 }],
        authenticatorSelection: { userVerification: 'required', residentKey: 'discouraged' },
        excludeCredentials: described(existing),
        attestation: 'none',
        timeout: ASK_FOR_MS,
      },
    })) as PublicKeyCredential | null
    const answer = made?.response as AuthenticatorAttestationResponse | undefined
    const publicKey = answer?.getPublicKey?.()
    if (!made || !answer || !publicKey || answer.getPublicKeyAlgorithm() !== ES256) throw new PasskeyProblem(UNUSABLE_KEY)
    return { publicKey: toBase64(publicKey), credentialId: toBase64Url(made.rawId) }
  } catch (error) {
    throw inWords(error)
  }
}

/** Ask for one of `credentialIds` over `challenge`: which one was used, and what it made. */
export async function signWith(
  credentialIds: readonly string[], challenge: Uint8Array,
): Promise<{ readonly credentialId: string; readonly parts: SignatureParts }> {
  try {
    const used = (await navigator.credentials.get({
      publicKey: {
        challenge, rpId: window.location.hostname, allowCredentials: described(credentialIds),
        userVerification: 'required', timeout: ASK_FOR_MS,
      },
    })) as PublicKeyCredential | null
    if (!used) throw new PasskeyProblem(CANCELLED)
    const answer = used.response as AuthenticatorAssertionResponse
    return {
      credentialId: toBase64Url(used.rawId),
      parts: {
        sig: toBase64(answer.signature), authenticator_data: toBase64(answer.authenticatorData),
        client_data_json: toBase64(answer.clientDataJSON),
      },
    }
  } catch (error) {
    throw inWords(error)
  }
}

export interface KeyStatement {
  readonly workspace: string
  readonly subject: string
  readonly publicKey: string
  readonly name: string
  /** Unix seconds. */
  readonly issuedAt: number
}

/** What a new passkey signs to prove its owner holds it: this workspace, this person, this key, this name, now. */
export async function statementChallenge(statement: KeyStatement): Promise<Uint8Array> {
  return sha256(domainBytes(APPROVER_KEY_SCHEMA, {
    schema: APPROVER_KEY_SCHEMA, workspace: statement.workspace, subject: statement.subject,
    public_key: statement.publicKey, name: statement.name, issued_at: statement.issuedAt,
  }))
}
