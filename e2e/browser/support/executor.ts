import { createHash, createPublicKey, verify } from 'crypto'
import { expect, type APIRequestContext, type APIResponse, type CDPSession, type Page } from '@playwright/test'

// PRD-316: the customer's side of a signed change, played by hand against the lane's own backend, and a passkey.
//
// The Executor lives in another repository and never runs here. `LaneExecutor` makes the four calls it makes
// (section 11 of the PRD) with a server key that holds `changes:execute`, and checks what a person signed the way
// it does: from the public key in its own configuration, over the bytes the approval and the passkey give.
//
//   POST /api/v1/changes/hello                    what it allows
//   GET  /api/v1/changes/work?executor_id=&hello= what to draft, and what is signed
//   POST /api/v1/changes/{id}/draft               the exact change
//   POST /api/v1/changes/{id}/report              each result

const BACKEND_URL = process.env.E2E_BACKEND_URL ?? 'http://localhost:8000'
const CHANGES_URL = `${BACKEND_URL}/api/v1/changes`
const KEYS_URL = `${BACKEND_URL}/api/api-keys`
const TASKS_URL = `${BACKEND_URL}/api/v1/tasks`
const APPROVER_KEYS_URL = `${BACKEND_URL}/api/v1/approver-keys`
const HELLO_SCHEMA = 'automatos.executor-hello.v1'
const PROPOSAL_SCHEMA = 'automatos.fix-proposal.v1'
const PAYLOAD_TYPE = 'application/vnd.automatos.grant+json'
const MS = 1_000

export const TEMPLATE = 'scale-service'
export const RESOURCE = 'example/payments'

interface Asked {
  readonly change_id: string
  readonly ticket: string
  readonly option: string
  readonly proposed_by: string
  readonly template: string
  readonly params: Readonly<Record<string, string | number>>
  readonly resource: string
  readonly paths: readonly string[]
  readonly pass_if: string
  readonly window_seconds: number
  readonly blast_radius: string
}

export interface Approved {
  readonly change_id: string
  readonly grant_id: string
  readonly document: string
  readonly envelope: string
}

interface ApproverKey {
  readonly id: string
  readonly keyid: string
  readonly subject: string
  readonly public_key: string
}

async function answered<Body>(answer: APIResponse): Promise<Body> {
  expect(answer.ok(), `${answer.url()} answered ${answer.status()}: ${await answer.text()}`).toBe(true)
  return (await answer.json()) as Body
}

/** A ticket for the test, and the way to take it off the board again. */
export async function makeTicket(request: APIRequestContext, title: string): Promise<number> {
  return Number((await answered<{ id: number | string }>(await request.post(TASKS_URL, { data: { title } }))).id)
}
export const removeTicket = (request: APIRequestContext, id: number) => request.delete(`${TASKS_URL}/${id}`)

export async function approverKeys(request: APIRequestContext): Promise<readonly ApproverKey[]> {
  return (await answered<{ keys: ApproverKey[] }>(await request.get(APPROVER_KEYS_URL))).keys
}
export const removeApproverKey = (request: APIRequestContext, id: string) => request.delete(`${APPROVER_KEYS_URL}/${id}`)

const pae = (type: string, body: Buffer): Buffer =>
  Buffer.concat([Buffer.from(`DSSEv1 ${Buffer.byteLength(type)} ${type} ${body.length} `), body])

const sha256 = (bytes: Buffer): Buffer => createHash('sha256').update(bytes).digest()

export class LaneExecutor {
  private hello = ''

  private constructor(private readonly request: APIRequestContext, private readonly key: { id: string; key: string }, readonly id: string) {}

  static async connect(request: APIRequestContext, id: string): Promise<LaneExecutor> {
    const data = { name: `Browser lane ${id}`, key_type: 'server', permissions: ['changes:execute'] }
    return new LaneExecutor(request, await answered(await request.post(KEYS_URL, { data })), id)
  }

  private get headers() {
    return { Authorization: `Bearer ${this.key.key}` }
  }

  /** Says what this Executor allows; `known` are the keys in its configuration. */
  async sayHello(known: readonly ApproverKey[]): Promise<void> {
    const data = {
      schema: HELLO_SCHEMA, executor_id: this.id, paused: false, max_grant_ttl_seconds: 3600, high_risk_approvers: 2,
      approver_keys: known.map(({ keyid, subject }) => ({ keyid, subject, max_risk: 'low', templates: ['*'] })),
      templates: [{
        name: TEMPLATE, adapter: 'gitops', risk: 'low', resources: [RESOURCE], path_globs: ['deploy/*.yaml'],
        params: [{ name: 'service', type: 'enum', values: ['payments-api'] }, { name: 'replicas', type: 'int', min: 2, max: 20 }],
        pass_if: { ops: ['<'], threshold_min: '0.001', threshold_max: '0.05' }, window_seconds: { min: 300, max: 3600 },
      }],
    }
    this.hello = (await answered<{ hello: string }>(await this.request.post(`${CHANGES_URL}/hello`, { headers: this.headers, data }))).hello
  }

  async work(): Promise<{ readonly requests: readonly Asked[]; readonly approved: readonly Approved[] }> {
    const params = { executor_id: this.id, hello: this.hello }
    return answered(await this.request.get(`${CHANGES_URL}/work`, { headers: this.headers, params }))
  }

  /** Writes the change that was asked for: `replicas` in one file, and the way back. */
  async draft({ change_id, resource, paths, pass_if, window_seconds, ...asked }: Asked): Promise<void> {
    const line = (from: number, to: string | number) => `--- a/${paths[0]}\n+++ b/${paths[0]}\n@@ -1 +1 @@\n-replicas: ${from}\n+replicas: ${to}\n`
    const document = {
      ...asked, schema: PROPOSAL_SCHEMA, risk: 'low',
      target: { adapter: 'gitops', resource, paths, expects: '4f1c0f5b8d1f7a2c3e4d5b6a798081920a1b2c3d' },
      change: { patch: `replicas = ${asked.params.replicas}`, rendered: line(4, asked.params.replicas) },
      rollback: { patch: 'replicas = 4', rendered: line(Number(asked.params.replicas), 4) },
      verify: { query: 'sum(rate(errors[5m]))', pass_if, window_seconds },
    }
    await answered(await this.request.post(`${CHANGES_URL}/${change_id}/draft`, {
      headers: this.headers, data: { executor_id: this.id, document: JSON.stringify(document) },
    }))
  }

  async report({ change_id, grant_id }: Approved, status: string): Promise<void> {
    await answered(await this.request.post(`${CHANGES_URL}/${change_id}/report`, {
      headers: this.headers, data: { executor_id: this.id, grant_id, status, code: null, detail: null, at: Math.floor(Date.now() / MS) },
    }))
  }

  /** Whether `key` signed this approval of this exact document, on `site`, with the person verified. */
  accepts({ document, envelope }: Approved, key: ApproverKey, site: string): boolean {
    const { payload, payloadType, signatures } = JSON.parse(envelope)
    const [{ keyid, sig, authenticator_data, client_data_json }] = signatures
    const [body, authenticator, client] = [payload, authenticator_data, client_data_json].map((text: string) => Buffer.from(text, 'base64'))
    const approval = JSON.parse(body.toString('utf8'))
    const said = JSON.parse(client.toString('utf8'))
    const named = `sha256:${sha256(Buffer.from(`${PROPOSAL_SCHEMA}\n${document}`)).toString('hex')}`
    const publicKey = createPublicKey({ key: Buffer.from(key.public_key, 'base64'), format: 'der', type: 'spki' })
    return payloadType === PAYLOAD_TYPE && keyid === key.keyid && approval.proposal_hash === named && approval.audience === this.id
      && said.type === 'webauthn.get' && said.origin === site && said.challenge === sha256(pae(PAYLOAD_TYPE, body)).toString('base64url')
      && (authenticator[32] & 0x05) === 0x05
      && verify('sha256', Buffer.concat([authenticator, sha256(client)]), publicKey, Buffer.from(sig, 'base64'))
  }

  /** Its key goes, so the workspace has no Executor again. */
  async disconnect(): Promise<void> {
    await this.request.delete(`${KEYS_URL}/${this.key.id}`)
  }
}

/** A platform passkey for this page that says yes at once, as a person at their laptop would. Chromium only. */
export async function addPasskeyDevice(page: Page): Promise<CDPSession> {
  const session = await page.context().newCDPSession(page)
  await session.send('WebAuthn.enable')
  await session.send('WebAuthn.addVirtualAuthenticator', {
    options: { protocol: 'ctap2', transport: 'internal', hasUserVerification: true, isUserVerified: true, automaticPresenceSimulation: true },
  })
  return session
}
