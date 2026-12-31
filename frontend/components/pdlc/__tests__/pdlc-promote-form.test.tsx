/** Promote with the build the server offers: nothing to type, and each state of the approval it may need. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), put: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))

import type { PdlcAppEnvironment, PdlcPromotionApproval, PdlcPromotionOffer } from '@/lib/api/pdlc-environments'
import type { FoundBuild } from '@/types/pdlc-build'
import { PdlcEnvironmentsPanel } from '../pdlc-environments-panel'

const APP_ID = '11111111-1111-4111-8111-111111111111'
const DIGEST = `sha256:${'a'.repeat(64)}`
const BUILD: FoundBuild = {
  available: true,
  image_digest: DIGEST,
  commit_sha: 'b'.repeat(40),
  source_run_id: '22222222-2222-4222-8222-222222222222',
  release_id: '44444444-4444-4444-8444-444444444444',
  built_at: '2026-12-30T10:00:00+00:00',
  change_title: 'Show the parcel number',
  newer_build_skipped: null,
}
const SENT = {
  image_digest: BUILD.image_digest,
  commit_sha: BUILD.commit_sha,
  source_run_id: BUILD.source_run_id,
  release_id: BUILD.release_id,
}

function environment(env_name: string, promotion_offer: PdlcPromotionOffer | undefined, more: Partial<PdlcAppEnvironment> = {}): PdlcAppEnvironment {
  return {
    env_name, stage_order: 1, namespace: `shop-${env_name}`, guardrail_mode: 'live', require_human_approval: env_name === 'prod',
    replicas: 1, deploy_bridge_mode: 'gitops_pr', last_deployed_digest: null, promotion_offer, ...more,
  }
}

const needs = (approval: Partial<PdlcPromotionApproval>): PdlcPromotionOffer => ({
  build: BUILD, approval: { needed: true, state: 'none', needs_another_person: false, ...approval },
})
const served = (env: PdlcAppEnvironment) => ({ app_id: APP_ID, env_preset: 'custom', deploy_bridge_mode: 'gitops_pr', environments: [env] })

async function openPromote(env: PdlcAppEnvironment) {
  api.get.mockResolvedValue(served(env))
  render(<PdlcEnvironmentsPanel appId={APP_ID} appName="Shop" canManage />)
  fireEvent.click(await screen.findByRole('button', { name: 'Promote' }))
  return screen.getByTestId(`promote-form-${env.env_name}`)
}

beforeEach(() => {
  api.get.mockReset()
  api.post.mockReset()
})
afterEach(cleanup)

describe('PdlcPromoteForm', () => {
  it('promotes the offered build with one button where no approval is needed', async () => {
    const form = await openPromote(environment('dev', { build: BUILD, approval: { needed: false, state: 'none' } }))
    expect(form.textContent).toContain('Signed build of Shop, from the change “Show the parcel number”')
    expect(form.textContent).toContain('Commit bbbbbbb')
    expect((within(form).getByTestId('build-by-hand') as HTMLDetailsElement).open).toBe(false)

    api.post.mockResolvedValueOnce({ id: 'promo-1', status: 'pending', gitops_pr_url: null })
    fireEvent.click(within(form).getByRole('button', { name: 'Promote to dev' }))
    await waitFor(() => expect(api.post).toHaveBeenCalledWith(`/api/v1/pdlc/apps/${APP_ID}/environments/dev/promote`, SENT))
    expect((await screen.findByRole('status')).textContent).toContain('Promotion to dev started: pending')
  })

  it('asks for the approval first, and then waits for it', async () => {
    const form = await openPromote(environment('prod', needs({ needs_another_person: true })))
    expect(form.textContent).toContain('It has to be approved and promoted by people who did not ask for it')
    expect(within(form).queryByRole('button', { name: 'Promote to prod' })).toBeNull()

    api.post.mockResolvedValueOnce({ status: 'awaiting_approval', approval_grant_id: 7, promotion: null })
    api.get.mockResolvedValue(served(environment('prod', needs({ state: 'pending', approval_grant_id: 7 }))))
    fireEvent.click(within(form).getByRole('button', { name: 'Ask for approval' }))
    await waitFor(() =>
      expect(api.post).toHaveBeenCalledWith(`/api/v1/pdlc/apps/${APP_ID}/environments/prod/promote`, { ...SENT, request_approval: true }),
    )
    expect(await screen.findByRole('button', { name: 'Waiting for approval' })).toBeDisabled()
    expect(screen.getByRole('status').textContent).toContain('Approval asked for.')

    api.get.mockResolvedValue(served(environment('prod', needs({ state: 'granted', approval_grant_id: 7 }))))
    fireEvent.click(screen.getByRole('button', { name: 'Check again' }))
    expect(await screen.findByRole('button', { name: 'Promote to prod' })).toBeEnabled()
    expect(api.post).toHaveBeenCalledTimes(1)
  })

  it('promotes with the approval that was given', async () => {
    const form = await openPromote(environment('prod', needs({ state: 'granted', approval_grant_id: 914, expires_at: '2026-12-31T10:00:00+00:00' })))
    expect(form.textContent).toContain('This build is approved for prod. The approval lasts until')
    api.post.mockResolvedValueOnce({ id: 'promo-1', status: 'pr_opened', gitops_pr_url: 'https://github.com/acme/gitops/pull/9' })
    fireEvent.click(within(form).getByRole('button', { name: 'Promote to prod' }))
    await waitFor(() =>
      expect(api.post).toHaveBeenCalledWith(`/api/v1/pdlc/apps/${APP_ID}/environments/prod/promote`, { ...SENT, approval_grant_id: 914 }),
    )
  })

  it('holds the button back from someone who may not use the approval', async () => {
    const form = await openPromote(environment('prod', needs({ state: 'granted_for_someone_else', approval_grant_id: 914 })))
    expect(form.textContent).toContain('somebody else has to promote it')
    expect(within(form).getByRole('button', { name: 'Promote to prod' })).toBeDisabled()
  })

  it('says why there is no build, and looks again when asked', async () => {
    const reason = 'There is no signed build of this change yet. Start a signed release first.'
    const form = await openPromote(environment('prod', { build: { available: false, reason }, approval: { needed: true, state: 'none' } }))
    expect(within(form).getByTestId('no-build-yet').textContent).toContain(reason)
    expect(within(form).queryByRole('button', { name: /^(Promote to|Ask for)/ })).toBeNull()

    api.get.mockResolvedValue(served(environment('prod', needs({}))))
    fireEvent.click(within(form).getByRole('button', { name: 'Check again' }))
    expect(await screen.findByRole('button', { name: 'Ask for approval' })).toBeEnabled()
  })

  it('asks for approval of a build typed by hand when no approval is given with it', async () => {
    const form = await openPromote(environment('prod', undefined))
    const type = (label: string, value: string) => fireEvent.change(within(form).getByLabelText(`${label} for prod`), { target: { value } })
    type('Image digest', DIGEST)
    type('Commit SHA', 'c'.repeat(40))
    const send = within(form).getByRole('button', { name: 'Send these details for prod', hidden: true })
    expect(send).toBeDisabled()
    type('Source run ID', BUILD.source_run_id!)
    type('Approval grant ID', 'soon')
    expect(send).toBeDisabled()
    type('Approval grant ID', '')
    api.post.mockResolvedValueOnce({ status: 'awaiting_approval', approval_grant_id: 8, promotion: null })
    fireEvent.click(send)
    await waitFor(() => expect(api.post).toHaveBeenCalledTimes(1))
    expect(api.post.mock.calls[0]?.[1]).toEqual({
      image_digest: DIGEST, commit_sha: 'c'.repeat(40), source_run_id: BUILD.source_run_id, request_approval: true,
    })
  })

  it('says so when the offered build is the one that is there already', async () => {
    const form = await openPromote(environment('dev', { build: BUILD, approval: { needed: false, state: 'none' } }, { last_deployed_digest: DIGEST }))
    expect(form.textContent).toContain('This build is already the one in dev.')
  })
})
