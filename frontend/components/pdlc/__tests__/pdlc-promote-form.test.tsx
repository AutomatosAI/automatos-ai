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
  newer_build_note: null,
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

const RECORDS_ONLY = { rollout: 'not_by_automatos', rollout_says: 'Automatos only records the promotion.', viewer: { may_ask: true, may_promote: true, reason: null } } as const
const needs = (approval: Partial<PdlcPromotionApproval>, more: Partial<PdlcPromotionOffer> = {}): PdlcPromotionOffer => ({
  ...RECORDS_ONLY, build: BUILD, approval: { needed: true, state: 'none', needs_another_person: false, ...approval }, ...more,
})
const FREE: PdlcPromotionOffer = { ...RECORDS_ONLY, build: BUILD, approval: { needed: false, state: 'none' } }
const served = (env: PdlcAppEnvironment) => ({ app_id: APP_ID, env_preset: 'custom', deploy_bridge_mode: 'gitops_pr', environments: [env] })

async function openPromote(env: PdlcAppEnvironment, canManage = true) {
  api.get.mockResolvedValue(served(env))
  render(<PdlcEnvironmentsPanel appId={APP_ID} appName="Shop" canManage={canManage} />)
  fireEvent.click(await screen.findByRole('button', { name: 'Promote' }))
  const form = screen.getByTestId(`promote-form-${env.env_name}`)
  await within(form).findByRole('button', { name: 'Check again' }) // opening it looks again: done
  return form
}

beforeEach(() => {
  api.get.mockReset()
  api.post.mockReset()
})
afterEach(cleanup)

describe('PdlcPromoteForm', () => {
  it('promotes the offered build with one button where no approval is needed', async () => {
    const form = await openPromote(environment('dev', FREE))
    expect(form.textContent).toContain('Signed build of Shop, from the change “Show the parcel number”')
    expect(form.textContent).toContain('Commit bbbbbbb')
    expect((within(form).getByTestId('build-by-hand') as HTMLDetailsElement).open).toBe(false)

    api.post.mockResolvedValueOnce({ id: 'promo-1', status: 'pending', gitops_pr_url: null })
    fireEvent.click(within(form).getByRole('button', { name: 'Promote to dev' }))
    await waitFor(() => expect(api.post).toHaveBeenCalledWith(`/api/v1/pdlc/apps/${APP_ID}/environments/dev/promote`, SENT))
    expect((await screen.findByTestId('environments-said')).textContent).toBe('The promotion to dev is recorded. Automatos did not put the build there itself.')
  })

  it('asks for the approval first, and then waits for it', async () => {
    const form = await openPromote(environment('prod', needs({ needs_another_person: true })))
    expect(form.textContent).toContain('It has to be approved and promoted by people who did not ask for it')
    expect(within(form).queryByRole('button', { name: 'Promote to prod' })).toBeNull()

    api.post.mockResolvedValueOnce({ status: 'awaiting_approval', approval_grant_id: 7, promotion: null })
    api.get.mockResolvedValue(served(environment('prod', needs({ state: 'pending', approval_grant_id: 7, needs_another_person: true }))))
    fireEvent.click(within(form).getByRole('button', { name: 'Ask for approval' }))
    await waitFor(() =>
      expect(api.post).toHaveBeenCalledWith(`/api/v1/pdlc/apps/${APP_ID}/environments/prod/promote`, { ...SENT, request_approval: true }),
    )
    expect(await screen.findByRole('button', { name: 'Waiting for approval' })).toBeDisabled()
    const SOMEBODY_ELSE = 'It has to be somebody who did not ask for it or work on the change.'
    expect(screen.getByTestId('environments-said').textContent).toMatch(new RegExp(`^Approval asked for\\..*${SOMEBODY_ELSE}$`))
    expect(form.textContent).toContain(SOMEBODY_ELSE)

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
    const said = await screen.findByTestId('environments-said')
    expect(said.textContent).toContain('A pull request that puts this build into prod was opened.')
    expect(within(said).getByRole('link', { name: 'Open the pull request' })).toHaveAttribute('href', 'https://github.com/acme/gitops/pull/9')
  })

  it('holds the button back from someone who may not use the approval', async () => {
    const form = await openPromote(environment('prod', needs({ state: 'granted', approval_grant_id: 914 }, { viewer: { may_ask: true, may_promote: false, reason: 'You asked for it, so somebody else has to promote it.' } })))
    expect(form.textContent).toContain('somebody else has to promote it')
    expect(within(form).getByRole('button', { name: 'Promote to prod' })).toBeDisabled()
  })

  it('says why there is no build, and looks again when asked', async () => {
    const reason = 'There is no signed build of this change yet. Start a signed release first.'
    const form = await openPromote(environment('prod', needs({}, { build: { available: false, reason } })))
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
    const send = within(form).getByRole('button', { name: 'Send these details', hidden: true })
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
    const form = await openPromote(environment('dev', FREE, { last_deployed_digest: DIGEST }))
    expect(form.textContent).toContain('This build is already the one in dev.')
  })
  it.each([
    ['expired', 'ran out'],
    ['used', 'was used already'],
    ['given_by_an_asker', 'wants a second person, so that yes does not count'],
  ] as const)('says in one sentence that the last approval is %s, and asks for a new one', async (state, says) => {
    const form = await openPromote(environment('prod', needs({ state })))
    expect(form.textContent).toContain(says)
    expect(within(form).getByRole('button', { name: 'Ask for approval' })).toBeEnabled()
    expect(within(form).queryByRole('button', { name: 'Promote to prod' })).toBeNull()
  })

  it('tells someone who may do neither who can, once, in place of the buttons', async () => {
    const reason = 'You may look here, but not promote. Ask an owner, admin or editor of this workspace.'
    const viewer = { may_ask: false, may_promote: false, reason }
    api.get.mockResolvedValue({ ...served(environment('prod', needs({}, { viewer }))), environments: [
      environment('dev', { ...FREE, viewer }), environment('prod', needs({}, { viewer })),
    ] })
    render(<PdlcEnvironmentsPanel appId={APP_ID} appName="Shop" canManage />)
    expect((await screen.findByTestId('who-can-promote')).textContent).toBe(reason)
    expect(screen.queryByRole('button', { name: 'Promote' })).toBeNull()
  })

  it('gives an editor, who does not manage apps, the button when the server lets them ask', async () => {
    const viewer = { may_ask: true, may_promote: false, reason: 'Only an owner or admin of this workspace can promote to prod.' }
    const form = await openPromote(environment('prod', needs({}, { viewer })), false)
    expect(within(form).getByRole('button', { name: 'Ask for approval' })).toBeEnabled()
    expect(screen.queryByTestId('who-can-promote')).toBeNull()
  })

  it('says that a build is not released yet where it is tried first', async () => {
    const not_released_note = 'Not released yet: it is still being released.'
    const form = await openPromote(environment('dev', { ...FREE, build: { ...BUILD, not_released_note } }))
    expect(form.textContent).toContain(not_released_note)
    expect(form.textContent).toContain('Build of Shop')
    expect(form.textContent).toContain('Release asked for ')
    expect(form.textContent).not.toMatch(/Signed build|Release made/)
    expect(within(form).getByRole('button', { name: 'Promote to dev' })).toBeEnabled()
  })

  it('says what promoting does to the app, and gives the whole digest and commit', async () => {
    const form = await openPromote(environment('dev', FREE))
    expect(form.textContent).toContain('Automatos only records the promotion.')
    expect(within(form).getByTestId('build-image-digest').textContent).toBe(DIGEST)
    expect(within(form).getByTestId('build-commit').textContent).toBe(BUILD.commit_sha)
    expect(within(form).getByTestId('build-in-words').closest('[role="status"]')).not.toBeNull()
  })

  it('keeps the button held until the newest state is there, so nobody asks twice', async () => {
    const form = await openPromote(environment('prod', needs({})))
    let answer: (value: unknown) => void = () => undefined
    api.post.mockResolvedValueOnce({ status: 'awaiting_approval', approval_grant_id: 7, promotion: null })
    api.get.mockReturnValue(new Promise((resolve) => { answer = resolve }))
    fireEvent.click(within(form).getByRole('button', { name: 'Ask for approval' }))
    await screen.findByTestId('environments-said')
    expect(within(form).getByRole('button', { name: 'Working…' })).toBeDisabled()
    answer(served(environment('prod', needs({ state: 'pending', approval_grant_id: 7 }))))
    expect(await within(form).findByRole('button', { name: 'Waiting for approval' })).toBeDisabled()
  })

  it('keeps the form and what was typed when a new look fails, and tries again', async () => {
    const form = await openPromote(environment('prod', needs({})))
    const typed = within(form).getByLabelText('Commit SHA for prod')
    fireEvent.change(typed, { target: { value: 'abc' } })
    api.get.mockRejectedValueOnce({ status: 503, message: 'Service Unavailable' })
    fireEvent.click(within(form).getByRole('button', { name: 'Check again' }))
    expect(within(form).getByRole('button', { name: 'Checking…' })).toHaveAttribute('aria-busy', 'true')
    expect((await within(form).findByRole('alert')).textContent).toMatch(/^Could not reload\./)
    expect(screen.getAllByRole('alert')).toHaveLength(1)
    expect(within(form).getByTestId('build-in-words')).toBeInTheDocument()
    // What is on screen may be out of date, so nothing can be sent on it. It can be typed in all the same.
    expect(within(form).getByRole('button', { name: 'Ask for approval' })).toBeDisabled()
    expect(within(form).getByText('Send these details').closest('button')).toBeDisabled()
    expect(typed).toBeEnabled()
    fireEvent.click(within(form).getByRole('button', { name: 'Try again' }))
    await waitFor(() => expect(screen.queryByRole('alert')).toBeNull())
    expect(within(form).getByRole('button', { name: 'Ask for approval' })).toBeEnabled()
    expect(typed).toHaveValue('abc')
  })

  it('looks for the newest build when it is opened, on a page that was open before the release was done', async () => {
    const reason = 'There is no signed build yet.'
    api.get.mockResolvedValueOnce(served(environment('dev', { ...FREE, build: { available: false, reason } })))
    render(<PdlcEnvironmentsPanel appId={APP_ID} appName="Shop" canManage />)
    const open = await screen.findByRole('button', { name: 'Promote' })
    api.get.mockResolvedValue(served(environment('dev', FREE)))
    fireEvent.click(open)
    expect(await screen.findByRole('button', { name: 'Promote to dev' })).toBeEnabled()
    expect(api.get).toHaveBeenCalledTimes(2)
  })

  it('after a refusal looks again by itself, and says the reason once', async () => {
    const form = await openPromote(environment('dev', FREE))
    const reason = 'This build failed or was rolled back. Start a new signed release first.'
    api.post.mockRejectedValueOnce({ status: 422, body: { detail: reason } })
    api.get.mockResolvedValue(served(environment('dev', { ...FREE, build: { available: false, reason } })))
    fireEvent.click(within(form).getByRole('button', { name: 'Promote to dev' }))
    expect((await within(form).findByTestId('no-build-yet')).textContent).toBe(reason)
    expect(within(form).queryByRole('button', { name: 'Promote to dev' })).toBeNull()
    expect(screen.getAllByText(reason)).toHaveLength(1)
  })
})
