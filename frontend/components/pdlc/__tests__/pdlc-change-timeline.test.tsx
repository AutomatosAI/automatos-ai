/**
 * PRD-326 Wave 1 (US-101, US-104) — Vitest unit tests covering:
 * - ChangeTimelineCard & turn-parts / ThreadCards `change_timeline@1` integration
 * - PdlcChangeTimeline (Studio wrapper)
 * - PdlcEnvironmentsPanel (`dev`/`stg`/`prod`, guardrail badges, preset apply, promote)
 * - ShopifyPcdPicker (3 PCD-safe paths + `/api/shopify/connect` form)
 * - YourAppsSection "Sync from Composio" (`POST /api/composio/connections/sync`)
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
const toast = vi.hoisted(() => Object.assign(vi.fn(), { error: vi.fn(), success: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspaceOptional: () => ({ workspace: { id: 'ws-326', role: 'admin' } }),
}))

import { ChangeTimelineCard } from '@/components/chatbot/change-timeline-card'
import { ThreadCards } from '@/components/proactive/thread-cards'
import { ShopifyPcdPicker } from '@/components/tools/shopify-pcd-picker'
import { YourAppsSection } from '@/components/tools/your-apps-section'
import type { ChangeTimelinePayload, PdlcAppEnvironmentsResponse } from '@/lib/api/pdlc-environments'
import { changeTimelineOfMessage, turnPartsOf } from '@/lib/chat/turn-parts'
import { PdlcChangeTimeline } from '../pdlc-change-timeline'
import { PdlcEnvironmentsPanel } from '../pdlc-environments-panel'

const SAMPLE_TIMELINE: ChangeTimelinePayload = {
  schema_version: 'change_timeline@1',
  run_id: '22222222-2222-4222-8222-222222222222',
  app_id: '11111111-1111-4111-8111-111111111111',
  app_name: 'acme-factory-sim',
  title: 'Notify ops by email when factory receives a shipment',
  overall_status: 'awaiting_prod_approval',
  plain_english_summary:
    'Tested in Dev (sandbox) and verified in Staging (allowlist). Ready for your one-click Production approval.',
  stages: [
    { key: 'spec', label: 'Spec Locked (L2)', status: 'completed', ref: 'spec_t7', href: '/pdlc/changes/22222222#spec' },
    {
      key: 'code_pr',
      label: 'Pull Request #7',
      status: 'completed',
      ref: 'PR #7 (CI green)',
      href: 'https://github.com/acme/factory-sim/pull/7',
    },
    { key: 'dev', label: 'Dev (Sandbox)', status: 'completed', ref: '1/1 ready · emails suppressed', environment: 'dev' },
    { key: 'stg', label: 'Staging (Allowlist)', status: 'completed', ref: '[STG] audit passed', environment: 'stg' },
    {
      key: 'prod_approval',
      label: 'Approve automation',
      status: 'action_required',
      approval_grant_id: 914,
      blueprint_id: '33333333-3333-4333-8333-333333333333',
    },
    { key: 'prod', label: 'Production (Live)', status: 'pending', environment: 'prod' },
    { key: 'learnings', label: 'Compound Learnings', status: 'pending', count: 2 },
  ],
  deploy_bridge: {
    mode: 'gitops_pr',
    gitops_pr_url: 'https://github.com/acme/gitops/pull/42',
    cluster_agent_id: null,
  },
  updated_at: '2026-12-30T14:00:00+00:00',
}

const THREE_STAGE_ENVS: PdlcAppEnvironmentsResponse = {
  app_id: '11111111-1111-4111-8111-111111111111',
  env_preset: 'three_stage_k8s',
  deploy_bridge_mode: 'gitops_pr',
  environments: [
    {
      env_name: 'dev',
      stage_order: 1,
      namespace: 'acme-dev',
      guardrail_mode: 'sandbox',
      require_human_approval: false,
      replicas: 1,
      deploy_bridge_mode: 'gitops_pr',
      last_deployed_digest: 'sha256:' + 'a'.repeat(64),
    },
    {
      env_name: 'stg',
      stage_order: 2,
      namespace: 'acme-stg',
      guardrail_mode: 'allowlist',
      require_human_approval: false,
      replicas: 1,
      deploy_bridge_mode: 'gitops_pr',
      last_deployed_digest: null,
    },
    {
      env_name: 'prod',
      stage_order: 3,
      namespace: 'acme-prod',
      guardrail_mode: 'live',
      require_human_approval: true,
      replicas: 2,
      deploy_bridge_mode: 'gitops_pr',
      last_deployed_digest: null,
    },
  ],
}

beforeEach(() => {
  api.get.mockReset()
  api.post.mockReset()
  api.put.mockReset()
  toast.mockReset()
  toast.error.mockReset()
})

afterEach(cleanup)

describe('ChangeTimelineCard & turn-parts change_timeline@1', () => {
  it('renders plain-English summary, stages, PR/GitOps links, and action_required callout', () => {
    render(<ChangeTimelineCard timeline={SAMPLE_TIMELINE} />)

    const card = screen.getByTestId('change-timeline-card')
    expect(card.textContent).toContain('acme-factory-sim')
    expect(card.textContent).toContain('gitops_pr')
    expect(screen.getByTestId('timeline-summary').textContent).toContain('Tested in Dev (sandbox)')

    const callout = screen.getByTestId('timeline-action-callout')
    expect(callout.textContent).toContain('Approve automation')
    expect(callout.textContent).toContain('Grant #914')

    expect(screen.getByTestId('timeline-stage-code_pr')).toHaveAttribute('data-status', 'completed')
    expect(screen.getByTestId('timeline-stage-prod_approval')).toHaveAttribute('data-status', 'action_required')
    expect(screen.getByTestId('timeline-stage-learnings').textContent).toContain('2')

    const gitopsLink = screen.getByRole('link', { name: /GitOps PR/i })
    expect(gitopsLink).toHaveAttribute('href', 'https://github.com/acme/gitops/pull/42')
  })

  it('parses change_timeline@1 from turn parts, rejects unsafe hrefs, and renders via ThreadCards', () => {
    const rawPart = {
      type: 'change_timeline@1',
      ...SAMPLE_TIMELINE,
      stages: [
        ...SAMPLE_TIMELINE.stages,
        { key: 'bad_href', label: 'Untrusted', status: 'pending', href: 'javascript:alert(1)' },
        { key: 'bad_rel', label: 'ProtoRel', status: 'pending', href: '//evil.example/x' },
        { key: 'bad_bslash', label: 'BackslashRel', status: 'pending', href: '/\\evil.example/x' },
      ],
    }
    const parsed = turnPartsOf([rawPart])
    expect(parsed.changeTimeline?.run_id).toBe(SAMPLE_TIMELINE.run_id)
    expect(parsed.changeTimeline?.stages.find((s) => s.key === 'bad_href')?.href).toBeNull()
    expect(parsed.changeTimeline?.stages.find((s) => s.key === 'bad_rel')?.href).toBeNull()
    expect(parsed.changeTimeline?.stages.find((s) => s.key === 'bad_bslash')?.href).toBeNull()

    const fromMsg = changeTimelineOfMessage({
      role: 'assistant',
      parts: [rawPart] as unknown as import('@/types').ChatMessage['parts'],
    })
    expect(fromMsg?.title).toBe(SAMPLE_TIMELINE.title)

    render(
      <ThreadCards
        brief={null}
        suggestionIds={[]}
        changeTimeline={{ timeline: fromMsg! }}
      />,
    )
    expect(screen.getByTestId('thread-change-timeline')).toBeInTheDocument()
    expect(screen.getByTestId('change-timeline-card')).toBeInTheDocument()
  })
})

describe('PdlcChangeTimeline (PDLC Studio)', () => {
  it('loads timeline via apiClient and supports manual refresh', async () => {
    api.get.mockResolvedValueOnce(SAMPLE_TIMELINE)
    render(<PdlcChangeTimeline runId={SAMPLE_TIMELINE.run_id} />)

    await waitFor(() => expect(screen.getByTestId('change-timeline-card')).toBeInTheDocument())
    expect(api.get).toHaveBeenCalledWith(
      `/api/v1/pdlc/changes/${encodeURIComponent(SAMPLE_TIMELINE.run_id)}/timeline`,
    )

    api.get.mockResolvedValueOnce({ ...SAMPLE_TIMELINE, overall_status: 'live' })
    fireEvent.click(screen.getByRole('button', { name: /Refresh timeline/i }))
    await waitFor(() => expect(api.get).toHaveBeenCalledTimes(2))
    expect(screen.getByTestId('change-timeline-card').textContent).toContain('live')
  })

  it('shows an error alert when timeline request fails', async () => {
    api.get.mockRejectedValueOnce(new Error('Timeline endpoint unreachable'))
    render(<PdlcChangeTimeline runId="run-err" />)

    await waitFor(() => expect(screen.getByRole('alert').textContent).toContain('Timeline endpoint unreachable'))
  })

  it('renders clickable Compound Learnings links in PdlcChangeTimeline and drops unsafe href schemes', () => {
    const timelineWithLearnings: ChangeTimelinePayload = {
      ...SAMPLE_TIMELINE,
      overall_status: 'live',
      stages: SAMPLE_TIMELINE.stages.map((s) =>
        s.key === 'learnings'
          ? {
              ...s,
              status: 'completed',
              count: 4,
              items: [
                {
                  id: 'lrn-rel',
                  title: 'Require Redis dedup when prod replicas > 1',
                  kind: 'invariant',
                  status: 'merged',
                  href: '/pdlc?tab=learnings&learning=lrn-rel',
                },
                {
                  id: 'lrn-ext',
                  title: 'Pin egress NetworkPolicy host',
                  kind: 'pitfall',
                  status: 'applied_to_memory',
                  href: 'https://github.com/acme/factory-sim/pull/11',
                },
                {
                  id: 'lrn-js',
                  title: 'Blocked javascript link',
                  kind: 'pitfall',
                  status: 'pending',
                  href: 'javascript:alert(1)',
                },
                {
                  id: 'lrn-data',
                  title: 'Blocked data link',
                  kind: 'spec_delta',
                  status: 'pending',
                  href: 'data:text/html,<script>alert(1)</script>',
                },
                {
                  id: 'lrn-proto-rel',
                  title: 'Blocked protocol-relative link',
                  href: '//evil.example/steal',
                },
                {
                  id: 'lrn-bslash',
                  title: 'Blocked backslash-relative link',
                  href: '/\\evil.example/steal',
                },
              ],
            }
          : s,
      ),
    }

    render(<PdlcChangeTimeline runId={SAMPLE_TIMELINE.run_id} initialTimeline={timelineWithLearnings} />)

    const itemsBox = screen.getByTestId('timeline-learnings-items')
    const relLink = within(itemsBox).getByTestId('timeline-learning-item-lrn-rel')
    expect(relLink.tagName).toBe('A')
    expect(relLink).toHaveAttribute('href', '/pdlc?tab=learnings&learning=lrn-rel')
    expect(relLink.textContent).toContain('Require Redis dedup when prod replicas > 1')

    const extLink = within(itemsBox).getByTestId('timeline-learning-item-lrn-ext')
    expect(extLink.tagName).toBe('A')
    expect(extLink).toHaveAttribute('href', 'https://github.com/acme/factory-sim/pull/11')
    expect(extLink).toHaveAttribute('target', '_blank')

    for (const unsafeId of ['lrn-js', 'lrn-data', 'lrn-proto-rel', 'lrn-bslash']) {
      const el = within(itemsBox).getByTestId(`timeline-learning-item-${unsafeId}`)
      expect(el.tagName).toBe('SPAN')
      expect(el).not.toHaveAttribute('href')
    }
  })

  it('renders compact Compound Learnings count and safe link in ChangeTimelineCard and sanitizes wire parts', () => {
    const rawPart = {
      type: 'change_timeline@1',
      ...SAMPLE_TIMELINE,
      stages: SAMPLE_TIMELINE.stages.map((s) =>
        s.key === 'learnings'
          ? {
              ...s,
              status: 'completed',
              count: 2,
              items: [
                { id: 'bad-1', title: 'Bad', href: 'javascript:alert(1)' },
                { id: 'bad-2', title: 'Bad data', href: 'data:text/plain,hi' },
                { id: 'good-1', title: 'Dedup invariant', kind: 'invariant', status: 'merged', href: '/pdlc#learnings' },
              ],
            }
          : s,
      ),
    }

    const parsed = turnPartsOf([rawPart])
    const learningsStage = parsed.changeTimeline?.stages.find((s) => s.key === 'learnings')
    expect(learningsStage?.items).toHaveLength(3)
    expect(learningsStage?.items?.[0]?.href).toBeNull()
    expect(learningsStage?.items?.[1]?.href).toBeNull()
    expect(learningsStage?.items?.[2]?.href).toBe('/pdlc#learnings')

    render(<ChangeTimelineCard timeline={parsed.changeTimeline!} />)
    const stageRow = screen.getByTestId('timeline-stage-learnings')
    expect(stageRow.textContent).toContain('2')
    const link = within(stageRow).getByRole('link', { name: /View learnings/i })
    expect(link).toHaveAttribute('href', '/pdlc#learnings')
    expect(screen.queryByTestId('timeline-learnings-items')).not.toBeInTheDocument()
  })
})

describe('PdlcEnvironmentsPanel', () => {
  it('renders dev/stg/prod cards, guardrail badges, deploy bridge, preset apply, and promote flow', async () => {
    api.get.mockResolvedValue(THREE_STAGE_ENVS)
    api.post.mockResolvedValueOnce(THREE_STAGE_ENVS)

    render(<PdlcEnvironmentsPanel appId={THREE_STAGE_ENVS.app_id} appName="Factory Sim" canManage />)

    await waitFor(() => expect(screen.getByTestId('env-card-dev')).toBeInTheDocument())
    expect(screen.getByTestId('env-card-dev').textContent).toContain('sandbox')
    expect(screen.getByTestId('env-card-stg').textContent).toContain('allowlist')
    expect(screen.getByTestId('env-card-prod').textContent).toContain('live')
    expect(screen.getByTestId('env-card-prod').textContent).toContain('Human approval required')
    expect(screen.getByTestId('pdlc-environments-panel-11111111-1111-4111-8111-111111111111').textContent).toContain(
      'gitops_pr',
    )

    fireEvent.click(screen.getByRole('button', { name: 'Apply 3-Stage Preset' }))
    await waitFor(() =>
      expect(api.post).toHaveBeenCalledWith(
        `/api/v1/pdlc/apps/${encodeURIComponent(THREE_STAGE_ENVS.app_id)}/environments/apply-preset`,
        { preset: 'three_stage_k8s' },
      ),
    )

    const prodCard = screen.getByTestId('env-card-prod')
    fireEvent.click(within(prodCard).getByRole('button', { name: 'Promote' }))
    await within(prodCard).findByRole('button', { name: 'Check again' }) // opening it looks again: done

    const digest = `sha256:${'b'.repeat(64)}`
    const sha = 'c'.repeat(40)
    api.post.mockResolvedValueOnce({
      id: 'promo-1',
      status: 'pr_opened',
      gitops_pr_url: 'https://github.com/acme/gitops/pull/99',
    })

    fireEvent.change(screen.getByLabelText('Image digest for prod'), { target: { value: digest } })
    fireEvent.change(screen.getByLabelText('Commit SHA for prod'), { target: { value: sha } })
    fireEvent.change(screen.getByLabelText('Source run ID for prod'), {
      target: { value: SAMPLE_TIMELINE.run_id },
    })
    fireEvent.change(screen.getByLabelText('Approval grant ID for prod'), { target: { value: '914' } })
    fireEvent.click(screen.getByRole('button', { name: 'Send these details', hidden: true }))

    await waitFor(() =>
      expect(api.post).toHaveBeenCalledWith(
        `/api/v1/pdlc/apps/${encodeURIComponent(THREE_STAGE_ENVS.app_id)}/environments/prod/promote`,
        {
          image_digest: digest,
          commit_sha: sha,
          source_run_id: SAMPLE_TIMELINE.run_id,
          approval_grant_id: 914,
        },
      ),
    )
    await waitFor(() =>
      expect(screen.getByTestId('environments-said').textContent).toContain('A pull request that puts this build into prod was opened.'),
    )
  })
})

describe('ShopifyPcdPicker & Sync from Composio (US-101)', () => {
  it('renders all 3 Shopify PCD-safe paths and posts Custom App token to /api/shopify/custom-app-connect', async () => {
    const onQuickOAuth = vi.fn()
    const onCustomAppConnected = vi.fn()
    api.post.mockResolvedValueOnce({ status: 'connected', shop: 'acme.myshopify.com' })

    render(
      <ShopifyPcdPicker
        canManage
        onQuickOAuth={onQuickOAuth}
        onCustomAppConnected={onCustomAppConnected}
      />,
    )

    const webhook = screen.getByTestId('shopify-path-webhook')
    expect(webhook.textContent).toContain('shopify_hmac')
    expect(webhook.textContent).toContain('customer.email')
    expect(webhook.textContent).toContain('shipping_address')
    expect(webhook.textContent).toContain('billing_address')
    expect(webhook.textContent).toContain('phone')

    const composio = screen.getByTestId('shopify-path-composio')
    expect(composio.textContent).toContain('Products & Shop only — Orders require Webhooks or Custom App')
    fireEvent.click(within(composio).getByRole('button', { name: /Continue with Quick OAuth/i }))
    expect(onQuickOAuth).toHaveBeenCalledTimes(1)

    fireEvent.click(screen.getByRole('button', { name: 'Configure Custom App token' }))
    fireEvent.change(screen.getByLabelText('Shopify store domain'), { target: { value: 'acme.myshopify.com' } })
    fireEvent.change(screen.getByLabelText('Shopify Admin API access token'), { target: { value: 'shpat_demo_token' } })
    fireEvent.click(screen.getByRole('button', { name: 'Connect Custom App' }))

    await waitFor(() =>
      expect(api.post).toHaveBeenCalledWith('/api/shopify/custom-app-connect', {
        shop_domain: 'acme.myshopify.com',
        access_token: 'shpat_demo_token',
      }),
    )
    expect(onCustomAppConnected).toHaveBeenCalledWith('acme.myshopify.com')
  })

  it('calls POST /api/composio/connections/sync via apiClient and reports synced count', async () => {
    const onSynced = vi.fn()
    api.post.mockResolvedValueOnce({
      synced: [{ app_name: 'GMAIL', alias: 'default', scope_tier: 'read_only' }],
      skipped: 1,
      total_active: 2,
    })

    render(
      <YourAppsSection
        apps={[]}
        viewMode="grid"
        loading={false}
        searching={false}
        onOpen={() => {}}
        canSyncComposio
        onSynced={onSynced}
      />,
    )

    fireEvent.click(screen.getByTestId('sync-composio-button'))
    await waitFor(() => expect(api.post).toHaveBeenCalledWith('/api/composio/connections/sync'))
    await waitFor(() =>
      expect(screen.getByTestId('sync-composio-status').textContent).toContain('Synced 1 connection from Composio'),
    )
    expect(onSynced).toHaveBeenCalledTimes(1)
  })
})
