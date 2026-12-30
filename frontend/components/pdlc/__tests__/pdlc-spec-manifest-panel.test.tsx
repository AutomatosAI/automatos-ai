/** PRD-325 Wave 1: Living Spec & Context Manifest panel and API helpers. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'

const api = vi.hoisted(() => ({
  get: vi.fn(),
  post: vi.fn(),
  put: vi.fn(),
  patch: vi.fn(),
  delete: vi.fn(),
}))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))

import type { PdlcChangeProof } from '@/lib/api/pdlc'
import {
  amendLivingSpec,
  compileLivingSpec,
  getLivingSpec,
  previewContextPacket,
} from '@/lib/api/pdlc-specs'
import { PdlcSpecManifestPanel } from '../pdlc-spec-manifest-panel'

const BASE_PROOF: PdlcChangeProof = {
  run_id: 'run-325',
  definition_id: 'def-1',
  version: 1,
  title: 'Take a ticket to a merge',
  about: 'acme/api#42',
  state: 'finished',
  outcome: 'passed',
  started_at: '2026-12-29T18:00:00Z',
  ended_at: '2026-12-29T18:05:00Z',
  started_by: 'Alice',
  pr_url: 'https://github.com/acme/api/pull/42',
  repo: 'acme/api',
  pull: 42,
  commit: 'a'.repeat(40),
  branch: 'main',
  is_fork: false,
  newer_commit_available: false,
  latest_pr_commit: null,
  app: null,
  risk: { state: 'done', tier: 'standard', is_sensitive: false, reasons: [], changed_tests: [], error: null },
  check: {
    state: 'done',
    outcome: 'passed',
    passed: true,
    counted: true,
    commit: 'a'.repeat(40),
    tests_run: 10,
    failed_count: 0,
    failed_tests: [],
    main_failed_tests: [],
    new_failed_tests: [],
    log: '',
    why: null,
    error: null,
  },
  policy: {
    policy: 'separate',
    asker_may_approve_standard: false,
    asker_may_approve_sensitive: false,
    sensitive_approvals_needed: 2,
  },
  approvals: { completed: [], pending: [], unlinked_authors: [] },
  github_check: {
    posted: false,
    state: 'off',
    name: null,
    check_run_id: null,
    commit: null,
    branch: null,
    conclusion: null,
    html_url: '',
    why: null,
    error: null,
  },
  audit_trail: [],
}

beforeEach(() => {
  api.get.mockReset()
  api.post.mockReset()
})

afterEach(cleanup)

describe('PdlcSpecManifestPanel', () => {
  it('renders graceful legacy empty state when neither spec nor context_manifests exist', () => {
    render(<PdlcSpecManifestPanel proof={BASE_PROOF} />)

    const panel = screen.getByTestId('pdlc-spec-manifest-panel')
    expect(within(panel).getByTestId('pdlc-spec-manifest-empty').textContent).toContain('pre-PRD-325')
    expect(screen.queryByTestId('pdlc-living-spec-section')).toBeNull()
    expect(screen.queryByTestId('pdlc-context-manifests-section')).toBeNull()
  })

  it('renders Living Spec header, traceability matrix, and Context Manifest breakdown', () => {
    const proof: PdlcChangeProof = {
      ...BASE_PROOF,
      spec: {
        spec_id: 'spec_t42_gm_a1b2c3d4',
        version: 2,
        digest_sha256: 'd'.repeat(64),
        ceremony_tier: 'L2',
        risk_tier: 'sensitive',
        requirements: [
          { id: 'REQ-01', statement: 'Scope webhook replay checks', status: 'active' },
        ],
        acceptance_criteria: [
          { id: 'AC-01', req_ids: ['REQ-01'], statement: 'Cross-workspace replay returns 404', status: 'active' },
        ],
        traceability: {
          ok: true,
          matrix: [
            { req_id: 'REQ-01', ac_id: 'AC-01', verifier_status: 'passed', review_status: 'clean' },
          ],
        },
      },
      context_manifests: [
        {
          step_id: 'change-r1',
          packet_sha256: 'e'.repeat(64),
          total_tokens: 8222,
          token_budget: 12000,
          budget_by_tier: {
            spec_slice: 900,
            touched_files: 4200,
            neighbors_1hop: 2100,
            path_matched_standards: 1022,
            compound_learnings: 0,
          },
          included_count: 6,
          truncated_count: 1,
          excluded_count: 3,
          included: [{ id: 'a.py', tier: 'touched_files', path: 'src/a.py', tokens: 4200 }],
          truncated: [{ id: 'b.py', tier: 'neighbors_1hop', path: 'src/b.py', tokens: 350 }],
          excluded: [{ id: 'c.py', tier: 'neighbors_1hop', path: 'src/c.py', tokens: 900 }],
        },
      ],
    }

    render(<PdlcSpecManifestPanel proof={proof} />)

    const specSection = screen.getByTestId('pdlc-living-spec-section')
    expect(specSection.textContent).toContain('spec_t42_gm_a1b2c3d4')
    expect(specSection.textContent).toContain('v2')
    expect(specSection.textContent).toContain('L2')
    expect(specSection.textContent).toContain('sensitive')
    expect(specSection.textContent).toContain('dddddddddddd')
    expect(specSection.textContent).toContain('REQ-01')
    expect(specSection.textContent).toContain('AC-01')
    expect(specSection.textContent).toContain('passed')
    expect(specSection.textContent).toContain('clean')

    const manifestCard = screen.getByTestId('pdlc-context-manifest-change-r1')
    expect(manifestCard.textContent).toContain('eeeeeeeeeeee')
    expect(manifestCard.textContent).toContain('8,222 / 12,000 tok')
    expect(manifestCard.textContent).toContain('6 included')
    expect(manifestCard.textContent).toContain('1 truncated')
    expect(manifestCard.textContent).toContain('3 excluded')
    expect(manifestCard.textContent).toContain('Repo standards')
    expect(within(manifestCard).getByRole('progressbar').getAttribute('aria-valuenow')).toBe('69')

    fireEvent.click(within(manifestCard).getByText('Manifest items (3)'))
    expect(manifestCard.textContent).toContain('src/a.py')
    expect(manifestCard.textContent).toContain('src/b.py')
    expect(manifestCard.textContent).toContain('src/c.py')
  })

  it('calls fallback rows and surfaces traceability / digest errors when invalid', () => {
    const proof: PdlcChangeProof = {
      ...BASE_PROOF,
      spec: {
        spec_id: 'spec_t99_l0',
        version: 1,
        digest_sha256: 'f'.repeat(64),
        ceremony_tier: 'L0',
        risk_tier: 'routine',
        l0_bypass: true,
        digest_valid: false,
        requirements: [{ id: 'REQ-01', statement: 'Fix typo', status: 'active' }],
        acceptance_criteria: [],
        traceability: { ok: false, orphan_reqs: ['REQ-01'] },
      },
    }

    render(<PdlcSpecManifestPanel proof={proof} />)

    expect(screen.getByText('Digest mismatch')).toBeTruthy()
    expect(screen.getByRole('alert').textContent).toContain('Traceability check failed')
    expect(screen.getByText('L0 micro-fix bypass', { exact: false })).toBeTruthy()
    expect(screen.getByText('missing')).toBeTruthy()
  })

  it('renders pointer-only spec and partial manifest safely without empty badges or bare version', () => {
    const proof: PdlcChangeProof = {
      ...BASE_PROOF,
      spec: {
        deliverable_id: 'deliv-1',
        spec_id: null,
        version: null,
        digest_sha256: null,
      },
      context_manifests: [{}],
    }

    render(<PdlcSpecManifestPanel proof={proof} />)

    const specSection = screen.getByTestId('pdlc-living-spec-section')
    expect(specSection.textContent).toContain('Living Spec deliv-1')
    expect(specSection.textContent).not.toMatch(/\bv(?:\s|·|$)/)
    expect(specSection.textContent).not.toContain('sha256:')
    expect(specSection.textContent).toContain('No requirements or acceptance criteria recorded.')
    const emptyBadges = Array.from(specSection.querySelectorAll('span')).filter(
      (el) => el.className.includes('rounded-full') && el.textContent?.trim() === '',
    )
    expect(emptyBadges).toHaveLength(0)

    const manifestCard = screen.getByTestId('pdlc-context-manifest-preview')
    expect(manifestCard.textContent).toContain('preview')
    expect(manifestCard.textContent).toContain('0 / 0 tok')
  })

  it('guards missing ac.req_ids without crashing and formats manifest item tiers and tokens', () => {
    const proof: PdlcChangeProof = {
      ...BASE_PROOF,
      spec: {
        spec_id: 'spec_legacy',
        version: 1,
        requirements: [{ id: 'REQ-1', statement: 'Verify webhook signature' }],
        acceptance_criteria: [
          // Legacy / partial payload missing req_ids array (single req_id fallback)
          { id: 'AC-1', req_id: 'REQ-1', statement: 'Returns 401 on bad signature', status: 'passed' } as unknown as {
            id: string
            req_ids: readonly string[]
            statement: string
            status: string
          },
        ],
      },
      context_manifests: [
        {
          step_id: 'plan',
          packet_sha256: 'f'.repeat(64),
          total_tokens: 4820,
          token_budget: 12000,
          included: [{ id: 'orders.py', tier: 'touched_files', path: 'src/orders.py', tokens: 1420 }],
        },
      ],
    }

    render(<PdlcSpecManifestPanel proof={proof} />)
    const specSection = screen.getByTestId('pdlc-living-spec-section')
    expect(specSection.textContent).toContain('REQ-1')
    expect(specSection.textContent).toContain('AC-1')
    const manifestCard = screen.getByTestId('pdlc-context-manifest-plan')
    const itemRow = manifestCard.querySelector('tbody tr')
    expect(itemRow).not.toBeNull()
    expect(itemRow?.textContent).toContain('Touched files')
    expect(itemRow?.textContent).toContain('src/orders.py')
    expect(itemRow?.textContent).toContain('1,420')
  })
})

describe('pdlc-specs API helpers', () => {
  it('routes all calls through apiClient with encoded IDs', async () => {
    api.get.mockResolvedValueOnce({})
    api.post.mockResolvedValue({})

    await getLivingSpec('deliv/1')
    expect(api.get).toHaveBeenCalledWith('/api/v1/pdlc/specs/deliv%2F1')

    await compileLivingSpec({ message_id: 'm1', card_id: 'c1', commit_to_repo: true })
    expect(api.post).toHaveBeenCalledWith('/api/v1/pdlc/specs/compile', {
      message_id: 'm1',
      card_id: 'c1',
      commit_to_repo: true,
    })

    await amendLivingSpec('deliv/1', { reason: 'tighten', risk_tier: 'sensitive' })
    expect(api.post).toHaveBeenCalledWith('/api/v1/pdlc/specs/deliv%2F1/amend', {
      reason: 'tighten',
      risk_tier: 'sensitive',
    })

    await previewContextPacket({ app_id: 'app-1', touched_files: ['a.py'], budget_tokens: 12000 })
    expect(api.post).toHaveBeenCalledWith('/api/v1/pdlc/context-packets/preview', {
      app_id: 'app-1',
      touched_files: ['a.py'],
      budget_tokens: 12000,
    })
  })
})
