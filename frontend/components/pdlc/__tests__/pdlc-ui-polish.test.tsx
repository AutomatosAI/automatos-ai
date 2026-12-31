/** Regression tests for PDLC UI/UX & Ledger Studio polish fixes. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'

const workspaceState = vi.hoisted(() => ({
  id: 'ws-1',
  role: 'admin' as 'owner' | 'admin' | 'editor' | 'viewer',
}))
const api = vi.hoisted(() => ({
  get: vi.fn(),
  post: vi.fn(),
  put: vi.fn(),
  patch: vi.fn(),
  delete: vi.fn(),
}))

vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => window.location.pathname,
}))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspaceOptional: () => ({ workspace: { id: workspaceState.id, role: workspaceState.role } }),
}))
vi.mock('@/hooks/use-studio-theme', () => ({ useIsStudio: () => false }))
vi.mock('@/components/theme-host/placement-slot', async (importOriginal) => {
  const actual = await importOriginal<Record<string, unknown>>()
  return { ...actual, PlacementSlot: () => null, usePlacementBase: () => 'classic' }
})
vi.mock('sonner', () => ({ toast: { error: vi.fn() } }))
vi.mock('@/lib/rooms/api', () => ({ deleteRoom: vi.fn(), leaveRoom: vi.fn(), removeRoomMember: vi.fn(), addRoomMember: vi.fn() }))
vi.mock('@/hooks/use-room-candidates', () => ({
  CANDIDATES_FAILED: 'x',
  useRoomCandidates: () => ({ people: [], agents: [], loading: false, error: null }),
}))

import type { PdlcApp, PdlcChangeProof, PdlcIncidentContextItem, PdlcReleaseRecord } from '@/lib/api/pdlc'
import { roomAbilities } from '@/lib/rooms/permissions'
import type { Room } from '@/lib/rooms/types'
import { RoomHeader } from '@/components/rooms/room-header'
import { PdlcAppsView } from '../pdlc-apps-view'
import {
  filterDuplicateChangedTestReasons,
  formatImageRefWithoutDigest,
  formatUtcTimestamp,
} from '../pdlc-change-proof-helpers'
import { PdlcChangeProofView } from '../pdlc-change-proof-view'
import { PdlcIncidentContextBanner } from '../pdlc-incident-context-banner'

const COMMIT_A = 'a'.repeat(40)
const DIGEST_A = `sha256:${'1'.repeat(64)}`
const ISO_MICRO = '2026-12-26T02:12:15.703544+00:00'
const ISO_ROLLBACK = '2026-12-26T03:45:00.123456+00:00'

function makeRelease(overrides: Partial<PdlcReleaseRecord> = {}): PdlcReleaseRecord {
  return {
    id: 'rel-polish-1',
    workspace_id: 'ws-1',
    app_id: 'app-1',
    app_name: 'pdlc-sandbox-demo',
    repository: 'acme/pdlc-sandbox-demo',
    source_run_id: 'run-polish-1',
    release_run_id: 'run-rel-1',
    change_proposal_id: 'prop-1',
    rollback_proposal_id: null,
    commit_sha: COMMIT_A,
    image_digest: DIGEST_A,
    image_ref: `ghcr.io/acme/pdlc-sandbox-demo@${DIGEST_A}`,
    provenance_verified: true,
    provenance_summary: {},
    status: 'released',
    signed_by: ['Alice'],
    released_by: 1,
    released_by_name: 'Alice',
    released_at: ISO_MICRO,
    rolled_back_at: ISO_ROLLBACK,
    created_at: ISO_MICRO,
    updated_at: ISO_MICRO,
    proposal: null,
    rollback: null,
    incidents: [],
    ...overrides,
  }
}

function makeProof(overrides: Partial<PdlcChangeProof> = {}): PdlcChangeProof {
  return {
    run_id: 'run-polish-1',
    definition_id: 'def-1',
    version: 1,
    workflow_kind: 'ticket_to_merge',
    title: 'Take a ticket to a merge',
    about: 'acme/pdlc-sandbox-demo#7',
    state: 'finished',
    outcome: 'done',
    started_at: ISO_MICRO,
    ended_at: ISO_MICRO,
    started_by: 'Alice',
    pr_url: 'https://github.com/acme/pdlc-sandbox-demo/pull/7',
    repo: 'acme/pdlc-sandbox-demo',
    pull: 7,
    commit: COMMIT_A,
    branch: 'main',
    is_fork: false,
    newer_commit_available: false,
    latest_pr_commit: null,
    app: {
      id: 'app-1',
      name: 'pdlc-sandbox-demo',
      repository: 'acme/pdlc-sandbox-demo',
      folder: '.',
      default_branch: 'main',
      level: 'releasable',
    },
    risk: {
      state: 'done',
      tier: 'sensitive',
      is_sensitive: true,
      reasons: [
        'Touched sensitive path: auth/.',
        'Changed or removed test file(s): tests/test_server.py.',
      ],
      changed_tests: ['tests/test_server.py'],
      error: null,
    },
    check: {
      state: 'done',
      outcome: 'passed',
      passed: true,
      counted: true,
      commit: COMMIT_A,
      tests_run: 12,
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
      posted: true,
      state: 'done',
      name: 'automatos/approved (main)',
      check_run_id: 1,
      commit: COMMIT_A,
      branch: 'main',
      conclusion: 'success',
      html_url: '',
      why: null,
      error: null,
    },
    provenance: {
      state: 'done',
      verified: true,
      mode: 'github_attestations',
      digest: DIGEST_A,
      image_ref: `ghcr.io/acme/pdlc-sandbox-demo@${DIGEST_A}`,
    },
    releases: [makeRelease()],
    incidents: [
      {
        link_id: 'inc-1',
        release_id: 'rel-polish-1',
        link_kind: 'auto',
        match_reason: 'service_label:demo',
        linked_by: null,
        created_at: ISO_MICRO,
        incident_room_id: '11111111-2222-3333-4444-555555555555',
        room_title: 'SEV-1 Error spike',
        room_kind: 'incident',
        incident_task_id: null,
        task_title: null,
        task_status: null,
      },
    ],
    audit_trail: [
      {
        id: 101,
        action: 'pdlc_release:verified',
        actor_type: 'user',
        actor_id: 1,
        actor_name: 'Alice',
        created_at: ISO_MICRO,
        details: {},
      },
    ],
    ...overrides,
  }
}

beforeEach(() => {
  workspaceState.role = 'admin'
  api.get.mockReset()
  api.post.mockReset()
  api.put.mockReset()
  api.patch.mockReset()
  api.delete.mockReset()
})

afterEach(cleanup)

describe('PDLC proof helper formatting', () => {
  it('formats microsecond, naive, and offset ISO-8601 timestamps in UTC, rejects non-ISO strings, and strips duplicate digests', () => {
    expect(formatUtcTimestamp(ISO_MICRO)).toBe('Dec 26, 2026, 02:12 UTC')
    expect(formatUtcTimestamp('2026-12-26T02:12:15')).toBe('Dec 26, 2026, 02:12 UTC')
    expect(formatUtcTimestamp('2026-12-26 02:12:15.703544')).toBe('Dec 26, 2026, 02:12 UTC')
    expect(formatUtcTimestamp('2026-12-26T04:12:00+02:00')).toBe('Dec 26, 2026, 02:12 UTC')
    expect(formatUtcTimestamp('2026-12-25T21:12:00-05:00')).toBe('Dec 26, 2026, 02:12 UTC')
    expect(formatUtcTimestamp('0')).toBe('0')
    expect(formatUtcTimestamp('not-a-date')).toBe('not-a-date')
    expect(formatUtcTimestamp(null)).toBe('')
    expect(formatUtcTimestamp(undefined)).toBe('')
    expect(formatUtcTimestamp('')).toBe('')
    expect(formatUtcTimestamp('   ')).toBe('')
    expect(formatImageRefWithoutDigest(`ghcr.io/acme/app@${DIGEST_A}`, DIGEST_A)).toBe('ghcr.io/acme/app')
    expect(formatImageRefWithoutDigest('ghcr.io/acme/app:v1', DIGEST_A)).toBe('ghcr.io/acme/app:v1')
    expect(
      filterDuplicateChangedTestReasons(
        ['Touched auth/.', 'Changed or removed test file(s): tests/a.py.'],
        ['tests/a.py'],
      ),
    ).toEqual(['Touched auth/.'])
    expect(
      filterDuplicateChangedTestReasons(['Changed or removed test file(s): tests/a.py.'], []),
    ).toEqual(['Changed or removed test file(s): tests/a.py.'])
  })
})

describe('PdlcChangeProofView polish regressions', () => {
  it('renders verdict strip with anchor links, deduplicates changed-test risk bullets, formats timestamps, and avoids repeating release digest', async () => {
    api.get.mockResolvedValueOnce(makeProof())

    render(<PdlcChangeProofView runId="run-polish-1" />)

    const strip = await screen.findByTestId('pdlc-verdict-strip')
    expect(strip.textContent).toContain('Sensitive')
    expect(strip.textContent).toContain('12/12 passed')
    expect(strip.textContent).toContain('Provenance verified')
    const releasesAnchor = screen.getByRole('link', { name: /1 release/i })
    expect(releasesAnchor).toHaveAttribute('href', '#pdlc-releases')
    const incidentsAnchor = screen.getByRole('link', { name: /1 incident/i })
    expect(incidentsAnchor).toHaveAttribute('href', '#pdlc-incidents')
    expect(screen.getByTestId('pdlc-releases-section')).toHaveAttribute('id', 'pdlc-releases')
    expect(screen.getByTestId('pdlc-incidents-section')).toHaveAttribute('id', 'pdlc-incidents')

    // Risk section deduplicates "Changed or removed test file(s): ..." while keeping other reasons and the callout
    const riskSection = screen.getByTestId('pdlc-risk-section')
    expect(riskSection.textContent).toContain('Touched sensitive path: auth/.')
    expect(riskSection.textContent).not.toContain('Changed or removed test file(s):')
    expect(riskSection.textContent).toContain('Changed or removed test files')
    expect(riskSection.textContent).toContain('tests/test_server.py')

    // Timestamps are human-readable UTC while preserving exact ISO-8601 in <time dateTime title>
    const timeNodes = document.querySelectorAll('time')
    expect(timeNodes.length).toBeGreaterThanOrEqual(3)
    const auditTime = Array.from(timeNodes).find((el) => el.getAttribute('dateTime') === ISO_MICRO)
    expect(auditTime?.textContent).toBe('Dec 26, 2026, 02:12 UTC')
    expect(auditTime).toHaveAttribute('title', ISO_MICRO)
    const rollbackTime = Array.from(timeNodes).find((el) => el.getAttribute('dateTime') === ISO_ROLLBACK)
    expect(rollbackTime?.textContent).toBe('Dec 26, 2026, 03:45 UTC')
    expect(rollbackTime).toHaveAttribute('title', ISO_ROLLBACK)

    // Digest is exposed via data-digest/title and not duplicated in the Image repository line
    const releasesSection = screen.getByTestId('pdlc-releases-section')
    const digestEl = releasesSection.querySelector(`[data-digest="${DIGEST_A}"]`)
    expect(digestEl).toBeTruthy()
    expect(digestEl).toHaveAttribute('title', DIGEST_A)
    expect(releasesSection.textContent).toContain('Image: ghcr.io/acme/pdlc-sandbox-demo')
    expect(releasesSection.textContent).not.toContain(`ghcr.io/acme/pdlc-sandbox-demo@${DIGEST_A}`)
  })

  it('does not show pending copy when only a changed-test reason existed and was deduplicated', async () => {
    api.get.mockResolvedValueOnce(
      makeProof({
        risk: {
          state: 'done',
          tier: 'sensitive',
          is_sensitive: true,
          reasons: ['Changed or removed test file(s): tests/test_server.py.'],
          changed_tests: ['tests/test_server.py'],
          error: null,
        },
      }),
    )

    render(<PdlcChangeProofView runId="run-polish-1" />)
    const riskSection = await screen.findByTestId('pdlc-risk-section')
    expect(riskSection.textContent).not.toContain('Risk evaluation has not completed yet.')
    expect(riskSection.textContent).toContain('tests/test_server.py')
  })

  it('enforces fail-closed verdicts for release_build alert rules, refused provenance, failed check/build without outcome, and omits dead anchors', async () => {
    api.get.mockResolvedValueOnce(
      makeProof({
        workflow_kind: 'release_build',
        state: 'failed',
        risk: { state: 'off', tier: null, is_sensitive: false, reasons: [], changed_tests: [], error: null },
        alert_rules: {
          state: 'failed',
          outcome: 'passed',
          passed: false,
          skipped: false,
          rules_checked: 2,
          tests_run: 1,
          runbook_found: true,
          log: '',
          why: '',
          error: 'Rule syntax error',
        },
        provenance: {
          state: 'failed',
          verified: true,
          mode: 'github_attestations',
          digest: DIGEST_A,
          error: 'Signature mismatch',
        },
        releases: [],
        incidents: [],
      }),
    )

    render(<PdlcChangeProofView runId="run-polish-1" />)
    const strip = await screen.findByTestId('pdlc-verdict-strip')
    expect(strip.textContent).toContain('Alert rules')
    expect(strip.textContent).toContain('Failed')
    expect(strip.textContent).toContain('Provenance refused')
    expect(strip.querySelector('a[href="#pdlc-releases"]')).toBeNull()
    expect(strip.querySelector('a[href="#pdlc-incidents"]')).toBeNull()

    cleanup()
    api.get.mockResolvedValueOnce(
      makeProof({
        workflow_kind: 'ticket_to_merge',
        state: 'running',
        check: {
          state: 'failed',
          outcome: null,
          passed: false,
          counted: null,
          commit: COMMIT_A,
          tests_run: null,
          failed_count: null,
          failed_tests: [],
          main_failed_tests: [],
          new_failed_tests: [],
          log: '',
          why: null,
          error: 'Sandbox crashed',
        },
        provenance: undefined,
        container_build: {
          state: 'failed',
          outcome: null,
          passed: false,
          skipped: false,
          digest: '',
          oci_tar_sha256: '',
          dockerfile: 'Dockerfile',
          context: '.',
          log: '',
          error: 'Build daemon error',
        },
        releases: [],
        incidents: [],
      }),
    )

    render(<PdlcChangeProofView runId="run-polish-1" />)
    const strip2 = await screen.findByTestId('pdlc-verdict-strip')
    expect(strip2.textContent).toContain('Tests')
    expect(strip2.textContent).toContain('Failed')
    expect(strip2.textContent).toContain('Build failed')
    expect(strip2.textContent).not.toContain('Not built')
    expect(strip2.querySelector('a[href="#pdlc-releases"]')).toBeNull()
    expect(strip2.querySelector('a[href="#pdlc-incidents"]')).toBeNull()
  })
})

describe('PdlcIncidentContextBanner primary CTA and collapse toggle', () => {
  it('renders primary What changed? CTA and collapses/expands to a compact single-line summary bar', async () => {
    const item: PdlcIncidentContextItem = {
      link_id: 'link-1',
      link_kind: 'auto',
      match_reason: 'service_label:demo',
      linked_at: ISO_MICRO,
      release_id: 'rel-1',
      run_id: 'run-proof-1',
      source_run_id: 'run-proof-1',
      release_run_id: 'run-rel-1',
      change_proof_url: '/pdlc/changes/run-proof-1',
      app_id: 'app-1',
      app_name: 'pdlc-sandbox-demo',
      repository: 'acme/pdlc-sandbox-demo',
      commit_sha: COMMIT_A,
      image_digest: DIGEST_A,
      image_ref: null,
      release_status: 'released',
      released_at: ISO_MICRO,
      rolled_back_at: null,
      approved_by: ['Alice'],
      signed_by: ['Bob'],
      tests_summary: { outcome: 'passed', passed: true, tests_run: 5, failed_count: 0 },
      pr_url: null,
    }
    api.get.mockResolvedValueOnce({ room_id: '11111111-2222-3333-4444-555555555555', task_id: null, items: [item] })

    render(<PdlcIncidentContextBanner roomId="11111111-2222-3333-4444-555555555555" />)

    const cta = await screen.findByRole('link', { name: 'What changed?' })
    expect(cta.className).toContain('bg-primary')
    expect(cta.className).toContain('text-primary-foreground')

    const toggle = screen.getByRole('button', { name: 'Hide details' })
    expect(toggle).toHaveAttribute('aria-expanded', 'true')
    const controlsId = toggle.getAttribute('aria-controls')
    expect(controlsId).toBeTruthy()
    expect(document.getElementById(controlsId!)).toBeTruthy()
    expect(screen.getByText('5/5 passed')).toBeTruthy()

    fireEvent.click(toggle)
    const collapsedToggle = screen.getByRole('button', { name: 'Show details' })
    expect(collapsedToggle).toHaveAttribute('aria-expanded', 'false')
    expect(collapsedToggle.getAttribute('aria-controls')).toBeNull()
    expect(screen.getByTestId('pdlc-incident-context-banner').textContent).toContain(
      'Recent release linked to this incident (1) · pdlc-sandbox-demo',
    )
    expect(screen.queryByText('5/5 passed')).toBeNull()
    expect(screen.getByRole('link', { name: 'What changed?' })).toHaveAttribute('href', '/pdlc/changes/run-proof-1')

    fireEvent.click(collapsedToggle)
    expect(screen.getByRole('button', { name: 'Hide details' })).toHaveAttribute('aria-expanded', 'true')
    expect(screen.getByText('5/5 passed')).toBeTruthy()
  })

  it('resets collapse state when roomId switches and blocks unsafe change_proof_url when collapsed', async () => {
    const baseItem: PdlcIncidentContextItem = {
      link_id: 'link-1',
      link_kind: 'auto',
      match_reason: 'service_label:demo',
      linked_at: ISO_MICRO,
      release_id: 'rel-1',
      run_id: 'run-proof-1',
      source_run_id: 'run-proof-1',
      release_run_id: 'run-rel-1',
      change_proof_url: '/pdlc/changes/run-proof-1',
      app_id: 'app-1',
      app_name: 'pdlc-sandbox-demo',
      repository: 'acme/pdlc-sandbox-demo',
      commit_sha: COMMIT_A,
      image_digest: DIGEST_A,
      image_ref: null,
      release_status: 'released',
      released_at: ISO_MICRO,
      rolled_back_at: null,
      approved_by: ['Alice'],
      signed_by: ['Bob'],
      tests_summary: { outcome: 'passed', passed: true, tests_run: 5, failed_count: 0 },
      pr_url: null,
    }
    const roomA = '11111111-2222-3333-4444-555555555555'
    const roomB = '99999999-2222-3333-4444-555555555555'
    api.get
      .mockResolvedValueOnce({ room_id: roomA, task_id: null, items: [baseItem] })
      .mockResolvedValueOnce({
        room_id: roomB,
        task_id: null,
        items: [{ ...baseItem, link_id: 'link-2', change_proof_url: 'javascript:alert(1)' }],
      })

    const { rerender } = render(<PdlcIncidentContextBanner roomId={roomA} />)
    fireEvent.click(await screen.findByRole('button', { name: 'Hide details' }))
    expect(screen.getByRole('button', { name: 'Show details' })).toHaveAttribute('aria-expanded', 'false')

    rerender(<PdlcIncidentContextBanner roomId={roomB} />)
    const resetToggle = await screen.findByRole('button', { name: 'Hide details' })
    expect(resetToggle).toHaveAttribute('aria-expanded', 'true')
    fireEvent.click(resetToggle)
    expect(screen.getByRole('button', { name: 'Show details' })).toHaveAttribute('aria-expanded', 'false')
    expect(screen.queryByRole('link', { name: 'What changed?' })).toBeNull()
  })
})

describe('PdlcAppsView responsive controls and RoomHeader pluralization', () => {
  it('renders readable app select, responsive baseline SHA input placeholder, and Releasable badge', async () => {
    const app: PdlcApp = {
      id: 'app-rel',
      workspace_id: 'ws-1',
      name: 'pdlc-sandbox-demo',
      repository: 'acme/pdlc-sandbox-demo',
      folder: '.',
      default_branch: 'main',
      setup_command: 'pip install -e .',
      check_command: 'pytest',
      junit_report_path: 'junit.xml',
      sandbox_image: 'python:3.12-slim',
      timeout_seconds: 600,
      owner_user_id: 1,
      level: 'releasable',
      allow_forks: false,
      package_mirror_url: null,
      allow_public_registries: false,
      sensitive_paths: [],
      container_build_enabled: true,
      main_baseline: null,
      detected_config: null,
      created_at: ISO_MICRO,
      updated_at: ISO_MICRO,
    }
    api.get.mockImplementation(async (path: string) => {
      if (path === '/api/v1/pdlc/apps') return { items: [app], total: 1 }
      if (path === '/api/v1/pdlc/apps/app-rel/protection') {
        return {
          app_id: 'app-rel',
          repository: app.repository,
          branch: 'main',
          status: 'protected',
          protected: true,
          requires_check: true,
          requires_our_app: true,
          expected_check_name: 'automatos/approved (main)',
          expected_app_id: 1,
          missing_reasons: [],
        }
      }
      if (path.startsWith('/api/v1/pdlc/changes')) return { items: [], total: 0 }
      if (path === '/api/v1/pdlc/approval-policy') {
        return {
          policy: 'separate',
          is_default: true,
          updated_by: null,
          updated_at: null,
          asker_may_approve_standard: false,
          asker_may_approve_sensitive: false,
          sensitive_approvals_needed: 2,
        }
      }
      if (path === '/api/v1/pdlc/github-link') return { linked: false, link: null }
      throw new Error(`Unexpected GET ${path}`)
    })

    render(<PdlcAppsView />)

    expect(await screen.findByText('Releasable')).toBeTruthy()
    expect(screen.getByText('Container build')).toBeTruthy()
    const select = screen.getByLabelText('App')
    expect(select.className).toContain('min-w-0')
    const shaInput = screen.getByLabelText('Baseline commit SHA for pdlc-sandbox-demo')
    expect(shaInput).toHaveAttribute('placeholder', '40-char commit SHA on main')
  })

  it('pluralizes people and agents cleanly in RoomHeader', async () => {
    const baseRoom: Room = {
      id: 'room-1',
      title: 'Incident Room',
      roomKind: 'channel',
      createdAt: null,
      updatedAt: null,
      myRole: 'owner',
      memberCount: 1,
      peopleCount: 1,
      agentCount: 0,
      members: [{ type: 'user', id: 1, name: 'Alice', role: 'owner', addedAt: null }],
    }
    const abilities = roomAbilities({ workspaceRole: 'admin', myRole: 'owner', onePerson: false })

    const { rerender } = render(
      <RoomHeader
        room={baseRoom}
        abilities={abilities}
        me={1}
        workspaceId="ws-1"
        onChanged={vi.fn()}
        onGone={vi.fn()}
      />,
    )
    expect(screen.getByText('1 person · 0 agents')).toBeTruthy()

    rerender(
      <RoomHeader
        room={{ ...baseRoom, peopleCount: 2, agentCount: 1 }}
        abilities={abilities}
        me={1}
        workspaceId="ws-1"
        onChanged={vi.fn()}
        onGone={vi.fn()}
      />,
    )
    await waitFor(() => expect(screen.getByText('2 people · 1 agent')).toBeTruthy())
  })
})
