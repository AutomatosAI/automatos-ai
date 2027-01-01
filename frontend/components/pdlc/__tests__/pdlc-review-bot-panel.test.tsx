/** PRD-323 Wave 2: PR Review Bot Studio UI panel, findings drawer, YAML configurator, and tab wiring. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'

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

import type { PdlcApp } from '@/lib/api/pdlc'
import type {
  PdlcReviewBotConfig,
  PdlcReviewRunDetail,
  PdlcReviewRunsResponse,
} from '@/lib/api/pdlc-reviews'
import { PdlcReviewsPage } from '../front/reviews-page'
import { PdlcReviewBotPanel } from '../pdlc-review-bot-panel'
import { reviewName, reviewResult } from '../pdlc-review-words'
import { ENGINEERS_WORDS, textOutsideEngineers } from './support/plain-words'

const SAMPLE_APPS: PdlcApp[] = [
  {
    id: 'app-1',
    workspace_id: 'ws-1',
    name: 'Checkout API',
    repository: 'acme/checkout',
    folder: '.',
    default_branch: 'main',
    setup_command: 'pip install -r requirements.txt',
    check_command: 'pytest',
    junit_report_path: 'junit.xml',
    sandbox_image: 'python:3.12-slim',
    timeout_seconds: 600,
    owner_user_id: 1,
    level: 'checkable',
    allow_forks: false,
    package_mirror_url: null,
    allow_public_registries: false,
    sensitive_paths: [],
    main_baseline: null,
    detected_config: null,
    created_at: '2026-12-29T00:00:00Z',
    updated_at: '2026-12-29T00:00:00Z',
  },
]

const SAMPLE_RUNS_RESPONSE: PdlcReviewRunsResponse = {
  runs: [
    {
      run_id: 'rev-1',
      state: 'finished',
      outcome: 'changes_requested',
      repo: 'acme/checkout',
      pull: 42,
      commit: '1234567890abcdef1234567890abcdef12345678',
      branch: 'feat/billing',
      started_at: '2026-12-29T08:00:00Z',
      ended_at: '2026-12-29T08:02:00Z',
      summary: 'Found 1 blocker and 1 minor issue.',
      blocking: true,
      inline_count: 3,
      demoted_count: 1,
      resolved_stale_count: 2,
      findings_count: 2,
      review_url: 'https://github.com/acme/checkout/pull/42#pullrequestreview-99',
      check_url: 'https://github.com/acme/checkout/runs/555',
      event: 'pull_request',
    },
    {
      run_id: 'rev-2',
      state: 'finished',
      outcome: 'approved',
      repo: 'acme/checkout',
      pull: 43,
      commit: 'abcdef1234567890abcdef1234567890abcdef12',
      branch: 'chore/docs',
      started_at: '2026-12-29T08:10:00Z',
      ended_at: '2026-12-29T08:11:00Z',
      summary: 'No issues found.',
      blocking: false,
      inline_count: 0,
      demoted_count: 0,
      resolved_stale_count: 0,
      findings_count: 0,
      review_url: 'javascript:alert(1)',
      check_url: 'http://insecure.example.com/check',
      event: 'pull_request',
    },
  ],
  metrics: {
    total_reviews: 10,
    completed_reviews: 8,
    blocking_reviews: 2,
    total_inline_comments: 15,
    total_demoted_comments: 5,
    inline_anchor_rate: 0.75,
    total_resolved_stale: 6,
  },
}

const SAMPLE_DETAIL: PdlcReviewRunDetail = {
  ...SAMPLE_RUNS_RESPONSE.runs[0],
  findings: [
    {
      path: 'src/billing.py',
      line: 84,
      side: 'RIGHT',
      severity: 'blocker',
      title: 'Missing idempotency key on charge creation',
      body: 'Pass an idempotency key to prevent duplicate charges on retry.',
      fingerprint: 'fp-billing-84',
    },
    {
      path: 'src/billing.py',
      line: 120,
      side: 'RIGHT',
      severity: 'minor',
      title: 'Consider narrowing broad exception catch',
      body: 'Catch PaymentGatewayError specifically.',
      fingerprint: 'fp-billing-120',
    },
  ],
}

const SAMPLE_CONFIG: PdlcReviewBotConfig = {
  enabled: true,
  triggers: ['opened', 'synchronize'],
  lenses: ['appsec', 'correctness'],
  min_severity: 'major',
  block_on: 'major',
  ignore_paths: ['docs/**', '**/*.snap'],
  max_comments: 8,
  auto_resolve: false,
  check_name: 'automatos/review',
}

beforeEach(() => {
  vi.stubGlobal('ResizeObserver', class { observe() {} unobserve() {} disconnect() {} })
  workspaceState.role = 'admin'
  api.get.mockReset()
  api.post.mockReset()
  api.put.mockReset()
  api.patch.mockReset()
  api.delete.mockReset()
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('PdlcReviewBotPanel', () => {
  it('renders KPI metrics strip and sanitizes non-https external links', async () => {
    api.get.mockResolvedValueOnce(SAMPLE_RUNS_RESPONSE)

    render(<PdlcReviewBotPanel apps={SAMPLE_APPS} />)

    const strip = await screen.findByTestId('pdlc-review-metrics-strip')
    expect(strip.textContent).toContain('10reviews counted here')
    expect(strip.textContent).toContain('2of them found something that must be fixed first')
    const numbers = screen.getByTestId('pdlc-review-metrics-engineers')
    expect(numbers.closest('details')).not.toHaveAttribute('open')
    expect(numbers.textContent).toContain('8 completed')
    expect(numbers.textContent).toContain('75%')
    expect(numbers.textContent).toContain('15 inline · 5 demoted')
    expect(numbers.textContent).toContain('Auto-resolved stale threads: 6')

    const row1 = screen.getByRole('article', { name: 'Review of change 42 to Checkout API' })
    expect(row1.textContent).toContain('Found 2 things, at least 1 must be fixed first')
    expect(row1.textContent).toContain('Ended Dec 29, 2026, 08:02 UTC')
    expect(row1.textContent).not.toContain('1234567')
    fireEvent.click(within(row1).getByRole('button', { name: 'See what it found' }))
    expect(within(row1).getByText('1234567').closest('details')).not.toHaveAttribute('open')
    expect(within(row1).getByText('feat/billing').closest('details')).toBeTruthy()
    expect(within(row1).getByRole('link', { name: /Check run/i, hidden: true })).toHaveAttribute(
      'href',
      'https://github.com/acme/checkout/runs/555',
    )
    expect(within(row1).getByRole('link', { name: 'Read it on GitHub' })).toHaveAttribute(
      'href',
      'https://github.com/acme/checkout/pull/42#pullrequestreview-99',
    )

    // Unsafe javascript: and http:// URLs must be suppressed
    const row2 = screen.getByRole('article', { name: 'Review of change 43 to Checkout API' })
    expect(row2.textContent).toContain('Nothing that must be fixed')
    fireEvent.click(within(row2).getByRole('button', { name: 'See what it found' }))
    expect(within(row2).queryByRole('link', { name: /Read it on/i, hidden: true })).toBeNull()
    expect(within(row2).queryByRole('link', { name: /Check run/i, hidden: true })).toBeNull()
  })

  it('starts a review of one change on happy path, refreshes list, and shows 409/422 error alerts', async () => {
    api.get
      .mockResolvedValueOnce(SAMPLE_RUNS_RESPONSE)
      .mockResolvedValueOnce(SAMPLE_RUNS_RESPONSE)
    api.post
      .mockResolvedValueOnce({
        run_id: 'rev-new-4',
        repo: 'acme/checkout',
        pull: 4,
        commit: 'deadbeef12345678',
        branch: 'feat/x',
        pr_url: 'https://github.com/acme/checkout/pull/4',
        state: 'queued',
      })
      .mockRejectedValueOnce({
        message: 'Conflict',
        body: { detail: { message: 'Review already running for acme/checkout#4.' } },
      })

    render(<PdlcReviewBotPanel apps={SAMPLE_APPS} />)

    expect(await screen.findByRole('heading', { name: 'Review a change now' })).toBeTruthy()
    const input = await screen.findByLabelText('The link to it, on GitHub or GitLab')
    fireEvent.change(input, { target: { value: 'https://github.com/acme/checkout/pull/4' } })
    fireEvent.click(screen.getByRole('button', { name: 'Review it' }))

    await waitFor(() => {
      expect(api.post).toHaveBeenCalledWith('/api/v1/pdlc/reviews/start', {
        pr_url: 'https://github.com/acme/checkout/pull/4',
      })
      expect(api.get).toHaveBeenCalledTimes(2)
    })
    expect(await screen.findByText(/^The review of/)).toHaveTextContent('The review of change 4 in acme/checkout has started.')
    expect(screen.getByRole('link', { name: 'Open the change' })).toHaveAttribute(
      'href',
      'https://github.com/acme/checkout/pull/4',
    )

    fireEvent.change(input, { target: { value: 'https://github.com/acme/checkout/pull/4' } })
    fireEvent.click(screen.getByRole('button', { name: 'Review it' }))
    expect(await screen.findByText('Review already running for acme/checkout#4.')).toBeTruthy()
  })

  it('expands a review run to lazily fetch and render structured findings', async () => {
    api.get.mockImplementation(async (path: string) => {
      if (path.startsWith('/api/v1/pdlc/reviews/runs?')) return SAMPLE_RUNS_RESPONSE
      if (path === '/api/v1/pdlc/reviews/runs/rev-1') return SAMPLE_DETAIL
      throw new Error(`Unexpected GET ${path}`)
    })

    render(<PdlcReviewBotPanel apps={SAMPLE_APPS} />)

    const row = await screen.findByRole('article', { name: 'Review of change 42 to Checkout API' })
    fireEvent.click(within(row).getByRole('button', { name: 'See what it found' }))

    const findingsBox = await screen.findByTestId('pdlc-review-findings-rev-1')
    expect(api.get).toHaveBeenCalledWith('/api/v1/pdlc/reviews/runs/rev-1')
    await within(findingsBox).findByText('Missing idempotency key on charge creation')
    expect(findingsBox.textContent).toContain('Very serious')
    const where = within(findingsBox).getByRole('list', { name: 'Where each finding is', hidden: true })
    expect(where.closest('details')).not.toHaveAttribute('open')
    expect(where.textContent).toContain('blocker · src/billing.py:84 (RIGHT)')
    expect(findingsBox.textContent).toContain('Missing idempotency key on charge creation')
    expect(findingsBox.textContent).toContain('Pass an idempotency key to prevent duplicate charges on retry.')
    expect(findingsBox.textContent).toContain('Small')
    expect(where.textContent).toContain('minor')

    // Collapsing and re-expanding uses cached detail without refetching
    fireEvent.click(within(row).getByRole('button', { name: 'Hide what it found' }))
    expect(screen.queryByTestId('pdlc-review-findings-rev-1')).toBeNull()
    fireEvent.click(within(row).getByRole('button', { name: 'See what it found' }))
    expect(await screen.findByTestId('pdlc-review-findings-rev-1')).toBeTruthy()
    expect(api.get.mock.calls.filter(([p]) => p === '/api/v1/pdlc/reviews/runs/rev-1')).toHaveLength(1)
  })

  it('loads repo config, validates edits, generates normalized YAML, and copies to clipboard', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined)
    Object.defineProperty(navigator, 'clipboard', {
      value: { writeText },
      configurable: true,
    })

    api.get.mockImplementation(async (path: string) => {
      if (path.startsWith('/api/v1/pdlc/reviews/runs?')) return SAMPLE_RUNS_RESPONSE
      if (path === '/api/v1/pdlc/reviews/config?repo=acme%2Fcheckout') {
        return {
          repo: 'acme/checkout',
          source: 'repo',
          config: SAMPLE_CONFIG,
          yaml: 'enabled: true\nblock_on: major\nmax_comments: 8\n',
        }
      }
      throw new Error(`Unexpected GET ${path}`)
    })
    api.post.mockResolvedValueOnce({
      valid: true,
      config: { ...SAMPLE_CONFIG, block_on: 'blocker', max_comments: 12, auto_resolve: true, ignore_paths: ['vendor/**'] },
      yaml: 'enabled: true\nblock_on: blocker\nmax_comments: 12\nauto_resolve: true\nignore_paths:\n  - vendor/**\n',
    })

    render(<PdlcReviewBotPanel apps={SAMPLE_APPS} />)

    await screen.findByTestId('pdlc-review-config-editor')
    fireEvent.click(screen.getByRole('button', { name: 'Load its settings' }))

    await waitFor(() => {
      expect(api.get).toHaveBeenCalledWith('/api/v1/pdlc/reviews/config?repo=acme%2Fcheckout')
    })
    expect(await screen.findByText("From the app's code")).toBeTruthy()
    expect((screen.getByLabelText('Smallest problem to write on the change') as HTMLSelectElement).value).toBe('major')
    expect((screen.getByLabelText('Block PR on') as HTMLSelectElement).value).toBe('major')
    expect((screen.getByLabelText('Most notes to write on one change (1 to 25)') as HTMLInputElement).value).toBe('8')
    expect((screen.getByLabelText('Ignore paths (one glob per line)') as HTMLTextAreaElement).value).toBe(
      'docs/**\n**/*.snap',
    )

    // Edit posture settings and validate
    fireEvent.change(screen.getByLabelText('Block PR on'), { target: { value: 'blocker' } })
    fireEvent.change(screen.getByLabelText('Most notes to write on one change (1 to 25)'), { target: { value: '12' } })
    fireEvent.click(screen.getByLabelText('Close old notes once the problem is gone'))
    fireEvent.change(screen.getByLabelText('Ignore paths (one glob per line)'), {
      target: { value: 'vendor/**\n' },
    })
    fireEvent.click(screen.getByRole('button', { name: 'Check these choices and write the file' }))

    await waitFor(() => {
      expect(api.post).toHaveBeenCalledWith('/api/v1/pdlc/reviews/validate-config', {
        config: {
          ...SAMPLE_CONFIG,
          block_on: 'blocker',
          max_comments: 12,
          auto_resolve: true,
          ignore_paths: ['vendor/**'],
        },
      })
    })
    const preview = await screen.findByTestId('pdlc-review-yaml-preview')
    expect(preview.textContent).toContain('block_on: blocker')
    expect(preview.textContent).toContain('vendor/**')

    fireEvent.click(screen.getByRole('button', { name: /Copy \.automatos-review\.yaml/i }))
    await waitFor(() => {
      expect(writeText).toHaveBeenCalledWith(
        'enabled: true\nblock_on: blocker\nmax_comments: 12\nauto_resolve: true\nignore_paths:\n  - vendor/**\n',
      )
    })
    expect(await screen.findByText('Copied!')).toBeTruthy()
  })

  it('is the Reviews page, and asks for nothing but the apps and their reviews', async () => {
    api.get.mockImplementation(async (path: string) => {
      if (path === '/api/v1/pdlc/apps') return { items: SAMPLE_APPS, total: 1 }
      if (path.startsWith('/api/v1/pdlc/reviews/runs?')) return SAMPLE_RUNS_RESPONSE
      throw new Error(`Unexpected GET ${path}`)
    })
    render(<PdlcReviewsPage />)

    expect(screen.getByRole('heading', { level: 1, name: 'Reviews' })).toBeTruthy()
    expect(await screen.findByTestId('pdlc-review-metrics-strip')).toBeTruthy()
    expect(api.get).toHaveBeenCalledWith('/api/v1/pdlc/reviews/runs?limit=25')
  })

  it('says so when the apps could not be loaded, and loads them on Try again', async () => {
    api.get.mockRejectedValueOnce(Object.assign(new Error('Internal Server Error'), { status: 500 }))
    render(<PdlcReviewsPage />)
    const again = await screen.findByRole('button', { name: 'Try again' })
    expect(screen.queryByTestId('pdlc-review-metrics-strip')).toBeNull()
    api.get.mockImplementation(async (path: string) =>
      path === '/api/v1/pdlc/apps' ? { items: SAMPLE_APPS, total: 1 } : SAMPLE_RUNS_RESPONSE)
    fireEvent.click(again)
    expect(await screen.findByTestId('pdlc-review-metrics-strip')).toBeTruthy()
  })

  it('validates initial default config without loading a repo and supports triggers, performance lens, and nit severity', async () => {
    api.get.mockResolvedValueOnce(SAMPLE_RUNS_RESPONSE)
    api.post.mockResolvedValueOnce({
      valid: true,
      config: {
        enabled: true,
        triggers: ['webhook'],
        lenses: ['correctness', 'appsec'],
        min_severity: 'minor',
        block_on: 'none',
        ignore_paths: [],
        max_comments: 15,
        auto_resolve: true,
        check_name: 'automatos/pr-review',
      },
      yaml: 'enabled: true\ntriggers:\n  - webhook\nblock_on: none\ncheck_name: automatos/pr-review\n',
    })

    render(<PdlcReviewBotPanel apps={SAMPLE_APPS} />)
    await screen.findByTestId('pdlc-review-config-editor')

    fireEvent.click(screen.getByRole('button', { name: 'Check these choices and write the file' }))
    await waitFor(() => {
      expect(api.post).toHaveBeenCalledWith('/api/v1/pdlc/reviews/validate-config', {
        config: {
          enabled: true,
          triggers: ['webhook'],
          lenses: ['correctness', 'appsec'],
          min_severity: 'minor',
          block_on: 'none',
          ignore_paths: [],
          max_comments: 15,
          auto_resolve: true,
          check_name: 'automatos/pr-review',
        },
      })
    })
    expect(await screen.findByTestId('pdlc-review-yaml-preview')).toBeTruthy()

    // Ensure new options exist and can be toggled/selected
    expect(screen.getByLabelText(/Reviewer assigned/i)).toBeTruthy()
    expect(screen.getByLabelText(/Mention/i)).toBeTruthy()
    expect(screen.getByLabelText(/Poll/i)).toBeTruthy()
    expect(screen.getByLabelText(/Performance/i)).toBeTruthy()
    const severitySelect = screen.getByLabelText('Smallest problem to write on the change') as HTMLSelectElement
    fireEvent.change(severitySelect, { target: { value: 'nit' } })
    expect(severitySelect.value).toBe('nit')
  })

  it('shows — for null inline_anchor_rate and nullable run metadata fields', async () => {
    api.get.mockResolvedValueOnce({
      runs: [
        {
          ...SAMPLE_RUNS_RESPONSE.runs[0],
          run_id: 'rev-null',
          repo: null,
          pull: null,
          commit: null,
          branch: null,
          review_url: null,
          check_url: null,
        },
      ],
      metrics: {
        total_reviews: 0,
        completed_reviews: 0,
        blocking_reviews: 0,
        total_inline_comments: 0,
        total_demoted_comments: 0,
        inline_anchor_rate: null,
        total_resolved_stale: 0,
      },
    })

    render(<PdlcReviewBotPanel apps={SAMPLE_APPS} />)

    const numbers = await screen.findByTestId('pdlc-review-metrics-engineers')
    expect(numbers.textContent).toContain('Inline anchor rate: not known')
    expect(numbers.textContent).not.toContain('100%')
    expect(numbers.textContent).not.toContain('0%')

    const row = await screen.findByRole('article', { name: 'Review of a change, and we do not know to which app' })
    fireEvent.click(within(row).getByRole('button', { name: 'See what it found' }))
    expect(within(row).getByText('Commit').parentElement?.textContent).toBe('Commitnot known')
    expect(within(row).getByText('Branch').parentElement?.textContent).toBe('Branchnot known')
  })

  it('keeps configurator visible when initial runs load fails and syncs async apps repo unless dirty', async () => {
    api.get.mockRejectedValueOnce(new Error('Reviews API unavailable'))

    const { rerender } = render(<PdlcReviewBotPanel apps={[]} />)

    expect(await screen.findByText('Reviews API unavailable')).toBeTruthy()
    expect(screen.getByTestId('pdlc-review-config-editor')).toBeTruthy()
    const repoInput = screen.getByLabelText("Where the app's code is kept (optional)") as HTMLInputElement
    expect(repoInput.value).toBe('')

    rerender(<PdlcReviewBotPanel apps={SAMPLE_APPS} />)
    await waitFor(() => {
      expect(repoInput.value).toBe('acme/checkout')
    })

    // Once user edits the repo field, subsequent apps updates must not overwrite it
    fireEvent.change(repoInput, { target: { value: 'custom/repo' } })
    rerender(
      <PdlcReviewBotPanel
        apps={[{ ...SAMPLE_APPS[0], id: 'app-2', repository: 'other/repo' }]}
      />,
    )
    expect(repoInput.value).toBe('custom/repo')
  })

  it('clears YAML preview and validation status when draft changes after validation', async () => {
    api.get.mockResolvedValueOnce(SAMPLE_RUNS_RESPONSE)
    api.post.mockResolvedValueOnce({
      valid: true,
      config: {
        enabled: true,
        triggers: ['webhook'],
        lenses: ['correctness', 'appsec'],
        min_severity: 'minor',
        block_on: 'none',
        ignore_paths: [],
        max_comments: 15,
        auto_resolve: true,
        check_name: 'automatos/pr-review',
      },
      yaml: 'enabled: true\nblock_on: none\n',
    })

    render(<PdlcReviewBotPanel apps={SAMPLE_APPS} />)
    await screen.findByTestId('pdlc-review-config-editor')

    fireEvent.click(screen.getByRole('button', { name: 'Check these choices and write the file' }))
    expect(await screen.findByTestId('pdlc-review-yaml-preview')).toBeTruthy()
    expect(screen.getByRole('button', { name: /Copy \.automatos-review\.yaml/i })).toBeTruthy()

    // Editing any field invalidates the generated YAML preview so stale YAML cannot be copied
    fireEvent.change(screen.getByLabelText('Block PR on'), { target: { value: 'major' } })
    expect(screen.queryByTestId('pdlc-review-yaml-preview')).toBeNull()
    expect(screen.queryByRole('button', { name: /Copy \.automatos-review\.yaml/i })).toBeNull()
    expect(screen.queryByText(/Configuration is valid/i)).toBeNull()
  })

  it('ignores stale validation response when user edits draft while request is in flight', async () => {
    let resolveValidate!: (val: unknown) => void
    const pendingValidate = new Promise((resolve) => {
      resolveValidate = resolve
    })
    api.get.mockResolvedValueOnce(SAMPLE_RUNS_RESPONSE)
    api.post.mockReturnValueOnce(pendingValidate)

    render(<PdlcReviewBotPanel apps={SAMPLE_APPS} />)
    await screen.findByTestId('pdlc-review-config-editor')

    fireEvent.click(screen.getByRole('button', { name: 'Check these choices and write the file' }))
    const blockSelect = screen.getByLabelText('Block PR on') as HTMLSelectElement
    fireEvent.change(blockSelect, { target: { value: 'blocker' } })

    resolveValidate({
      valid: true,
      config: {
        enabled: true,
        triggers: ['webhook'],
        lenses: ['correctness', 'appsec'],
        min_severity: 'minor',
        block_on: 'none',
        ignore_paths: [],
        max_comments: 15,
        auto_resolve: true,
        check_name: 'automatos/pr-review',
      },
      yaml: 'enabled: true\nblock_on: none\n',
    })

    await waitFor(() => {
      expect((screen.getByRole('button', { name: 'Check these choices and write the file' }) as HTMLButtonElement).disabled).toBe(false)
    })
    expect(blockSelect.value).toBe('blocker')
    expect(screen.queryByTestId('pdlc-review-yaml-preview')).toBeNull()
  })

  it('invalidates cached detail and refetches when a refreshed expanded run changes state or findings count', async () => {
    const runningRun = {
      ...SAMPLE_RUNS_RESPONSE.runs[0],
      run_id: 'rev-live',
      state: 'running',
      outcome: null,
      findings_count: 0,
      ended_at: null,
    }
    const completedRun = {
      ...runningRun,
      state: 'finished',
      outcome: 'changes_requested',
      findings_count: 1,
      ended_at: '2026-12-29T08:05:00Z',
    }
    let listCall = 0
    let detailCall = 0
    api.get.mockImplementation(async (path: string) => {
      if (path.startsWith('/api/v1/pdlc/reviews/runs?')) {
        listCall += 1
        return { ...SAMPLE_RUNS_RESPONSE, runs: [listCall === 1 ? runningRun : completedRun] }
      }
      if (path === '/api/v1/pdlc/reviews/runs/rev-live') {
        detailCall += 1
        return detailCall === 1
          ? { ...runningRun, findings: [] }
          : { ...completedRun, findings: [SAMPLE_DETAIL.findings[0]] }
      }
      throw new Error(`Unexpected GET ${path}`)
    })

    render(<PdlcReviewBotPanel apps={SAMPLE_APPS} />)
    const row = await screen.findByRole('article', { name: 'Review of change 42 to Checkout API' })
    fireEvent.click(within(row).getByRole('button', { name: 'See what it found' }))
    expect(await screen.findByText('Nothing is listed yet.')).toBeTruthy()
    expect(detailCall).toBe(1)

    fireEvent.click(screen.getByRole('button', { name: 'Refresh' }))
    const findingsBox = await screen.findByTestId('pdlc-review-findings-rev-live')
    await within(findingsBox).findByText('Missing idempotency key on charge creation')
    expect(detailCall).toBe(2)
  })

  it('names a connected app only for a change on GitHub', () => {
    const run = { repo: SAMPLE_APPS[0].repository, pull: 42 }
    expect(reviewName({ ...run, forge: 'github' }, SAMPLE_APPS)).toBe(`Change 42 to ${SAMPLE_APPS[0].name}`)
    expect(reviewName({ ...run, forge: 'gitlab' }, SAMPLE_APPS)).toBe(`Change 42 in ${SAMPLE_APPS[0].repository}`)
  })

  it('renders GitLab forge badge and PRD-313 Evidence Plane attestation banner when attested', async () => {
    const glRun = {
      ...SAMPLE_RUNS_RESPONSE.runs[0],
      run_id: 'rev-gl-1',
      forge: 'gitlab' as const,
      repo: 'acme/platform/payments',
      pull: 12,
      attestation_event_id: 'evt-99887766-1111-2222-3333-444455556666',
      diff_sha256: 'd'.repeat(64),
    }
    api.get.mockImplementation(async (path: string) => {
      if (path.startsWith('/api/v1/pdlc/reviews/runs?')) {
        return { ...SAMPLE_RUNS_RESPONSE, runs: [glRun] }
      }
      if (path === '/api/v1/pdlc/reviews/runs/rev-gl-1') {
        return { ...glRun, findings: [SAMPLE_DETAIL.findings[0]] }
      }
      if (path === '/api/v1/pdlc/reviews/runs/rev-gl-1/attestation') {
        return {
          event_id: glRun.attestation_event_id,
          audit_log_id: 77,
          action: 'pdlc.pr_review.attested',
          resource_id: 'gitlab:acme/platform/payments#12@1234567890ab',
          recorded_at: '2026-12-29T12:00:00Z',
          key_id: 'key-1',
          signature_status: 'intact',
          signature_present: true,
          content_digest: 'c'.repeat(64),
          digest_valid: true,
          verified: true,
          attestation: {
            schema_version: 'prd323.review-attestation/v1',
            forge: 'gitlab',
            repo: 'acme/platform/payments',
            pull: 12,
            commit: glRun.commit,
            branch: 'main',
            run_id: 'rev-gl-1',
            diff_sha256: 'd'.repeat(64),
            config_digest: 'e'.repeat(64),
            attestation_sha256: 'f'.repeat(64),
            resolved_stale_count: 1,
            resolved_thread_ids: ['1111222233334444'],
          },
        }
      }
      throw new Error(`Unexpected GET ${path}`)
    })

    render(<PdlcReviewBotPanel apps={SAMPLE_APPS} />)
    const row = await screen.findByRole('article', { name: 'Review of change 12 in acme/platform/payments' })
    fireEvent.click(within(row).getByRole('button', { name: 'See what it found' }))
    expect(within(row).getByText('GitLab').closest('details')).not.toHaveAttribute('open')
    expect(within(row).getByText('Attested').closest('details')).toBeTruthy()
    const banner = await screen.findByTestId('pdlc-review-attestation-rev-gl-1')
    expect(await within(banner).findByText(/Verified \(intact\)/)).toBeTruthy()
    expect(banner.textContent).toContain('event=evt-9988')
    expect(banner.textContent).toContain('diff=dddddddddddd')
  })
})

describe('what a review says to someone who does not read code', () => {
  it.each([
    ['does not match', { verified: false, digest_valid: true, signature_status: 'altered' }, /^The saved record of this review does not match/],
    ['does not match its own sum', { verified: false, digest_valid: false, signature_status: 'not_signed' }, /^The saved record of this review does not match/],
    ['is signed with a key we do not have', { verified: false, digest_valid: true, signature_status: 'key_unknown' }, /^We cannot confirm that the saved record/],
    ['is only unsigned', { verified: false, digest_valid: true, signature_status: 'not_signed' }, null],
    ['is intact', { verified: true, digest_valid: true, signature_status: 'intact' }, null],
  ])('says in plain sight what is wrong, and no more, when its saved record %s', async (_how, record, warning) => {
    const run = { ...SAMPLE_RUNS_RESPONSE.runs[0], attestation_event_id: 'evt-1' }
    api.get.mockImplementation(async (path: string) => {
      if (path.startsWith('/api/v1/pdlc/reviews/runs?')) return { ...SAMPLE_RUNS_RESPONSE, runs: [run] }
      if (path.endsWith('/attestation')) return { event_id: 'evt-1', attestation: {}, ...record }
      return { ...SAMPLE_DETAIL, attestation_event_id: 'evt-1' }
    })
    render(<PdlcReviewBotPanel apps={SAMPLE_APPS} />)
    fireEvent.click(await screen.findByRole('button', { name: 'See what it found' }))
    await screen.findByText(/^(Check failed|Unsigned|Verified)/)
    const alerts = screen.queryAllByRole('alert')
    expect(alerts).toHaveLength(warning ? 1 : 0)
    if (warning) {
      expect(alerts[0].textContent).toMatch(warning)
      expect(alerts[0].closest('details')).toBeNull()
    }
  })

  it.each([
    ['running', false, 0, 'Still running'],
    ['paused', false, 0, 'Waiting, so it has not finished'],
    ['failed', false, 0, 'It did not finish'],
    ['failed', true, 2, 'It did not finish. It had already found something that must be fixed first'],
    ['stopped', false, 0, 'It was stopped before it finished'],
    ['finished', false, 0, 'Nothing that must be fixed'],
    ['finished', true, 0, 'It says something must be fixed first, but lists nothing'],
    ['finished', false, 1, 'Found 1 thing, nothing that must be fixed first'],
    ['finished', false, 3, 'Found 3 things, nothing that must be fixed first'],
    ['finished', true, 1, 'Found 1 thing, and it must be fixed first'],
    ['finished', true, 2, 'Found 2 things, at least 1 must be fixed first'],
    ['something-new', false, 0, 'We could not tell what came of it'],
  ])('a %s review (must fix: %s, found: %i) says so', (state, blocking, found, words) => {
    expect(reviewResult({ state, blocking, findings_count: found })).toBe(words)
  })

  it('keeps engineers words out of the page until their part is opened, with one way to refresh', async () => {
    api.get.mockImplementation(async (path: string) => {
      if (path === '/api/v1/pdlc/apps') return { items: SAMPLE_APPS, total: 1 }
      if (path.startsWith('/api/v1/pdlc/reviews/runs?')) return SAMPLE_RUNS_RESPONSE
      if (path === '/api/v1/pdlc/reviews/runs/rev-1') return SAMPLE_DETAIL
      throw new Error(`Unexpected GET ${path}`)
    })
    render(<PdlcReviewsPage />)
    const row = await screen.findByRole('article', { name: 'Review of change 42 to Checkout API' })
    fireEvent.click(within(row).getByRole('button', { name: 'See what it found' }))
    await within(row).findByText('Missing idempotency key on charge creation')

    // What the review itself wrote is its own, and the file it points at may stay small beside it.
    const own = [
      ...SAMPLE_DETAIL.findings.flatMap((finding) => [finding.title, finding.body, finding.path]),
      ...SAMPLE_RUNS_RESPONSE.runs.map((run) => run.summary),
    ]
    const text = own.reduce((page, said) => page.split(said).join(''), textOutsideEngineers())
    for (const word of ENGINEERS_WORDS) expect(text).not.toMatch(word)
    expect(text).toContain('A review has an AI read the change')
    expect(screen.getAllByRole('button', { name: /Refresh/ })).toHaveLength(1)
    expect(screen.getByRole('heading', { level: 2, name: 'How strict it is' }).closest('details')).not.toHaveAttribute('open')
  })
})
