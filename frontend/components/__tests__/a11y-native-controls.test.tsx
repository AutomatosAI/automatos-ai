import React from 'react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { createRequire } from 'module'
import path from 'path'

const require = createRequire(import.meta.url)
const { ESLint } = require('eslint') as {
  ESLint: new (opts: { cwd: string }) => {
    lintText: (code: string, opts: { filePath: string }) => Promise<Array<{ messages: Array<{ ruleId: string | null }> }>>
  }
}

const pushMock = vi.fn()

vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: pushMock }),
  useSearchParams: () => new URLSearchParams(),
}))

vi.mock('@/lib/auth-hooks', () => ({
  useUser: () => ({ user: { id: 'u1', primaryEmailAddress: { emailAddress: 'dev@example.com' } } }),
}))

vi.mock('@/hooks/use-mobile', () => ({
  useIsMobile: () => false,
}))

vi.mock('@/hooks/use-missions-api', () => ({
  useMissions: () => ({
    data: {
      missions: [
        {
          id: 'mission-123456',
          goal: 'Ship keyboard accessible tables',
          state: 'running',
          display_state: null,
          created_by: 'Alex',
          tokens_used: 1200,
          updated_at: '2026-12-01T10:00:00Z',
          parallel_groups: [],
          tasks: [],
        },
      ],
    },
    isLoading: false,
  }),
}))

const executePlaybookMock = vi.fn()
vi.mock('@/hooks/use-playbook-api', () => ({
  useWorkflowPlaybooks: () => ({
    data: {
      items: [
        {
          id: 'pb-1',
          template_id: 'pb-1',
          name: 'Weekly Digest',
          description: 'Summarizes weekly activity',
          trigger_type: 'manual',
          steps: [{ id: 's1' }],
          use_count: 4,
          success_rate: 100,
        },
      ],
    },
    isLoading: false,
    refetch: vi.fn(),
  }),
  useExecutePlaybook: () => ({
    mutateAsync: executePlaybookMock,
    isPending: false,
  }),
}))

vi.mock('@/hooks/use-activity-api', () => ({
  useActivityFeed: () => ({
    data: {
      items: [
        {
          id: 'recipe-exec-1',
          type: 'recipe',
          source_id: 'rec-1',
          name: 'Audit focus order',
          summary: 'Checked 28 components',
          status: 'completed',
          started_at: '2026-12-01T10:00:00Z',
          source_url: '/activity/execution/act-1',
          agent: { name: 'Auto' },
        },
      ],
    },
    isLoading: false,
    isError: false,
    refetch: vi.fn(),
  }),
}))

vi.mock('@/hooks/use-unified-analytics', () => ({
  useComposioApps: () => ({ data: [], isLoading: false }),
  useComposioActions: () => ({ data: [], isLoading: false }),
  useComposioAgentTools: () => ({
    data: [
      {
        agent_id: 'agent-1',
        agent_name: 'Research Agent',
        tools: [{ tool_name: 'GMAIL_SEND', app_name: 'GOOGLEGMAIL', usage_count: 7, enabled: true }],
      },
    ],
    isLoading: false,
  }),
  useComposioExecStats: () => ({ data: null, isLoading: false }),
  useComposioPerformance: () => ({ data: null, isLoading: false }),
  useComposioDailyVolume: () => ({ data: [], isLoading: false }),
  useComposioRecentExecs: () => ({ data: [], isLoading: false }),
  useComposioErrors: () => ({ data: [], isLoading: false }),
}))

const loadWorkspaceMock = vi.fn()
vi.mock('@/stores/workspace-store', () => ({
  useWorkspaceStore: (selector: (s: any) => any) =>
    selector({
      savedWorkspaces: [
        {
          id: 'ws-1',
          name: 'Engineering HQ',
          description: 'Core team workspace',
          layout_mode: 'grid',
          updated_at: '2026-12-01T10:00:00Z',
        },
      ],
      currentWorkspaceId: 'ws-1',
      isLoading: false,
      loadWorkspaces: vi.fn(),
      fetchWorkspaces: vi.fn(),
      loadWorkspace: loadWorkspaceMock,
      createWorkspace: vi.fn(),
      renameWorkspace: vi.fn(),
      deleteWorkspace: vi.fn(),
    }),
}))

vi.mock('@/hooks/use-api-file-download', () => ({
  useApiFileDownload: () => ({
    download: vi.fn(),
    downloading: false,
  }),
}))

import { EditorTabs } from '@/components/widgets/CodingCanvasWidget/EditorTabs'
import { WorkspaceManager } from '@/components/workspace/WorkspaceManager'
import { EmailViewer } from '@/components/widgets/EmailWidget/EmailViewer'
import { MissionsBody } from '@/components/assignments/studio/missions-body'
import { PlaybooksBody } from '@/components/assignments/studio/playbooks-body'
import { ActivityTab } from '@/components/command-center/activity-tab'
import { AnalyticsComposio } from '@/components/analytics/analytics-composio'

function assertNoNestedInteractive(container: HTMLElement) {
  const interactive = container.querySelectorAll('button, a[href], [role="button"], [role="tab"]')
  interactive.forEach((el) => {
    const nested = el.querySelector('button, a[href], [role="button"], [role="tab"]')
    expect(nested, `Found nested interactive element inside <${el.tagName.toLowerCase()}>`).toBeNull()
  })
}

describe('Accessible native interactive controls', () => {
  beforeEach(() => {
    pushMock.mockReset()
    executePlaybookMock.mockReset()
    loadWorkspaceMock.mockReset()
  })

  it('EditorTabs renders semantic tablist, native tab buttons, and sibling close buttons', async () => {
    const user = userEvent.setup()
    const onSelectTab = vi.fn()
    const onCloseTab = vi.fn()
    const { container } = render(
      <EditorTabs
        tabs={[
          { path: 'a.ts', name: 'a.ts', content: '', language: 'typescript' },
          { path: 'b.ts', name: 'b.ts', content: '', language: 'typescript' },
        ]}
        activeTabPath="a.ts"
        onSelectTab={onSelectTab}
        onCloseTab={onCloseTab}
      />,
    )

    assertNoNestedInteractive(container)
    const tablist = screen.getByRole('tablist')
    const tabs = within(tablist).getAllByRole('tab')
    expect(tabs).toHaveLength(2)
    expect(tabs[0]).toHaveAttribute('aria-selected', 'true')
    expect(tabs[1]).toHaveAttribute('aria-selected', 'false')

    tabs[1].focus()
    await user.keyboard('{Enter}')
    expect(onSelectTab).toHaveBeenCalledWith('b.ts')

    const closeBtn = screen.getByRole('button', { name: 'Close a.ts' })
    closeBtn.focus()
    await user.keyboard(' ')
    expect(onCloseTab).toHaveBeenCalledWith('a.ts')
  })

  it('WorkspaceManager uses a primary native button and sibling actions menu trigger without nesting', async () => {
    const user = userEvent.setup()
    const { container } = render(<WorkspaceManager />)

    assertNoNestedInteractive(container)
    const openBtn = screen.getByRole('button', { name: /^Engineering HQ/i })
    openBtn.focus()
    await user.keyboard('{Enter}')
    expect(loadWorkspaceMock).toHaveBeenCalledWith('ws-1')

    const menuTrigger = screen.getByRole('button', { name: 'Workspace actions for Engineering HQ' })
    expect(menuTrigger).toBeInTheDocument()
  })

  it('EmailViewer renders attachment primary button and sibling download button without nesting', () => {
    const { container } = render(
      <EmailViewer
        email={{
          id: 'e1',
          subject: 'Specs',
          from: { name: 'Pat', email: 'pat@example.com' },
          to: [{ name: 'Sam', email: 'sam@example.com' }],
          date: '2026-12-01T10:00:00Z',
          bodyText: 'See attached',
          attachments: [
            {
              id: 'att-1',
              filename: 'report.pdf',
              mimeType: 'application/pdf',
              size: 2048,
              downloadUrl: 'https://example.com/report.pdf',
            },
          ],
        } as unknown as React.ComponentProps<typeof EmailViewer>['email']}
      />,
    )

    assertNoNestedInteractive(container)
    expect(screen.getByRole('button', { name: /report\.pdf 2\.0 KB/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Download report.pdf' })).toBeInTheDocument()
  })

  it('MissionsBody table view exposes a keyboard-operable native button while preserving table semantics', async () => {
    const user = userEvent.setup()
    const { container } = render(<MissionsBody />)

    await user.click(screen.getByRole('button', { name: 'Table' }))
    assertNoNestedInteractive(container)

    const table = screen.getByRole('table')
    const missionBtn = within(table).getByRole('button', { name: 'Ship keyboard accessible tables' })
    missionBtn.focus()
    await user.keyboard('{Enter}')
    expect(pushMock).toHaveBeenCalledWith('/missions/mission-123456')
  })

  it('PlaybooksBody list view exposes a keyboard-operable native button alongside sibling PlaybookActions', async () => {
    const user = userEvent.setup()
    const { container } = render(<PlaybooksBody />)

    await user.click(screen.getByRole('button', { name: /List/i }))
    assertNoNestedInteractive(container)

    const table = screen.getByRole('table')
    const playbookBtn = within(table).getByRole('button', { name: 'Weekly Digest' })
    expect(playbookBtn).toBeInTheDocument()
  })

  it('ActivityTab table view exposes a keyboard-operable native button while preserving table semantics', async () => {
    const user = userEvent.setup()
    const { container } = render(<ActivityTab />)

    await user.click(screen.getByRole('button', { name: /Table/i }))
    assertNoNestedInteractive(container)

    const table = screen.getByRole('table')
    const activityBtn = within(table).getByRole('button', { name: /Audit focus order/i })
    activityBtn.focus()
    await user.keyboard('{Enter}')
    expect(pushMock).toHaveBeenCalled()
  })

  it('AnalyticsComposio agent row toggles with aria-expanded via keyboard Enter/Space', async () => {
    const user = userEvent.setup()
    const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    const { container } = render(
      <QueryClientProvider client={queryClient}>
        <AnalyticsComposio days={30} />
      </QueryClientProvider>,
    )

    assertNoNestedInteractive(container)
    const agentBtn = screen.getByRole('button', { name: 'Research Agent' })
    expect(agentBtn).toHaveAttribute('aria-expanded', 'false')

    agentBtn.focus()
    await user.keyboard(' ')
    expect(agentBtn).toHaveAttribute('aria-expanded', 'true')
    expect(screen.getByText('GMAIL_SEND')).toBeInTheDocument()

    await user.keyboard('{Enter}')
    expect(agentBtn).toHaveAttribute('aria-expanded', 'false')
  })

  it('ESLint configuration fails when onClick is added to a static div without keyboard support', async () => {
    const eslint = new ESLint({
      cwd: path.resolve(__dirname, '../..'),
    })
    const [result] = await eslint.lintText(
      'export function Bad() { return <div onClick={() => {}}>Click</div> }\n',
      { filePath: path.resolve(__dirname, 'virtual-bad.tsx') },
    )
    const ruleIds = result.messages.map((m: { ruleId: string | null }) => m.ruleId)
    expect(ruleIds).toContain('jsx-a11y/click-events-have-key-events')
    expect(ruleIds).toContain('jsx-a11y/no-static-element-interactions')
  })
})
