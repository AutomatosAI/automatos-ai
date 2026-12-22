/**
 * PRD-300 US-217 — a dashboard's history, a comparison, a change that waits and going back, on the open dashboard.
 * The history lists every version newest first with its number, its state, who saved it, its note and Compare where
 * the compare route can put it beside another. "What changed" says the changes under Sources, Changed, Added and
 * Removed ("Nothing." where none), and draws the two versions. The manager who saved a waiting change sees it waits;
 * a manager the read says may approve it sees Approve and Refuse, and the outcome is said; any other person sees no
 * notice, and a dashboard with nothing shown yet gets the same notices. A version the history marks can be shown
 * again after its confirmation; no other version has the control. `apiClient` and the workspace are mocked as the
 * neighbouring tests do; Tiles' surface is a stand-in that says what it was handed.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'
import type { ReactNode } from 'react'

const api = vi.hoisted(() => ({
  getDashboard: vi.fn(),
  getDashboardData: vi.fn(),
  changeDashboard: vi.fn(),
  deleteDashboard: vi.fn(),
  refreshDashboard: vi.fn(),
  draftDashboard: vi.fn(),
  saveDashboardVersion: vi.fn(),
  listDashboardVersions: vi.fn(),
  getDashboardVersion: vi.fn(),
  compareDashboard: vi.fn(),
  decideDashboardVersion: vi.fn(),
  restoreDashboardVersion: vi.fn(),
}))
const workspaceState = vi.hoisted(() => ({
  workspace: { id: 'ws-1', name: 'Acme', role: 'owner' as string, dashboards: true },
}))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => workspaceState,
  useWorkspaceOptional: () => workspaceState,
}))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('next/navigation', () => ({ notFound: vi.fn(), useRouter: () => ({ push: vi.fn() }), usePathname: () => '/dashboards/one' }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('@/hooks/use-mobile', () => ({ useIsTabletOrBelow: () => false, useIsMobile: () => false }))
// The title, with what is drawn beside it (Edit and the "⋯" menu).
vi.mock('@/components/shared/page-header', () => ({
  PageHeader: ({ title, actions }: { title: string; actions?: ReactNode }) => (
    <header>
      <h1>{title}</h1>
      {actions}
    </header>
  ),
}))
vi.mock('@/components/dashboards/tiles/dashboard-surface', async () => {
  const { StandInSurface } = await import('../../edit/__tests__/edit-fixtures')
  return { DashboardSurface: StandInSurface }
})

import { renderWithQuery } from '@/components/settings/modules/__tests__/modules-fixtures'
import { savedChange } from '@/components/dashboards/draft/__tests__/draft-fixtures'
import { dataOf, readOf } from '@/components/dashboards/open/__tests__/open-fixtures'
import { DASHBOARD_ID, RECORD, WORKED_DOCUMENT } from '@/lib/dashboards/__tests__/fixtures'
import { useDraftStore } from '@/lib/dashboards/draft-store'
import { addHeading, setLabel } from '@/lib/dashboards/edit'
import {
  APPROVE,
  APPROVED_OUTCOME,
  CLOSE,
  COMPARE,
  GROUP_ADDED,
  GROUP_CHANGED,
  GROUP_REMOVED,
  GROUP_SOURCES,
  HISTORY,
  MORE_FOR_DASHBOARD,
  NEW_HEADING_TEXT,
  NOTHING_IN_GROUP,
  NOTHING_SHOWN_YET,
  PART_WORDS,
  REFUSE,
  REFUSED_OUTCOME,
  SAVED_AS_NEW_VERSION,
  SHOWN_NOW_OUTCOME,
  SHOW_TWO_VERSIONS,
  SHOW_VERSION_AGAIN,
  SOURCE_SEPARATOR,
  VERSION_STATUS_WORDS,
  WAITING_BY_YOU,
  WAITING_FOR_YOU,
  YOU,
  compareLede,
  historyLede,
  partChanged,
  partListed,
  partNamed,
  sideWords,
  versionNumber,
} from '@/lib/dashboards/labels'
import type { PageMessage } from '@/lib/dashboards/types'

import { OpenDashboard } from '../../open/open-dashboard'
import { comparisonOf, historyOf, versionDetailOf } from '../../edit/__tests__/edit-fixtures'

const FETCHED_AT = '2026-12-10T21:02:00Z'
const NOTE = 'By week, not by day'
/** The change that waits: the figure relabelled and a heading added. */
const WAITING_DOCUMENT: PageMessage = addHeading(setLabel(WORKED_DOCUMENT, 'orders_count', 'Orders by week').message).message
const WAITING_SIDE = { version: 'v-4', status: 'waiting', document: WAITING_DOCUMENT }
const SHOWN_SIDE = { version: 'v-3', status: 'shown', document: WORKED_DOCUMENT }

function waitingOf(byYou: boolean): Record<string, unknown> {
  return { version: 'v-4', by_you: byYou, created_at: '2026-12-10T15:10:00Z', note: NOTE, saved_by_name: 'Ben' }
}

function renderOpen() {
  return renderWithQuery(<OpenDashboard id={DASHBOARD_ID} />)
}

async function openHistory(): Promise<HTMLElement> {
  renderOpen()
  // History is in the "⋯" menu beside the title.
  fireEvent.keyDown(await screen.findByRole('button', { name: MORE_FOR_DASHBOARD }), { key: 'Enter' })
  fireEvent.click(within(await screen.findByRole('menu')).getByRole('menuitem', { name: HISTORY }))
  return screen.findByRole('dialog', { name: HISTORY })
}

const versionItem = (number: number) => screen.getByRole('listitem', { name: versionNumber(number) })
const notice = () => screen.getByTestId('waiting-notice')

beforeEach(() => {
  vi.stubGlobal('ResizeObserver', class {
    observe() {}
    unobserve() {}
    disconnect() {}
  })
  api.getDashboard.mockResolvedValue(readOf())
  api.getDashboardData.mockResolvedValue(dataOf(FETCHED_AT))
  api.listDashboardVersions.mockResolvedValue(historyOf())
  api.getDashboardVersion.mockImplementation(async (_id: string, version: string) =>
    version === 'v-4' ? versionDetailOf('v-4', 'waiting', WAITING_DOCUMENT) : versionDetailOf(version, 'shown', WORKED_DOCUMENT),
  )
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  for (const mock of Object.values(api)) mock.mockReset()
  useDraftStore.getState().clear()
  workspaceState.workspace.role = 'owner'
})

describe('the history', () => {
  it('lists every version newest first, with its number, its state, who saved it and its note', async () => {
    const sheet = await openHistory()
    expect(within(sheet).getByText(historyLede(RECORD.title))).toBeInTheDocument()
    const items = await within(sheet).findAllByTestId('history-version')
    expect(items.map((item) => item.getAttribute('aria-label'))).toEqual([4, 3, 2, 1].map(versionNumber))
    expect(versionItem(4)).toHaveTextContent(VERSION_STATUS_WORDS.waiting)
    expect(versionItem(4)).toHaveTextContent(`Ben${SOURCE_SEPARATOR}`)
    expect(versionItem(4)).toHaveTextContent(`Note: ${NOTE}`)
    expect(versionItem(3)).toHaveTextContent(VERSION_STATUS_WORDS.shown)
    expect(versionItem(3)).toHaveTextContent(`${YOU}${SOURCE_SEPARATOR}`)
    expect(versionItem(2)).toHaveTextContent(VERSION_STATUS_WORDS.refused)
    expect(versionItem(2)).toHaveTextContent(`Cy${SOURCE_SEPARATOR}`)
    expect(versionItem(1)).toHaveTextContent(VERSION_STATUS_WORDS.replaced)
    expect(versionItem(1)).toHaveTextContent('Note: First version')
  })

  it('offers Compare only where the compare route can answer: the waiting version and the one shown now', async () => {
    await openHistory()
    await screen.findAllByTestId('history-version')
    expect(within(versionItem(4)).getByRole('button', { name: COMPARE })).toBeInTheDocument()
    expect(within(versionItem(3)).getByRole('button', { name: COMPARE })).toBeInTheDocument()
    expect(within(versionItem(2)).queryByRole('button', { name: COMPARE })).toBeNull()
    expect(within(versionItem(1)).queryByRole('button', { name: COMPARE })).toBeNull()
    api.compareDashboard.mockResolvedValue(comparisonOf({ version: 'v-1', status: 'replaced', document: WORKED_DOCUMENT }, SHOWN_SIDE, []))
    fireEvent.click(within(versionItem(3)).getByRole('button', { name: COMPARE }))
    expect(await screen.findByTestId('compare-dialog')).toBeInTheDocument()
    expect(api.compareDashboard).toHaveBeenCalledWith(DASHBOARD_ID, 'previous')
  })
})

describe('what changed', () => {
  async function compareWaiting(changes: readonly Record<string, unknown>[]): Promise<HTMLElement> {
    api.getDashboard.mockResolvedValue(readOf({ waiting: waitingOf(true) }))
    api.compareDashboard.mockResolvedValue(comparisonOf(SHOWN_SIDE, WAITING_SIDE, changes))
    renderOpen()
    fireEvent.click(within(await screen.findByTestId('waiting-notice')).getByRole('button', { name: COMPARE }))
    return screen.findByTestId('compare-dialog')
  }

  const group = (dialog: HTMLElement, name: string) => within(dialog).getByRole('listitem', { name })

  /** The dialog's own footer, where Close sits beside "Show the two versions" (the dialog's corner button is named Close too). */
  function footerOf(dialog: HTMLElement): HTMLElement {
    const footer = within(dialog).getByRole('button', { name: SHOW_TWO_VERSIONS }).parentElement
    if (footer === null) throw new Error('the dialog has no footer')
    return footer
  }

  it('names both versions and says the changes under their groups', async () => {
    const dialog = await compareWaiting([
      { component: 'heading_1', change: 'added', props: [] },
      { component: 'orders_count', change: 'changed', props: ['label'] },
    ])
    expect(api.compareDashboard).toHaveBeenCalledWith(DASHBOARD_ID, 'waiting')
    const lede = compareLede(sideWords(4, VERSION_STATUS_WORDS.waiting), sideWords(3, VERSION_STATUS_WORDS.shown))
    expect(await within(dialog).findByText(lede)).toBeInTheDocument()
    expect(group(dialog, GROUP_CHANGED)).toHaveTextContent(partChanged(partNamed('Orders by week', PART_WORDS.Stat), 'label'))
    expect(group(dialog, GROUP_ADDED)).toHaveTextContent(partListed(partNamed(NEW_HEADING_TEXT, PART_WORDS.Heading)))
    expect(group(dialog, GROUP_SOURCES)).toHaveTextContent(NOTHING_IN_GROUP)
    expect(group(dialog, GROUP_REMOVED)).toHaveTextContent(NOTHING_IN_GROUP)
  })

  it('says "Nothing." under every group when nothing changed, and closes', async () => {
    const dialog = await compareWaiting([])
    await waitFor(() => expect(within(dialog).getAllByText(NOTHING_IN_GROUP)).toHaveLength(4))
    fireEvent.click(within(footerOf(dialog)).getByRole('button', { name: CLOSE }))
    await waitFor(() => expect(screen.queryByTestId('compare-dialog')).toBeNull())
  })

  it('draws the two versions, each read through the one-version route', async () => {
    const dialog = await compareWaiting([])
    const show = await within(dialog).findByRole('button', { name: SHOW_TWO_VERSIONS })
    await waitFor(() => expect(show).toBeEnabled())
    fireEvent.click(show)
    await waitFor(() => expect(within(dialog).getAllByTestId('surface')).toHaveLength(2))
    expect(api.getDashboardVersion).toHaveBeenCalledWith(DASHBOARD_ID, 'v-3')
    expect(api.getDashboardVersion).toHaveBeenCalledWith(DASHBOARD_ID, 'v-4')
    const [left, right] = within(dialog).getAllByTestId('one-version')
    expect(within(left).getByTestId('surface-parts').textContent?.split(' ')).not.toContain('heading_1')
    expect(within(right).getByTestId('surface-parts').textContent?.split(' ')).toContain('heading_1')
  })
})

describe('a change that waits', () => {
  it('tells the manager who saved it that it waits, with its note and Compare, and no way to approve it', async () => {
    api.getDashboard.mockResolvedValue(readOf({ waiting: waitingOf(true) }))
    renderOpen()
    expect(await screen.findByTestId('waiting-notice')).toHaveTextContent(WAITING_BY_YOU)
    expect(notice()).toHaveTextContent(`Note: ${NOTE}`)
    expect(within(notice()).getByRole('button', { name: COMPARE })).toBeInTheDocument()
    expect(within(notice()).queryByRole('button', { name: APPROVE })).toBeNull()
    expect(within(notice()).queryByRole('button', { name: REFUSE })).toBeNull()
  })

  it('asks another manager who may approve it, with the note and who saved it', async () => {
    api.getDashboard.mockResolvedValue(readOf({ waiting: waitingOf(false), can_approve: true }))
    renderOpen()
    expect(await screen.findByTestId('waiting-notice')).toHaveTextContent(WAITING_FOR_YOU)
    expect(notice()).toHaveTextContent(`Note: ${NOTE}${SOURCE_SEPARATOR}saved by Ben`)
    expect(within(notice()).getByRole('button', { name: APPROVE })).toBeInTheDocument()
    expect(within(notice()).getByRole('button', { name: REFUSE })).toBeInTheDocument()
  })

  it('shows no notice to a manager the read does not let approve it', async () => {
    api.getDashboard.mockResolvedValue(readOf({ waiting: waitingOf(false), can_approve: false }))
    renderOpen()
    await screen.findByTestId('surface')
    expect(screen.queryByTestId('waiting-notice')).toBeNull()
  })

  it('shows no notice to anyone who is not a manager', async () => {
    workspaceState.workspace.role = 'viewer'
    api.getDashboard.mockResolvedValue(readOf({ waiting: waitingOf(false), can_approve: true }))
    renderOpen()
    await screen.findByTestId('surface')
    expect(screen.queryByTestId('waiting-notice')).toBeNull()
  })

  it.each([
    ['approve', APPROVE, APPROVED_OUTCOME],
    ['refuse', REFUSE, REFUSED_OUTCOME],
  ])('%s: the answer is kept and the outcome said', async (decision, button, outcome) => {
    api.getDashboard.mockResolvedValue(readOf({ waiting: waitingOf(false), can_approve: true }))
    api.decideDashboardVersion.mockResolvedValue(savedChange('workspace', false, DASHBOARD_ID))
    renderOpen()
    const waiting = await screen.findByTestId('waiting-notice')
    // Once decided, the read asked for again has nothing waiting.
    api.getDashboard.mockResolvedValue(readOf())
    fireEvent.click(within(waiting).getByRole('button', { name: button }))
    expect(await screen.findByTestId('saved-outcome')).toHaveTextContent(outcome)
    expect(api.decideDashboardVersion).toHaveBeenCalledWith(DASHBOARD_ID, 'v-4', decision)
    await waitFor(() => expect(screen.queryByTestId('waiting-notice')).toBeNull())
  })

  it('gives a dashboard with nothing shown yet the same notice', async () => {
    api.getDashboard.mockResolvedValue(
      readOf({ messages: [], document: null, refreshed_at: null, waiting: waitingOf(false), can_approve: true }),
    )
    renderOpen()
    expect(await screen.findByText(NOTHING_SHOWN_YET)).toBeInTheDocument()
    expect(notice()).toHaveTextContent(WAITING_FOR_YOU)
    expect(within(notice()).getByRole('button', { name: APPROVE })).toBeInTheDocument()
  })
})

describe('going back', () => {
  it('offers "Show this version again" only on a version the history marks', async () => {
    await openHistory()
    await screen.findAllByTestId('history-version')
    expect(within(versionItem(1)).getByRole('button', { name: SHOW_VERSION_AGAIN })).toBeInTheDocument()
    for (const number of [4, 3, 2]) {
      expect(within(versionItem(number)).queryByRole('button', { name: SHOW_VERSION_AGAIN })).toBeNull()
    }
  })

  it('shows a version again after its confirmation, saved as a new version, and says the outcome', async () => {
    api.restoreDashboardVersion.mockResolvedValue(savedChange('workspace', false, DASHBOARD_ID))
    await openHistory()
    await screen.findAllByTestId('history-version')
    fireEvent.click(within(versionItem(1)).getByRole('button', { name: SHOW_VERSION_AGAIN }))
    const confirm = await screen.findByRole('alertdialog')
    expect(confirm).toHaveTextContent(SAVED_AS_NEW_VERSION)
    expect(api.restoreDashboardVersion).not.toHaveBeenCalled()
    fireEvent.click(within(confirm).getByRole('button', { name: SHOW_VERSION_AGAIN }))
    expect(await screen.findByTestId('saved-outcome')).toHaveTextContent(SHOWN_NOW_OUTCOME)
    // Going back names the version shown when it was chosen: refused (409) when someone saved since.
    expect(api.restoreDashboardVersion).toHaveBeenCalledWith(DASHBOARD_ID, 'v-1', undefined, 'v-3')
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
  })
})
