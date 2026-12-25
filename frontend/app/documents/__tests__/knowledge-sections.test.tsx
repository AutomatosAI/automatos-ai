/**
 * PRD-291 §4.10 (US-204, US-206, O2) — the Knowledge Base page's five sections have addresses: `/documents` (Documents,
 * app/documents/page.tsx) and `/documents/<section>` (app/documents/[...section]/page.tsx). The section on screen
 * comes from the address; an unknown one ends on Documents. The in-page row of the sections is drawn only when the
 * chrome on screen does not draw the menu's sub-entries, and then as five links with the current one marked. The
 * Documents section has three tabs of its own (PRD-315 4.12) and the Database section keeps its six.
 *
 * PRD-291 §4.11 (US-302, D1) — the page draws no number cards, in either style, on any section. The Documents
 * section's Processing tab says what is not finished: with failures "12 failed", else how many are on their way in,
 * drawn as the tab strip draws a count (PRD-315 2.16). The server counts them, over every document (PRD-315 3.3).
 *
 * PRD-315 4.13 — the head has the section's one main button, which opens that section's dialog.
 *
 * Every section but Documents loads when it is first opened (components/documents/sections/__tests__/
 * section-loads-when-opened.test.tsx); here each has been opened once before the cases, so it is drawn at once.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, renderHook, screen, within } from '@testing-library/react'

const nav = vi.hoisted(() => ({ pathname: '/documents' as string | null, router: { replace: vi.fn(), push: vi.fn() } }))
const view = vi.hoisted(() => ({ studio: true, subEntriesDrawn: true }))
/** A document as useDocuments answers it, as far as these cases need one. */
type ListedDocument = { id: number; filename: string; status: string; file_size: number }
/**
 * The workspace the page is in, the team the page last asked useDocuments for (undefined: all teams), the documents
 * useDocuments answers with (each case starts with one finished document), and the server's count of each status when
 * it is not the count of those documents (null: it is; undefined: not counted yet).
 */
const docs = vi.hoisted(() => ({
  workspaceId: 'ws-1',
  lastTeam: undefined as string | undefined,
  list: [] as ListedDocument[],
  statuses: null as Record<string, number> | null | undefined,
  refreshLists: vi.fn(),
  refetch: vi.fn(),
}))
/** The workspace's cloud drives. */
const cloud = vi.hoisted(() => ({ drives: [] as Array<Record<string, unknown>> }))
/** The workspace's connected database sources, as useDatabaseKnowledge answers them. */
const db = vi.hoisted(() => ({ sources: [] as Array<{ id: number; name: string }> }))
/** A workspace of each case's own: the page keeps its tabs and source per workspace for as long as the app is open. */
const workspaces = vi.hoisted(() => ({ next: 0 }))

vi.mock('next/dynamic', async () => ({
  default: (await import('@/components/settings/shell/__tests__/dynamic-double')).dynamicDouble,
}))
vi.mock('next/navigation', () => ({
  usePathname: () => nav.pathname,
  useRouter: () => nav.router,
  useSearchParams: () => new URLSearchParams(),
}))
vi.mock('next/link', async () => {
  const { forwardRef } = await import('react')
  return {
    default: forwardRef<HTMLAnchorElement, { href: string; children: ReactNode }>(function Link({ href, children, ...rest }, ref) {
      return <a ref={ref} href={href} {...rest}>{children}</a>
    }),
  }
})
vi.mock('framer-motion', () => ({
  motion: { div: ({ children, className }: { children?: ReactNode; className?: string }) => <div className={className}>{children}</div> },
}))
vi.mock('react-intersection-observer', () => ({ useInView: () => [() => undefined, true] }))
vi.mock('@/hooks/use-studio-theme', () => ({ useIsStudio: () => view.studio }))
vi.mock('@/components/theme-host/use-sub-entries-drawn', () => ({ useSubEntriesDrawn: () => view.subEntriesDrawn }))
vi.mock('@/components/layout/main-layout', () => ({
  MainLayout: ({ children }: { children: ReactNode }) => <div data-testid="main-layout">{children}</div>,
}))
vi.mock('@/hooks/use-page-api', () => ({ usePageAPI: () => undefined }))
vi.mock('@/components/shared/page-header', () => ({
  PageHeader: ({ title, titleAccent, actions }: { title: string; titleAccent: string; actions?: ReactNode }) => (
    <header>
      <h1>{`${title} ${titleAccent}`}</h1>
      {actions}
    </header>
  ),
}))
// A marker for any number cards: the page must draw none (PRD-291 §4.11), so this never appears.
vi.mock('@/components/shared/stats-bar', () => ({
  StatsBar: ({ stats }: { stats: ReadonlyArray<{ label: string }> }) => (
    <div data-testid="number-cards">{stats.map((stat) => <span key={stat.label}>{stat.label}</span>)}</div>
  ),
}))
vi.mock('@/hooks/use-document-api', () => ({
  useDocuments: (team?: string) => {
    docs.lastTeam = team
    return { data: docs.list, refetch: docs.refetch }
  },
  useUploadDocument: () => ({ mutateAsync: vi.fn(), isLoading: false }),
  useDeleteDocument: () => ({ mutateAsync: vi.fn() }),
}))
vi.mock('@/hooks/use-document-lists', () => ({
  useDocumentTotals: () => {
    if (docs.statuses === undefined) return { data: undefined }
    const counted = docs.statuses ?? docs.list.reduce<Record<string, number>>(
      (counts, { status }) => ({ ...counts, [status]: (counts[status] ?? 0) + 1 }), {},
    )
    return { data: { total: Object.values(counted).reduce((sum, count) => sum + count, 0), chunks: 0, statuses: counted } }
  },
  useDocumentPages: ({ firstPage = [] }: { firstPage?: ListedDocument[] }) => ({
    documents: firstPage, loading: false, error: null, hasMore: false, loadingMore: false, showMore: vi.fn(), retry: vi.fn(),
  }),
  useRefreshDocumentLists: () => docs.refreshLists,
}))
vi.mock('@/hooks/use-teams', () => ({ useTeams: () => ({ data: [] }), useDocumentTeamCounts: () => ({ data: undefined }) }))
vi.mock('@/hooks/use-cloud-storage', () => ({
  useCloudConnections: () => ({ data: cloud.drives, isLoading: false, error: null, refetch: vi.fn() }),
  useTriggerSync: () => ({ mutateAsync: vi.fn() }),
  useSelectRootFolder: () => ({ mutateAsync: vi.fn() }),
}))
vi.mock('@/hooks/use-database-knowledge', () => ({
  useDatabaseKnowledge: () => ({
    sources: db.sources, templates: [], loading: false,
    deleteSource: vi.fn(), syncSchema: vi.fn(), getSchemaMetadata: vi.fn(), fetchSources: vi.fn(),
  }),
}))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ canEdit: true, isLoading: false, workspace: { id: docs.workspaceId, role: 'owner' } }),
}))
// The section bodies, as markers: this test is about which one the address draws, not what they draw.
vi.mock('@/components/knowledge/CodeGraphPanel', () => ({
  CodeGraphPanel: ({ indexOpen }: { indexOpen: boolean }) => <div data-testid="body-codegraph">{indexOpen && <div role="dialog" aria-label="Index a repository" />}</div>,
}))
vi.mock('@/components/knowledge/BusinessGraphPanel', () => ({ BusinessGraphPanel: () => <div data-testid="body-knowledge-graph" /> }))
vi.mock('@/components/knowledge/GraphDiffBanner', () => ({ GraphDiffBanner: () => null }))
vi.mock('@/components/knowledge/memory-tab', () => ({ MemoryTab: () => <div data-testid="body-memory" /> }))
vi.mock('@/components/knowledge/MultimodalKnowledgePanel', () => ({ MultimodalKnowledgePanel: () => <div data-testid="tab-multimodal" /> }))
vi.mock('@/components/knowledge/DatabaseQueryExplorer', () => ({
  DatabaseQueryExplorer: ({ selectedSource }: { selectedSource?: { name: string } }) => (
    <div data-testid="tab-explorer" data-source={selectedSource?.name ?? ''} />
  ),
}))
vi.mock('@/components/knowledge/QueryTemplatesGrid', () => ({ QueryTemplatesGrid: () => <div data-testid="tab-templates" /> }))
vi.mock('@/components/knowledge/SemanticLayerBuilder', () => ({ SemanticLayerBuilder: () => <div data-testid="tab-semantic" /> }))
vi.mock('@/components/knowledge/TrainingExamplesManager', () => ({ TrainingExamplesManager: () => <div data-testid="tab-training" /> }))
vi.mock('@/components/knowledge/AddDatabaseModal', () => ({
  AddDatabaseModal: ({ isOpen }: { isOpen: boolean }) => (isOpen ? <div role="dialog" aria-label="Add a database" /> : null),
}))
vi.mock('@/components/shared/delete-confirmation', () => ({ DeleteConfirmation: () => null }))
vi.mock('@/components/context/rag-context-builder', () => ({ RAGContextBuilder: () => <div data-testid="tab-rag" /> }))
vi.mock('@/components/documents/document-processing', () => ({ DocumentProcessing: () => <div data-testid="tab-processing" /> }))
vi.mock('@/components/documents/library/document-list', () => ({ DocumentList: () => <div data-testid="tab-library" /> }))
vi.mock('@/components/documents/provider-browser', () => ({ ProviderBrowser: () => <div data-testid="drive-folders" /> }))
vi.mock('@/components/documents/semantic-search', () => ({ SemanticSearch: () => <div data-testid="tab-search" /> }))
vi.mock('@/components/documents/document-details-modal', () => ({ DocumentDetailsModal: () => null }))
vi.mock('@/components/documents/delete-confirmation-modal', () => ({ DeleteConfirmationModal: () => null }))
vi.mock('@/components/documents/upload-provider-modal', () => ({
  UploadProviderModal: ({ open }: { open: boolean }) => (open ? <div role="dialog" aria-label="Upload" /> : null),
}))

import DocumentsSectionPage from '@/app/documents/[...section]/page'
import DocumentsPage from '@/app/documents/page'
import { useKeptChoice } from '@/components/documents/sections/use-kept-choice'
import { useKeptTeamFilter } from '@/components/documents/sections/use-kept-team-filter'

/** Each section's address and the marker only its body draws (Documents opens on its Library tab, Database on SQL Explorer). */
const SECTIONS = [
  ['Documents', '/documents', 'tab-library'],
  ['Database', '/documents/database', 'tab-explorer'],
  ['CodeGraph', '/documents/codegraph', 'body-codegraph'],
  ['Knowledge Graph', '/documents/knowledge-graph', 'body-knowledge-graph'],
  ['Memory', '/documents/memory', 'body-memory'],
] as const
const MARKERS = SECTIONS.map(([, , marker]) => marker)
const ROW = { name: 'Knowledge Base sections' }
/** The removed cards' own labels ("Documents", the fourth, is also a section's name, so it is not looked for). */
const OLD_CARD_LABELS = ['Processing Status', 'Storage Used', 'Last Sync']
const STYLES = [['Studio', true], ['Classic', false]] as const
/** Room for the four sections' modules to load once, on a busy machine. */
const LOAD_MS = 60_000

/** A listed document with the given status. */
const listed = (id: number, status: string): ListedDocument => ({ id, filename: `file-${id}.pdf`, status, file_size: 2048 })
const ONE_FINISHED = [{ id: 1, filename: 'terms.pdf', status: 'completed', file_size: 2048 }]
/** Two being processed, one failed, and two finished. */
const THREE_UNFINISHED = [
  listed(1, 'processing'), listed(2, 'processing'), listed(3, 'failed'), listed(4, 'completed'), listed(5, 'processed'),
]

/** The page at `address`, as Next routes it: /documents to page.tsx, anything under it to the catch-all. */
function openAt(address: string) {
  nav.pathname = address
  const client = new QueryClient()
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  return render(address === '/documents' ? <DocumentsPage /> : <DocumentsSectionPage />, { wrapper })
}

const drawnMarkers = () => MARKERS.filter((marker) => screen.queryByTestId(marker) !== null)
const ownTabs = (container: HTMLElement) =>
  Array.from(container.querySelectorAll('nav.cc-tabs button.cc-tab'), (tab) => tab.textContent)
/** Classic's tab strip: Radix tabs, each label with its count after it. */
const classicTabs = () => screen.getAllByRole('tab').map((tab) => tab.textContent)

beforeAll(async () => {
  // Loaded first, so that each opening below only has to draw.
  await Promise.all([
    import('@/components/documents/sections/codegraph-section'),
    import('@/components/documents/sections/database-section'),
    import('@/components/documents/sections/knowledge-graph-section'),
    import('@/components/documents/sections/memory-section'),
  ])
  for (const [label, address, marker] of SECTIONS) {
    if (label === 'Documents') continue
    openAt(address)
    await screen.findByTestId(marker)
    cleanup()
  }
}, LOAD_MS)
beforeEach(() => {
  nav.router.replace.mockClear()
  Object.assign(view, { studio: true, subEntriesDrawn: true })
  workspaces.next += 1
  Object.assign(docs, { workspaceId: `ws-case-${workspaces.next}`, lastTeam: undefined, list: ONE_FINISHED, statuses: null })
  docs.refreshLists.mockClear()
  docs.refetch.mockClear()
  db.sources = []
  cloud.drives = []
  localStorage.clear()
})
afterEach(cleanup)

describe('each address draws its own section', () => {
  it.each(SECTIONS)('%s at %s, and no other', (label, address, marker) => {
    openAt(address)
    expect(screen.getByTestId('main-layout')).toBeInTheDocument()
    expect(screen.getByRole('heading', { level: 1, name: label })).toBeInTheDocument()
    expect(drawnMarkers()).toEqual([marker])
    expect(nav.router.replace).not.toHaveBeenCalled()
  })

  it.each(['/documents/nowhere', '/documents/businessgraph', '/documents/database/extra'])(
    'an unknown address (%s) shows Documents and is replaced with /documents',
    (address) => {
      openAt(address)
      expect(drawnMarkers()).toEqual(['tab-library'])
      expect(nav.router.replace).toHaveBeenCalledWith('/documents')
    },
  )
})

describe('the in-page row of the five sections (O2, US-206)', () => {
  it.each(STYLES)('is not drawn where the chrome on screen draws sub-entries (%s)', (_style, studio) => {
    Object.assign(view, { studio, subEntriesDrawn: true })
    for (const [, address] of SECTIONS) {
      openAt(address)
      expect(screen.queryByRole('navigation', ROW)).toBeNull()
      cleanup()
    }
  })

  it.each(STYLES)('is five links to the five addresses, the current one marked, under a theme that draws none (%s)', (_style, studio) => {
    Object.assign(view, { studio, subEntriesDrawn: false })
    for (const [label, address] of SECTIONS) {
      openAt(address)
      const links = within(screen.getByRole('navigation', ROW)).getAllByRole('link')
      expect(links.map((link) => link.getAttribute('href'))).toEqual(SECTIONS.map(([, href]) => href))
      expect(links.map((link) => link.textContent)).toEqual(SECTIONS.map(([name]) => name))
      const current = links.filter((link) => link.getAttribute('aria-current') === 'page')
      expect(current.map((link) => link.textContent)).toEqual([label])
      cleanup()
    }
  })

  it("marks the current link with Studio's strip class", () => {
    view.subEntriesDrawn = false
    openAt('/documents/memory')
    const active = within(screen.getByRole('navigation', ROW)).getByRole('link', { name: 'Memory' })
    expect(active).toHaveClass('cc-tab', 'active')
    expect(within(screen.getByRole('navigation', ROW)).getByRole('link', { name: 'Documents' })).not.toHaveClass('active')
  })
})

describe('the tabs inside Documents and Database', () => {
  it('Documents: Library, Search and Processing with its count, held in the section (Studio)', () => {
    docs.list = [...ONE_FINISHED, listed(2, 'uploaded')]
    const { container } = openAt('/documents')
    expect(ownTabs(container)).toEqual(['Library', 'Search', 'Processing1'])
    fireEvent.click(screen.getByRole('button', { name: 'Search' }))
    expect(screen.getByTestId('tab-search')).toBeInTheDocument()
    expect(screen.queryByTestId('tab-library')).toBeNull()
    expect(nav.router.replace).not.toHaveBeenCalled()
  })

  it.each(STYLES)('Documents: what had tabs of its own is folded under the search, and is no tab (%s)', (_style, studio) => {
    view.studio = studio
    openAt('/documents')
    const search = screen.getByRole(studio ? 'button' : 'tab', { name: 'Search' })
    if (studio) fireEvent.click(search)
    else fireEvent.mouseDown(search)
    expect(screen.queryByTestId('tab-rag')).toBeNull()
    expect(screen.queryByTestId('tab-multimodal')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Advanced' }))
    expect(screen.getByTestId('tab-rag')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Tables, images and formulas' }))
    expect(screen.getByTestId('tab-multimodal')).toBeInTheDocument()
  })

  it('Documents: the storage chosen in Library holds across its tabs, and leaving a drive reads the documents again', () => {
    cloud.drives = [{ id: 7, app_name: 'DROPBOX', status: 'active', sync_enabled: true, total_documents_synced: 0 }]
    openAt('/documents')
    fireEvent.click(screen.getByRole('button', { name: 'Dropbox' }))
    expect(screen.getByTestId('drive-folders')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Search' }))
    fireEvent.click(screen.getByRole('button', { name: 'Library' }))
    expect(screen.getByTestId('drive-folders')).toBeInTheDocument()
    expect(docs.refreshLists).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'All documents' }))
    expect(screen.getByTestId('tab-library')).toBeInTheDocument()
    expect(docs.refreshLists).toHaveBeenCalledTimes(1)
    expect(docs.refetch).toHaveBeenCalledTimes(1)
    fireEvent.click(screen.getByRole('button', { name: 'Automatos storage' }))
    expect(docs.refreshLists).toHaveBeenCalledTimes(1)
  })

  it('Database: SQL Explorer to Audit History, held in the section (Studio)', () => {
    const { container } = openAt('/documents/database')
    expect(ownTabs(container)).toEqual([
      'SQL Explorer', 'Semantic Layer', 'Query Templates', 'Training', 'Schema Browser', 'Audit History',
    ])
    fireEvent.click(screen.getByRole('button', { name: 'Schema Browser' }))
    expect(screen.getByText('Connect a database first to browse the schema.')).toBeInTheDocument()
    expect(screen.queryByTestId('tab-explorer')).toBeNull()
  })

  it('Classic draws them as tabs, and the section row as links beside them never takes their place', () => {
    Object.assign(view, { studio: false, subEntriesDrawn: false })
    openAt('/documents/database')
    expect(screen.getAllByRole('tab').map((tab) => tab.textContent)).toEqual([
      'SQL Explorer', 'Semantic Layer', 'Query Templates', 'Training', 'Schema Browser', 'Audit History',
    ])
    fireEvent.mouseDown(screen.getByRole('tab', { name: 'Query Templates' }))
    expect(screen.getByTestId('tab-templates')).toBeInTheDocument()
    expect(within(screen.getByRole('navigation', ROW)).getAllByRole('link')).toHaveLength(SECTIONS.length)
  })
})

describe("the head's one main button opens the section's dialog (PRD-315 4.13)", () => {
  const headButtons = () => within(screen.getByRole('banner')).queryAllByRole('button')

  it.each([
    ['/documents', 'Upload documents', 'Upload'],
    ['/documents/database', 'Add database', 'Add a database'],
    ['/documents/codegraph', 'Index repo', 'Index a repository'],
  ])('%s: %s', (address, button, dialog) => {
    openAt(address)
    expect(headButtons().map((one) => one.textContent)).toEqual([button])
    expect(screen.queryByRole('dialog')).toBeNull()
    fireEvent.click(headButtons()[0])
    expect(screen.getAllByRole('dialog').map((one) => one.getAttribute('aria-label'))).toEqual([dialog])
  })

  it('Knowledge Graph imports a graph, and Memory has none', () => {
    openAt('/documents/knowledge-graph')
    expect(headButtons().map((one) => one.textContent)).toEqual(['Import graph'])
    cleanup()
    openAt('/documents/memory')
    expect(headButtons()).toEqual([])
  })
})

describe('the page draws no number cards (PRD-291 §4.11, D1)', () => {
  it.each(STYLES)('%s draws none, on any section, whatever the documents', (_style, studio) => {
    view.studio = studio
    docs.list = THREE_UNFINISHED
    for (const [, address] of SECTIONS) {
      openAt(address)
      expect(screen.queryByTestId('number-cards'), address).toBeNull()
      for (const label of OLD_CARD_LABELS) expect(screen.queryByText(label), `${address}: ${label}`).toBeNull()
      cleanup()
    }
  })
})

describe("the Processing tab's label says what is not finished (PRD-291 §4.11, PRD-315 2.16)", () => {
  const processingLabel = (container: HTMLElement) => ownTabs(container)[2]

  it('Studio: one waiting and two processing give 3; the finished ones are not counted', () => {
    docs.list = [listed(1, 'uploaded'), listed(2, 'processing'), listed(3, 'processing'), listed(4, 'completed'), listed(5, 'processed')]
    const { container } = openAt('/documents')
    expect(processingLabel(container)).toBe('Processing3')
    const tab = screen.getByRole('button', { name: /^Processing/ })
    expect(within(tab).getByText('3')).toHaveClass('cc-tab-ct')
  })

  it('Classic: the same count, as its tab strip draws one', () => {
    view.studio = false
    docs.list = [listed(1, 'uploaded'), listed(2, 'processing'), listed(3, 'processing')]
    openAt('/documents')
    expect(classicTabs()).toEqual(['Library', 'Search', 'Processing(3)'])
  })

  it.each(STYLES)('%s: with failures it says how many failed, which is what the tab opens on', (_style, studio) => {
    view.studio = studio
    docs.list = THREE_UNFINISHED
    const { container } = openAt('/documents')
    expect(studio ? processingLabel(container) : classicTabs()[2]).toBe('Processing: 1 failed')
    // Classic hides a label that has an icon on a phone, so the words must stand without one.
    expect(screen.getByText('Processing: 1 failed')).not.toHaveClass('hidden')
  })

  it('counts what the server holds, not the documents the page has loaded (PRD-315 3.3)', () => {
    docs.list = [listed(1, 'completed')]
    docs.statuses = { completed: 1930, failed: 12 }
    const { container } = openAt('/documents')
    expect(processingLabel(container)).toBe('Processing: 12 failed')
  })

  it.each(STYLES)('%s: draws no count until the server has counted', (_style, studio) => {
    view.studio = studio
    docs.list = [listed(1, 'processing')]
    docs.statuses = undefined
    const { container } = openAt('/documents')
    expect(studio ? processingLabel(container) : classicTabs()[2]).toBe('Processing')
  })

  it('counts an upload the backend has only stored (uploaded), which the old cards missed', () => {
    docs.list = [listed(1, 'uploaded'), listed(2, 'completed')]
    const { container } = openAt('/documents')
    expect(processingLabel(container)).toBe('Processing1')
  })

  it.each([
    ['Studio', true, 'Processing'],
    ['Classic', false, 'Processing(0)'],
  ] as const)('with none unfinished, %s draws what its tab strip draws for zero', (_style, studio, label) => {
    view.studio = studio
    docs.list = [listed(1, 'completed'), listed(2, 'processed')]
    const { container } = openAt('/documents')
    expect(studio ? processingLabel(container) : classicTabs()[2]).toBe(label)
  })

  it('follows the documents as they change', () => {
    docs.list = [listed(1, 'processing'), listed(2, 'uploaded')]
    const { container, rerender } = openAt('/documents')
    expect(processingLabel(container)).toBe('Processing2')
    docs.list = [listed(1, 'completed'), listed(2, 'processing')]
    rerender(<DocumentsPage />)
    expect(processingLabel(container)).toBe('Processing1')
    docs.list = [listed(1, 'completed'), listed(2, 'failed')]
    rerender(<DocumentsPage />)
    expect(processingLabel(container)).toBe('Processing: 1 failed')
    docs.list = [listed(1, 'completed'), listed(2, 'completed')]
    rerender(<DocumentsPage />)
    expect(processingLabel(container)).toBe('Processing')
  })
})

/**
 * D6 — the team filter survived a move between sections while the page was one mounted component. Each section is
 * an address now and the page mounts again, so the chosen team is kept per workspace (use-kept-team-filter.ts).
 * The pick is made through the same setter the filter calls; Radix's Select is not driven in jsdom here.
 */
describe('the team filter survives a move between sections, in its own workspace only', () => {
  const KEPT_IN = 'ws-kb-team'
  const AGENT_EYE = /Agent-eye view/

  function pickTeam(team: string | null) {
    const kept = renderHook(() => useKeptTeamFilter(KEPT_IN))
    act(() => kept.result.current[1](team))
    kept.unmount()
  }

  afterEach(() => pickTeam(null))

  it('Classic: the filter shows on every section and keeps the team on each, and back on Documents', () => {
    Object.assign(view, { studio: false })
    docs.workspaceId = KEPT_IN
    pickTeam('finance')
    for (const [, address] of [...SECTIONS, SECTIONS[0]]) {
      openAt(address)
      expect(docs.lastTeam, address).toBe('finance')
      expect(screen.getByText(AGENT_EYE), address).toHaveTextContent('finance')
      cleanup()
    }
  })

  it('Studio: the filter shows inside Documents, and the team is still chosen after Database and back', () => {
    docs.workspaceId = KEPT_IN
    pickTeam('finance')
    openAt('/documents')
    expect(screen.getByText(AGENT_EYE)).toHaveTextContent('finance')
    cleanup()
    openAt('/documents/database')
    expect(screen.queryByText(AGENT_EYE)).toBeNull()
    expect(docs.lastTeam).toBe('finance')
    cleanup()
    openAt('/documents')
    expect(screen.getByText(AGENT_EYE)).toHaveTextContent('finance')
  })

  it("does not carry one workspace's team into another", () => {
    docs.workspaceId = KEPT_IN
    pickTeam('finance')
    docs.workspaceId = 'ws-kb-other'
    openAt('/documents/memory')
    expect(docs.lastTeam).toBeUndefined()
    cleanup()
    openAt('/documents')
    expect(screen.queryByText(AGENT_EYE)).toBeNull()
  })
})

/**
 * D6 — the open tab inside Documents and inside Database, and the chosen database source, survived a move between
 * sections too while the page was one mounted component. They are kept the same way as the team (use-kept-choice.ts),
 * and a kept value that is no longer valid falls back to the default.
 */
describe('the open tabs and the chosen database source survive a move between sections', () => {
  const SALES = { id: 1, name: 'Sales' }
  const BILLING = { id: 2, name: 'Billing' }
  const SCHEMA_EMPTY = 'Connect a database first to browse the schema.'
  const explorerSource = () => screen.getByTestId('tab-explorer').getAttribute('data-source')

  function moveThrough(...addresses: string[]) {
    for (const address of addresses) {
      cleanup()
      openAt(address)
    }
  }

  it("keeps Documents' open tab after Memory and back", () => {
    openAt('/documents')
    fireEvent.click(screen.getByRole('button', { name: 'Search' }))
    moveThrough('/documents/memory', '/documents')
    expect(screen.getByTestId('tab-search')).toBeInTheDocument()
    expect(screen.queryByTestId('tab-library')).toBeNull()
  })

  it("keeps Database's open tab after CodeGraph and back", () => {
    openAt('/documents/database')
    fireEvent.click(screen.getByRole('button', { name: 'Schema Browser' }))
    moveThrough('/documents/codegraph', '/documents/database')
    expect(screen.getByText(SCHEMA_EMPTY)).toBeInTheDocument()
    expect(screen.queryByTestId('tab-explorer')).toBeNull()
  })

  it('keeps the chosen database source after Documents and back, and falls back to the first once it is gone', () => {
    db.sources = [SALES, BILLING]
    openAt('/documents/database')
    expect(explorerSource()).toBe(SALES.name)
    fireEvent.click(screen.getByText(BILLING.name))
    expect(explorerSource()).toBe(BILLING.name)
    moveThrough('/documents', '/documents/database')
    expect(explorerSource()).toBe(BILLING.name)
    db.sources = [SALES]
    moveThrough('/documents/database')
    expect(explorerSource()).toBe(SALES.name)
  })

  it('opens the default tab when the kept one is not one of the tabs', () => {
    for (const [choice, address, marker] of [
      ['documents-tab', '/documents', 'tab-library'],
      ['database-tab', '/documents/database', 'tab-explorer'],
    ] as const) {
      const kept = renderHook(() => useKeptChoice(choice, docs.workspaceId))
      act(() => kept.result.current[1]('businessgraph'))
      kept.unmount()
      openAt(address)
      expect(screen.getByTestId(marker), choice).toBeInTheDocument()
      cleanup()
    }
  })

  it("does not carry one workspace's tab into another", () => {
    openAt('/documents')
    fireEvent.click(screen.getByRole('button', { name: 'Search' }))
    cleanup()
    docs.workspaceId = `${docs.workspaceId}-other`
    openAt('/documents')
    expect(screen.getByTestId('tab-library')).toBeInTheDocument()
  })
})
