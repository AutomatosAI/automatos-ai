/**
 * PRD-291 §4.10 (US-204, US-206, O2) — the Knowledge Base page's five sections have addresses: `/documents` (Documents,
 * app/documents/page.tsx) and `/documents/<section>` (app/documents/[...section]/page.tsx). The section on screen
 * comes from the address; an unknown one ends on Documents. The in-page row of the sections is drawn only when the
 * chrome on screen does not draw the menu's sub-entries, and then as five links with the current one marked. The
 * Documents and Database sections keep their own six tabs, and the number cards stay where they were (§4.11 removes
 * them in a later wave).
 */
import type { ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, renderHook, screen, within } from '@testing-library/react'

const nav = vi.hoisted(() => ({ pathname: '/documents' as string | null, router: { replace: vi.fn(), push: vi.fn() } }))
const view = vi.hoisted(() => ({ studio: true, subEntriesDrawn: true }))
/** The workspace the page is in, and the team the page last asked useDocuments for (undefined: all teams). */
const docs = vi.hoisted(() => ({ workspaceId: 'ws-1', lastTeam: undefined as string | undefined }))
/** The workspace's connected database sources, as useDatabaseKnowledge answers them. */
const db = vi.hoisted(() => ({ sources: [] as Array<{ id: number; name: string }> }))
/** A workspace of each case's own: the page keeps its tabs and source per workspace for as long as the app is open. */
const workspaces = vi.hoisted(() => ({ next: 0 }))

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
vi.mock('@/components/shared/stats-bar', () => ({
  StatsBar: ({ stats }: { stats: ReadonlyArray<{ label: string }> }) => (
    <div data-testid="number-cards">{stats.map((stat) => <span key={stat.label}>{stat.label}</span>)}</div>
  ),
}))
vi.mock('@/hooks/use-document-api', () => ({
  useDocuments: (team?: string) => {
    docs.lastTeam = team
    return { data: [{ id: 1, filename: 'terms.pdf', status: 'completed', file_size: 2048 }] }
  },
  useUploadDocument: () => ({ mutateAsync: vi.fn(), isLoading: false }),
  useDeleteDocument: () => ({ mutateAsync: vi.fn() }),
}))
vi.mock('@/hooks/use-teams', () => ({ useTeams: () => ({ data: [] }), useDocumentTeamCounts: () => ({ data: undefined }) }))
vi.mock('@/hooks/use-cloud-storage', () => ({
  useCloudConnections: () => ({ data: [], isLoading: false, error: null }),
  useTriggerSync: () => ({ mutateAsync: vi.fn() }),
  useSelectRootFolder: () => ({ mutateAsync: vi.fn() }),
}))
vi.mock('@/hooks/use-database-knowledge', () => ({
  useDatabaseKnowledge: () => ({
    sources: db.sources, templates: [], loading: false,
    deleteSource: vi.fn(), syncSchema: vi.fn(), getSchemaMetadata: vi.fn(), fetchSources: vi.fn(),
  }),
}))
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => ({ canEdit: true, workspace: { id: docs.workspaceId } }) }))
// The section bodies, as markers: this test is about which one the address draws, not what they draw.
vi.mock('@/components/knowledge/CodeGraphPanel', () => ({ CodeGraphPanel: () => <div data-testid="body-codegraph" /> }))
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
vi.mock('@/components/knowledge/AddDatabaseModal', () => ({ AddDatabaseModal: () => null }))
vi.mock('@/components/shared/delete-confirmation', () => ({ DeleteConfirmation: () => null }))
vi.mock('@/components/context/rag-context-builder', () => ({ RAGContextBuilder: () => <div data-testid="tab-rag" /> }))
vi.mock('@/components/documents/document-processing', () => ({ DocumentProcessing: () => <div data-testid="tab-processing" /> }))
vi.mock('@/components/documents/provider-cards', () => ({ ProviderCards: () => <div data-testid="tab-library" /> }))
vi.mock('@/components/documents/provider-browser', () => ({ ProviderBrowser: () => null }))
vi.mock('@/components/documents/local-storage-browser', () => ({ LocalStorageBrowser: () => null }))
vi.mock('@/components/documents/semantic-search', () => ({ SemanticSearch: () => <div data-testid="tab-search" /> }))
vi.mock('@/components/documents/document-details-modal', () => ({ DocumentDetailsModal: () => null }))
vi.mock('@/components/documents/delete-confirmation-modal', () => ({ DeleteConfirmationModal: () => null }))
vi.mock('@/components/documents/upload-provider-modal', () => ({ UploadProviderModal: () => null }))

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
const NUMBER_CARDS = ['Documents', 'Processing Status', 'Storage Used', 'Last Sync']
const STYLES = [['Studio', true], ['Classic', false]] as const

/** The page at `address`, as Next routes it: /documents to page.tsx, anything under it to the catch-all. */
function openAt(address: string) {
  nav.pathname = address
  return render(address === '/documents' ? <DocumentsPage /> : <DocumentsSectionPage />)
}

const numberCards = () => Array.from(screen.getByTestId('number-cards').children, (card) => card.textContent)
const drawnMarkers = () => MARKERS.filter((marker) => screen.queryByTestId(marker) !== null)
const ownTabs = (container: HTMLElement) =>
  Array.from(container.querySelectorAll('nav.cc-tabs button.cc-tab'), (tab) => tab.textContent)

beforeEach(() => {
  nav.router.replace.mockClear()
  Object.assign(view, { studio: true, subEntriesDrawn: true })
  workspaces.next += 1
  Object.assign(docs, { workspaceId: `ws-case-${workspaces.next}`, lastTeam: undefined })
  db.sources = []
})
afterEach(cleanup)

describe('each address draws its own section', () => {
  it.each(SECTIONS)('%s at %s, and no other', (_label, address, marker) => {
    openAt(address)
    expect(screen.getByTestId('main-layout')).toBeInTheDocument()
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('Knowledge Bases')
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

describe('Documents and Database keep their own six tabs', () => {
  it('Documents: Library to Upload, held in the section (Studio)', () => {
    const { container } = openAt('/documents')
    expect(ownTabs(container)).toEqual(['Library', 'Processing', 'Multimodal', 'Search', 'RAG Test', 'Upload'])
    fireEvent.click(screen.getByRole('button', { name: 'Search' }))
    expect(screen.getByTestId('tab-search')).toBeInTheDocument()
    expect(screen.queryByTestId('tab-library')).toBeNull()
    expect(nav.router.replace).not.toHaveBeenCalled()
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

describe('the number cards stay where they were (PRD-291 §4.11 removes them later)', () => {
  it('Studio draws them inside the Documents section only', () => {
    openAt('/documents')
    expect(numberCards()).toEqual(NUMBER_CARDS)
    cleanup()
    openAt('/documents/database')
    expect(screen.queryByTestId('number-cards')).toBeNull()
  })

  it('Classic draws them above the sections, on every section as before', () => {
    view.studio = false
    for (const [, address] of SECTIONS) {
      openAt(address)
      expect(numberCards()).toEqual(NUMBER_CARDS)
      cleanup()
    }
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
