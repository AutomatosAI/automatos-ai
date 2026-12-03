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
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'

const nav = vi.hoisted(() => ({ pathname: '/documents' as string | null, router: { replace: vi.fn(), push: vi.fn() } }))
const view = vi.hoisted(() => ({ studio: true, subEntriesDrawn: true }))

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
  useDocuments: () => ({ data: [{ id: 1, filename: 'terms.pdf', status: 'completed', file_size: 2048 }] }),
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
    sources: [], templates: [], loading: false,
    deleteSource: vi.fn(), syncSchema: vi.fn(), getSchemaMetadata: vi.fn(), fetchSources: vi.fn(),
  }),
}))
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => ({ canEdit: true }) }))
// The section bodies, as markers: this test is about which one the address draws, not what they draw.
vi.mock('@/components/knowledge/CodeGraphPanel', () => ({ CodeGraphPanel: () => <div data-testid="body-codegraph" /> }))
vi.mock('@/components/knowledge/BusinessGraphPanel', () => ({ BusinessGraphPanel: () => <div data-testid="body-knowledge-graph" /> }))
vi.mock('@/components/knowledge/GraphDiffBanner', () => ({ GraphDiffBanner: () => null }))
vi.mock('@/components/knowledge/memory-tab', () => ({ MemoryTab: () => <div data-testid="body-memory" /> }))
vi.mock('@/components/knowledge/MultimodalKnowledgePanel', () => ({ MultimodalKnowledgePanel: () => <div data-testid="tab-multimodal" /> }))
vi.mock('@/components/knowledge/DatabaseQueryExplorer', () => ({ DatabaseQueryExplorer: () => <div data-testid="tab-explorer" /> }))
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
