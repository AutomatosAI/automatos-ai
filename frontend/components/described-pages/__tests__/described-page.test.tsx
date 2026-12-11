/**
 * PRD-288 §11.7: a module's described page at /m/<namespace>/<slug>/<path>.
 *
 * The route finds the described page the row names at that path and draws it under the shell's page
 * header: for a caller who may not use the module, why (nothing is fetched); while the page loads, a
 * loading state; a refusal, the server's sentence and a retry; a page answer the browser cannot read, one
 * sentence and nothing else; otherwise lane E's change bar (mocked here) and the page from `root` down.
 * A part that throws draws the core's page error in its place, and the header stays. Text is plain
 * text, never markup.
 *
 * Since PRD-300 Wave 2 (US-221) the page is one A2UI message drawn by the dashboards' renderer. The live surface is
 * loaded with `next/dynamic` in the browser only; here the mock hands it over at once, as the dashboards' tests do.
 * A message the renderer refuses draws one sentence and nothing of the page.
 */
import type { ReactNode } from 'react'
import { fireEvent, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  getModules: vi.fn(),
  getModule: vi.fn(),
  setCurrentPage: vi.fn(),
  getModulePage: vi.fn(),
  getModuleRecordTypes: vi.fn(),
  listModuleRecords: vi.fn(),
  countModuleRecords: vi.fn(),
  getModuleRecord: vi.fn(),
  createModuleRecord: vi.fn(),
  changeModuleRecord: vi.fn(),
  runModuleRecordAction: vi.fn(),
}))
// One object for every render of a test; each test sets what it needs before it renders.
const navigation = vi.hoisted(() => ({
  router: { replace: vi.fn(), push: vi.fn() },
  search: { get: (_name: string): string | null => null } as { get: (name: string) => string | null },
  params: { namespace: 'automatos', slug: 'example', rest: ['incidents'] } as Record<string, unknown>,
}))
const workspace = vi.hoisted(() => ({ value: { workspace: { id: 'ws-1', name: 'Acme', role: 'member' } } }))
const bar = vi.hoisted(() => ({ seen: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => workspace.value }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
// The real module keeps unstable_rethrow, which the page boundary calls on an error.
vi.mock('next/navigation', async (importOriginal) => ({
  ...(await importOriginal<typeof import('next/navigation')>()),
  useParams: () => navigation.params,
  usePathname: () => '/m/automatos/example/incidents',
  useRouter: () => navigation.router,
  useSearchParams: () => navigation.search,
}))
vi.mock('next/link', () => ({
  default: ({ href, children }: { href: string; children: ReactNode }) => <a href={href}>{children}</a>,
}))
vi.mock('next/dynamic', async () => {
  const live = await import('../live-module-surface')
  return { default: () => live.LiveModuleSurface }
})
vi.mock('@/components/layout/main-layout', () => ({
  MainLayout: ({ children }: { children: ReactNode }) => <div data-testid="main-layout">{children}</div>,
}))
vi.mock('@/components/described-pages/edit/page-change-bar', () => ({
  PageChangeBar: (props: unknown) => {
    bar.seen(props)
    return <div data-testid="page-change-bar-stub" />
  },
}))

import ModulePage from '@/app/m/[namespace]/[slug]/[[...rest]]/page'
import { PAGE_ERROR_TEST_ID, PAGE_ERROR_TEXT } from '@/components/theme-host/page-boundary'
import { refusal, renderWithQuery } from '@/components/settings/modules/__tests__/modules-fixtures'
import type { PageMessage } from '@/lib/dashboards/types'
import { DOCUMENT_REFUSED, LOADING_DESCRIBED_PAGE, PAGE_SURFACE_REFUSED } from '@/lib/described-pages/labels'
import {
  EXAMPLE_DOCUMENT,
  INCIDENT_ONE,
  RECORDS,
  documentOf,
  messageOf,
  pageAnswer,
  rowWithDescribedPages,
} from '@/lib/described-pages/__tests__/page-fixtures'
import { MODULE_ID, ROWS_BY_STATE } from '@/lib/modules/__tests__/module-row-fixture'

import { renderDescribed } from './render-described'

const EXAMPLE: PageMessage = EXAMPLE_DOCUMENT
const MARKUP: PageMessage = documentOf({ id: 'words', component: 'Text', text: '<b>x</b>' })
/** A page the renderer cannot draw: a component core's catalogue does not have. */
const UNDRAWABLE: PageMessage = messageOf([
  { id: 'root', component: 'Stack', children: ['title', 'gauge'] },
  { id: 'title', component: 'Heading', text: 'A page with a gauge' },
  { id: 'gauge', component: 'Gauge', label: 'Speed' },
])
const SECRET_DETAIL = 'internal detail that must not reach the screen'

beforeEach(() => {
  for (const mock of Object.values(api)) mock.mockReset()
  bar.seen.mockReset()
  navigation.search = new URLSearchParams('')
  navigation.params = { namespace: 'automatos', slug: 'example', rest: ['incidents'] }
  api.countModuleRecords.mockResolvedValue(3)
  api.listModuleRecords.mockResolvedValue({ records: [INCIDENT_ONE], next_cursor: null })
})

afterEach(() => {
  vi.restoreAllMocks()
})

describe('the route draws a described page', () => {
  it("draws the page the row names at the path, from its message, under the shell's header", async () => {
    api.getModule.mockResolvedValue(rowWithDescribedPages())
    api.getModulePage.mockResolvedValue(pageAnswer(EXAMPLE))
    api.getModuleRecordTypes.mockResolvedValue(RECORDS)
    renderWithQuery(<ModulePage />)

    expect(await screen.findByTestId('dp-root')).toBeInTheDocument()
    expect(api.getModulePage).toHaveBeenCalledWith(MODULE_ID, 'incidents')
    expect(api.getModuleRecordTypes).toHaveBeenCalledWith(MODULE_ID)
    expect(screen.getByTestId('described-page')).toBeInTheDocument()
    expect(screen.getByTestId('main-layout')).toBeInTheDocument()
    expect(screen.getByTestId('page-title')).toHaveTextContent('Incidents')
    expect(screen.getByTestId('dp-counts')).toBeInTheDocument()
    expect(screen.getByTestId('dp-open')).toBeInTheDocument()
    expect(screen.queryByTestId('module-facts')).toBeNull()
  })
})

describe('a described page the caller may not use', () => {
  it.each([
    ['switched off', rowWithDescribedPages('off'), ROWS_BY_STATE.off.on.reason as string],
    ['not allowed', rowWithDescribedPages('not_allowed'), ROWS_BY_STATE.not_allowed.allowed.reason as string],
  ])('says why when the module is %s, and fetches nothing', async (_label, row, reason) => {
    renderDescribed(api, EXAMPLE, { row })

    const cannot = await screen.findByTestId('module-cannot-use')
    expect(within(cannot).getByText(reason)).toBeInTheDocument()
    expect(screen.getByTestId('page-title')).toHaveTextContent('Incidents')
    expect(api.getModulePage).not.toHaveBeenCalled()
    expect(api.getModuleRecordTypes).not.toHaveBeenCalled()
    expect(api.listModuleRecords).not.toHaveBeenCalled()
    expect(screen.queryByTestId('dp-root')).toBeNull()
  })
})

describe('reading the page', () => {
  it('shows a loading state while the page is read', async () => {
    api.getModulePage.mockReturnValue(new Promise(() => undefined))
    renderDescribed(api, EXAMPLE, { servePage: false })

    expect(await screen.findByRole('status', { name: LOADING_DESCRIBED_PAGE })).toBeInTheDocument()
    expect(screen.queryByTestId('page-change-bar-stub')).toBeNull()
    expect(screen.queryByTestId('dp-root')).toBeNull()
  })

  it('shows the server’s sentence and asks again on "Try again"', async () => {
    api.getModulePage.mockRejectedValue(refusal(403, 'Your role cannot open this page.'))
    renderDescribed(api, EXAMPLE, { servePage: false })

    expect(await screen.findByText('Your role cannot open this page.')).toBeInTheDocument()
    expect(screen.queryByTestId('dp-root')).toBeNull()
    expect(api.getModulePage).toHaveBeenCalledTimes(1)
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    await waitFor(() => expect(api.getModulePage).toHaveBeenCalledTimes(2))
  })

  it('refuses a page answer the browser cannot read with one sentence, and draws nothing of it', async () => {
    api.getModulePage.mockRejectedValue(new Error(DOCUMENT_REFUSED))
    renderDescribed(api, EXAMPLE, { servePage: false })

    expect(await screen.findByTestId('described-page-refused')).toHaveTextContent(DOCUMENT_REFUSED)
    expect(screen.queryByTestId('dp-root')).toBeNull()
    expect(screen.queryByTestId('page-change-bar-stub')).toBeNull()
    expect(screen.queryByRole('button', { name: 'Try again' })).toBeNull()
    expect(api.getModulePage).toHaveBeenCalledTimes(1)
  })
})

describe('a drawn page', () => {
  it('draws the change bar with the page and records answers, then the document', async () => {
    renderDescribed(api, EXAMPLE)

    expect(await screen.findByTestId('dp-root')).toBeInTheDocument()
    expect(screen.getByTestId('page-change-bar-stub')).toBeInTheDocument()
    await waitFor(() =>
      expect(bar.seen).toHaveBeenLastCalledWith({ moduleId: MODULE_ID, answer: pageAnswer(EXAMPLE), records: RECORDS }),
    )
    const order = Array.from(screen.getByTestId('described-page').querySelectorAll('[data-testid]')).map((node) =>
      node.getAttribute('data-testid'),
    )
    expect(order.indexOf('page-change-bar-stub')).toBeLessThan(order.indexOf('dp-root'))
    expect(within(screen.getByTestId('dp-root')).getByTestId('dp-counts')).toBeInTheDocument()
    expect(within(screen.getByTestId('dp-root')).getByTestId('dp-open')).toBeInTheDocument()
  })

  it('draws the page in its own look: a heading and a paragraph as a module page always drew them', async () => {
    renderDescribed(api, documentOf(
      { id: 'title', component: 'Heading', text: 'Incidents this week' },
      { id: 'words', component: 'Text', text: 'Line one\nLine two' },
    ))

    const heading = await screen.findByRole('heading', { name: 'Incidents this week' })
    expect(heading.tagName).toBe('H2')
    expect(heading).toHaveClass('text-lg', 'font-semibold', 'text-foreground')
    expect(screen.getByTestId('dp-title')).toContainElement(heading)
    expect(within(screen.getByTestId('dp-words')).getByText(/Line one/)).toHaveClass('whitespace-pre-line', 'text-sm', 'text-muted-foreground')
    // A gap, not space-y: each part sits in the renderer's own element, drawn with display: contents, which a margin
    // cannot move.
    expect(screen.getByTestId('dp-root').firstElementChild).toHaveClass('flex', 'flex-col', 'gap-6')
  })

  it('draws a row side by side from the window’s md width, as a module page always did', async () => {
    renderDescribed(api, documentOf({ id: 'row', component: 'Columns', children: ['a', 'b', 'c'] },
      { id: 'a', component: 'Text', text: 'A' }, { id: 'b', component: 'Text', text: 'B' }, { id: 'c', component: 'Text', text: 'C' }))

    const row = await screen.findByTestId('dp-row')
    expect(row.firstElementChild).toHaveClass('grid', 'grid-cols-1', 'gap-6', 'md:grid-cols-3')
  })

  it('draws one sentence and nothing of the page when the renderer refuses its message', async () => {
    renderDescribed(api, UNDRAWABLE)

    expect(await screen.findByTestId('described-page-surface-refused')).toHaveTextContent(PAGE_SURFACE_REFUSED)
    expect(screen.getByRole('alert')).toHaveTextContent(PAGE_SURFACE_REFUSED)
    expect(screen.queryByText('A page with a gauge')).toBeNull()
    expect(screen.queryByTestId('dp-root')).toBeNull()
    expect(screen.getByTestId('page-change-bar-stub')).toBeInTheDocument()
  })

  it('shows Text as the characters it holds, never as markup', async () => {
    const { container } = renderDescribed(api, MARKUP)

    expect(await screen.findByTestId('dp-words')).toHaveTextContent('<b>x</b>')
    expect(container.querySelector('b')).toBeNull()
  })

  it("draws the core's page error in place of a part that throws, and the header stays", async () => {
    const error = vi.spyOn(console, 'error').mockImplementation(() => undefined)
    navigation.search = {
      get: () => {
        throw new Error(SECRET_DETAIL)
      },
    }
    renderDescribed(api, EXAMPLE)

    const shown = await screen.findByTestId(PAGE_ERROR_TEST_ID)
    expect(shown).toHaveTextContent(PAGE_ERROR_TEXT)
    expect(shown).not.toHaveTextContent(SECRET_DETAIL)
    expect(screen.getByTestId('page-title')).toHaveTextContent('Incidents')
    expect(screen.getByTestId('page-change-bar-stub')).toBeInTheDocument()
    expect(error).toHaveBeenCalledWith('[theme-host]', 'page', expect.any(Error))
  })
})
