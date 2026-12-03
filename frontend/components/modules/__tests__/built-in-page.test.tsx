/**
 * PRD-288 §10.4 (US-203) — a module's built-in page at /m/<namespace>/<slug>/<path>.
 *
 * The route loads the module's row as the host's own page does, finds the built-in page whose
 * path is the rest of the address, and draws the screen this build registered for
 * `<module id>/<page id>` inside Suspense, under the shell's page header. A module the caller may
 * not use says why, as the host's own page does; a page this build ships no screen for says so; a
 * path no page names, and a row from a server that sends no `pages`, draw the host's own page as
 * before. A screen that throws draws the core's page error in its place, and the header stays.
 *
 * The registry is mocked with test screens (no built-in page exists in core); each lookup answers
 * the same loader every time. MainLayout (which wears the active theme) is a pass-through, as in
 * module-plain-page.test.tsx.
 */
import type { ReactNode } from 'react'
import { fireEvent, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  getModules: vi.fn(),
  getModule: vi.fn(),
  switchModuleOn: vi.fn(),
  switchModuleOff: vi.fn(),
  requestModuleInstall: vi.fn(),
  setCurrentPage: vi.fn(),
}))
// The route's params, set once before each render and the same object on every render after it.
const route = vi.hoisted(() => ({ params: { namespace: 'automatos', slug: 'example' } as Record<string, unknown> }))
const navigation = vi.hoisted(() => ({ router: { replace: vi.fn(), push: vi.fn() }, search: new URLSearchParams('') }))
// The test's registry: `<module id>/<page id>` to a loader that is the same function on every lookup.
const registry = vi.hoisted(() => ({ loaders: new Map<string, () => Promise<{ default: () => unknown }>>() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1', name: 'Acme', role: 'member' } }),
}))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
// The real module keeps unstable_rethrow, which the page boundary calls on an error.
vi.mock('next/navigation', async (importOriginal) => ({
  ...(await importOriginal<typeof import('next/navigation')>()),
  useParams: () => route.params,
  usePathname: () => '/m/automatos/example',
  useRouter: () => navigation.router,
  useSearchParams: () => navigation.search,
}))
vi.mock('next/link', () => ({
  default: ({ href, children }: { href: string; children: ReactNode }) => <a href={href}>{children}</a>,
}))
vi.mock('@/components/layout/main-layout', () => ({
  MainLayout: ({ children }: { children: ReactNode }) => <div data-testid="main-layout">{children}</div>,
}))
// The route can draw a described page, whose change bar is lane E's (PRD-288 §11.7): not under test here.
vi.mock('@/components/described-pages/edit/page-change-bar', () => ({
  PageChangeBar: () => <div data-testid="page-change-bar-stub" />,
}))
vi.mock('@/lib/modules/built-in-pages', () => ({
  BUILT_IN_PAGES: registry.loaders,
  builtInScreen: (moduleId: string, pageId: string) => registry.loaders.get(`${moduleId}/${pageId}`) ?? null,
}))

import ModulePage from '@/app/m/[namespace]/[slug]/[[...rest]]/page'
import { PAGE_ERROR_TEST_ID, PAGE_ERROR_TEXT } from '@/components/theme-host/page-boundary'
import { LOADING_PAGE, MODULES_SETTINGS_HREF, OPEN_MODULES_SETTINGS, PAGE_NOT_IN_BUILD } from '@/lib/modules/labels'
import { MODULE_ID, ROWS_BY_STATE, rowWithPages } from '@/lib/modules/__tests__/module-row-fixture'
import { renderWithQuery } from '@/components/settings/modules/__tests__/modules-fixtures'

const SECRET_DETAIL = 'internal detail that must not reach the screen'

function OverviewScreen() {
  return <p data-testid="screen-overview">The overview screen</p>
}

function TimelineScreen() {
  return <p data-testid="screen-timeline">The timeline screen</p>
}

function BrokenScreen(): ReactNode {
  throw new Error(SECRET_DETAIL)
}

const LOAD_OVERVIEW = () => Promise.resolve({ default: OverviewScreen })
const LOAD_TIMELINE = () => Promise.resolve({ default: TimelineScreen })
const LOAD_BROKEN = () => Promise.resolve({ default: BrokenScreen })

function renderAt(rest?: readonly string[]) {
  route.params = rest === undefined ? { namespace: 'automatos', slug: 'example' } : { namespace: 'automatos', slug: 'example', rest }
  return renderWithQuery(<ModulePage />)
}

beforeEach(() => {
  for (const mock of Object.values(api)) mock.mockReset()
  registry.loaders.clear()
  registry.loaders.set(`${MODULE_ID}/overview`, LOAD_OVERVIEW)
  registry.loaders.set(`${MODULE_ID}/timeline`, LOAD_TIMELINE)
})

afterEach(() => {
  vi.restoreAllMocks()
})

describe('a built-in page the caller may use', () => {
  it("draws the module's own page (path empty) from its registered screen, under the shell's header", async () => {
    api.getModule.mockResolvedValue(rowWithPages())
    renderAt()

    expect(await screen.findByTestId('screen-overview')).toBeInTheDocument()
    expect(api.getModule).toHaveBeenCalledWith(MODULE_ID)
    expect(screen.getByTestId('main-layout')).toBeInTheDocument()
    expect(screen.getByTestId('page-title')).toHaveTextContent('Overview')
    expect(screen.queryByTestId('module-facts')).toBeNull()
    expect(screen.queryByTestId('module-cannot-use')).toBeNull()
  })

  it('draws a nested page from the screen registered for its own id', async () => {
    api.getModule.mockResolvedValue(rowWithPages())
    renderAt(['incidents', 'timeline'])

    expect(await screen.findByTestId('screen-timeline')).toBeInTheDocument()
    expect(screen.getByTestId('page-title')).toHaveTextContent('Timeline')
    expect(screen.queryByTestId('screen-overview')).toBeNull()
  })

  it('draws a read-only module’s page too: its pages can still be read', async () => {
    api.getModule.mockResolvedValue(rowWithPages('read_only'))
    renderAt()

    expect(await screen.findByTestId('screen-overview')).toBeInTheDocument()
  })
})

describe('a built-in page the caller may not use', () => {
  it.each([
    ['switched off', rowWithPages('off'), ROWS_BY_STATE.off.on.reason as string],
    ['not allowed', rowWithPages('not_allowed'), ROWS_BY_STATE.not_allowed.allowed.reason as string],
  ])('says why when the module is %s, links to Settings › Modules, and draws no screen', async (_label, row, reason) => {
    api.getModule.mockResolvedValue(row)
    renderAt()

    const cannot = await screen.findByTestId('module-cannot-use')
    expect(within(cannot).getByText(reason)).toBeInTheDocument()
    expect(within(cannot).getByRole('link', { name: OPEN_MODULES_SETTINGS })).toHaveAttribute('href', MODULES_SETTINGS_HREF)
    expect(screen.getByTestId('page-title')).toHaveTextContent('Overview')
    expect(screen.queryByTestId('screen-overview')).toBeNull()
    expect(screen.queryByLabelText(LOADING_PAGE)).toBeNull()
  })
})

describe('a built-in page this build ships no screen for', () => {
  it('says in one sentence that the page is not part of this build', async () => {
    api.getModule.mockResolvedValue(rowWithPages())
    renderAt(['incidents'])

    expect(await screen.findByTestId('module-page-not-in-build')).toHaveTextContent(PAGE_NOT_IN_BUILD)
    expect(screen.getByTestId('page-title')).toHaveTextContent('Incidents')
    expect(screen.queryByTestId('module-facts')).toBeNull()
  })
})

describe('a built-in screen that throws', () => {
  it("draws the core's page error in its place, and the shell's page header stays", async () => {
    const error = vi.spyOn(console, 'error').mockImplementation(() => undefined)
    registry.loaders.set(`${MODULE_ID}/incident`, LOAD_BROKEN)
    api.getModule.mockResolvedValue(rowWithPages())
    renderAt(['incidents'])

    const shown = await screen.findByTestId(PAGE_ERROR_TEST_ID)
    expect(shown).toHaveTextContent(PAGE_ERROR_TEXT)
    expect(shown).not.toHaveTextContent(SECRET_DETAIL)
    expect(screen.getByTestId('page-title')).toHaveTextContent('Incidents')
    expect(screen.getByTestId('main-layout')).toBeInTheDocument()
    expect(error).toHaveBeenCalledWith('[theme-host]', 'page', expect.any(Error))
  })
})

describe('a built-in screen whose code failed to load', () => {
  it('imports it again on "Try again" and then draws the screen', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    const load = vi
      .fn<() => Promise<{ default: () => unknown }>>()
      .mockRejectedValueOnce(new Error('Loading chunk failed'))
      .mockResolvedValue({ default: OverviewScreen })
    registry.loaders.set(`${MODULE_ID}/overview`, load)
    api.getModule.mockResolvedValue(rowWithPages())
    renderAt()

    expect(await screen.findByTestId(PAGE_ERROR_TEST_ID)).toHaveTextContent(PAGE_ERROR_TEXT)
    expect(load).toHaveBeenCalledTimes(1)

    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))

    expect(await screen.findByTestId('screen-overview')).toBeInTheDocument()
    expect(load).toHaveBeenCalledTimes(2)
    expect(screen.queryByTestId(PAGE_ERROR_TEST_ID)).toBeNull()
  })
})

describe("the host's own page, as before Wave 2", () => {
  it('draws it for a path no page names', async () => {
    api.getModule.mockResolvedValue(rowWithPages())
    renderAt(['nowhere', 'below'])

    expect(await screen.findByTestId('module-facts')).toBeInTheDocument()
    expect(screen.getByTestId('page-title')).toHaveTextContent('Example')
    expect(screen.queryByTestId('screen-overview')).toBeNull()
  })

  it('draws it for a row from an older server, whose parts send no pages field at all', async () => {
    const row = ROWS_BY_STATE.on
    expect(row.parts.every((part) => !('pages' in part))).toBe(true)
    api.getModule.mockResolvedValue(row)
    renderAt()

    expect(await screen.findByTestId('module-facts')).toBeInTheDocument()
    expect(screen.getByTestId('page-title')).toHaveTextContent('Example')
    expect(screen.queryByTestId('screen-overview')).toBeNull()
  })
})
