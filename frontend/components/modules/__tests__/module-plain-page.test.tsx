/**
 * PRD-288 Wave 1 (US-105, §9.4) — the host's own plain page at /m/<namespace>/<slug>/...
 * (an address no page names lists the module's built-in and described pages, §11.5)
 *
 * It loads `GET /api/modules/{namespace.slug}` and shows the module's name, version and state, its
 * parts and any part left out with the module it waits for; when the caller can't use the module,
 * why, with a link to Settings › Modules; for a module the install does not know, the shared empty
 * state. MainLayout (which wears the active theme) is a pass-through here, as in the route tests.
 */
import type { ReactNode } from 'react'
import { screen, waitFor, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  getModules: vi.fn(),
  getModule: vi.fn(),
  switchModuleOn: vi.fn(),
  switchModuleOff: vi.fn(),
  requestModuleInstall: vi.fn(),
  setCurrentPage: vi.fn(),
}))
// One object for every render: a fresh one per render would be a new dependency each time.
const params = vi.hoisted(() => ({ namespace: 'automatos', slug: 'example', rest: ['anything', 'below'] }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1', name: 'Acme', role: 'member' } }),
}))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('next/navigation', () => ({
  useParams: () => params,
  usePathname: () => '/m/automatos/example/anything/below',
  useRouter: () => ({ replace: vi.fn(), push: vi.fn() }),
  useSearchParams: () => new URLSearchParams(''),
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

import ModulePage from '@/app/m/[namespace]/[slug]/[[...rest]]/page'
import {
  MODULES_SETTINGS_HREF,
  OPEN_MODULES_SETTINGS,
  PAGE_NOT_HERE,
  PAGE_NOT_YET,
  ROLE_HAS_NO_ACCESS,
  STATE_LABELS,
  UNKNOWN_MODULE,
} from '@/lib/modules/labels'
import { EXAMPLE_PAGES, MODULE_ID, ROWS_BY_STATE, moduleRow, rowWithPages } from '@/lib/modules/__tests__/module-row-fixture'
import { refusal, renderWithQuery } from '@/components/settings/modules/__tests__/modules-fixtures'
import { DESCRIBED_PAGES, rowWithDescribedPages } from '@/lib/described-pages/__tests__/page-fixtures'

const PARTS = [
  { socket: 'records', form: 'data' as const, files: ['records.json'], left_out_for: null },
  { socket: 'screens', form: 'data' as const, files: ['screens.json', 'list.json'], left_out_for: 'acme.maps' },
]

function renderPage() {
  return renderWithQuery(<ModulePage />)
}

beforeEach(() => {
  for (const mock of Object.values(api)) mock.mockReset()
})

describe('a module the caller may use', () => {
  it('shows its name, version, state and parts, and the part left out with what it waits for', async () => {
    api.getModule.mockResolvedValue(moduleRow({ ...ROWS_BY_STATE.on, parts: PARTS }))
    renderPage()

    const facts = await screen.findByTestId('module-facts')
    expect(api.getModule).toHaveBeenCalledWith(MODULE_ID)
    expect(screen.getByTestId('main-layout')).toBeInTheDocument()
    expect(screen.getByTestId('page-title')).toHaveTextContent('Example')
    expect(within(facts).getByText('0.1.0')).toBeInTheDocument()
    expect(within(facts).getByTestId('module-state')).toHaveTextContent(STATE_LABELS.on)
    expect(within(facts).getByText('Records · data')).toBeInTheDocument()
    expect(within(facts).getByText('screens.json, list.json')).toBeInTheDocument()
    expect(within(facts).getByTestId('module-part-left-out')).toHaveTextContent('acme.maps')
    expect(screen.queryByTestId('module-cannot-use')).toBeNull()
  })
})

describe('what the page says about pages', () => {
  it('lists the module’s pages by label and link when it has some and the address names none', async () => {
    api.getModule.mockResolvedValue(rowWithPages())
    renderPage()

    const facts = await screen.findByTestId('module-facts')
    const links = within(screen.getByTestId('module-page-links')).getAllByRole('link')
    expect(links.map((link) => [link.textContent, link.getAttribute('href')])).toEqual(
      EXAMPLE_PAGES.map((page) => [page.label, page.href]),
    )
    expect(within(facts).getByText(PAGE_NOT_HERE)).toBeInTheDocument()
    expect(within(facts).queryByText(PAGE_NOT_YET)).toBeNull()
  })

  it('lists a module’s described pages too, for an address none of them names', async () => {
    api.getModule.mockResolvedValue(rowWithDescribedPages())
    renderPage()

    await screen.findByTestId('module-facts')
    const links = within(screen.getByTestId('module-page-links')).getAllByRole('link')
    expect(links.map((link) => [link.textContent, link.getAttribute('href')])).toEqual(
      DESCRIBED_PAGES.map((page) => [page.label, page.href]),
    )
  })

  it('keeps the sentence about no pages of its own for a module that names none', async () => {
    api.getModule.mockResolvedValue(ROWS_BY_STATE.on)
    renderPage()

    const facts = await screen.findByTestId('module-facts')
    expect(within(facts).getByText(PAGE_NOT_YET)).toBeInTheDocument()
    expect(screen.queryByTestId('module-page-links')).toBeNull()
  })
})

describe('a module the caller may not see', () => {
  it('says why and links to Settings › Modules', async () => {
    api.getModule.mockResolvedValue(ROWS_BY_STATE.not_allowed)
    renderPage()

    const cannot = await screen.findByTestId('module-cannot-use')
    expect(within(cannot).getByText(ROWS_BY_STATE.not_allowed.allowed.reason as string)).toBeInTheDocument()
    expect(within(cannot).getByRole('link', { name: OPEN_MODULES_SETTINGS })).toHaveAttribute('href', MODULES_SETTINGS_HREF)
    expect(screen.getByTestId('module-facts')).toBeInTheDocument()
  })

  it("says the role is why when the module is present, allowed and on", async () => {
    api.getModule.mockResolvedValue(moduleRow({ ...ROWS_BY_STATE.on, visible: false }))
    renderPage()

    const cannot = await screen.findByTestId('module-cannot-use')
    expect(within(cannot).getByText(ROLE_HAS_NO_ACCESS)).toBeInTheDocument()
  })
})

describe('a module the install does not know', () => {
  it('shows the shared empty state and does not ask again', async () => {
    api.getModule.mockRejectedValue(refusal(404, 'No such module.'))
    renderPage()

    expect(await screen.findByText(UNKNOWN_MODULE)).toBeInTheDocument()
    expect(screen.getByRole('link', { name: OPEN_MODULES_SETTINGS })).toHaveAttribute('href', MODULES_SETTINGS_HREF)
    await waitFor(() => expect(api.getModule).toHaveBeenCalledTimes(1))
    expect(screen.queryByTestId('module-facts')).toBeNull()
  })
})
