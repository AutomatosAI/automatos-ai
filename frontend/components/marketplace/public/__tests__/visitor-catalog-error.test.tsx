import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const nav = vi.hoisted(() => ({ push: vi.fn(), pathname: '/marketplace', params: new URLSearchParams() }))
const api = vi.hoisted(() => ({ get: vi.fn(), getBaseUrl: () => '' }))

vi.mock('@/lib/auth-edition', () => ({
  authEdition: 'enterprise',
  isEnterprise: true,
  isSaaS: false,
  isLocal: false,
}))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: nav.push }),
  usePathname: () => nav.pathname,
  useSearchParams: () => nav.params,
}))
vi.mock('next/link', () => ({
  default: ({ href, children, ...rest }: { href: string; children: ReactNode }) => (
    <a href={href} {...rest}>
      {children}
    </a>
  ),
}))

import { useMarketplaceAccess } from '@/components/marketplace/access/marketplace-access'
import { VisitorAccessProvider } from '@/components/marketplace/access/visitor-access'
import { CATALOG_ERROR_RETRY } from '@/components/marketplace/public/copy'
import { VisitorThemesTab } from '@/components/marketplace/public/visitor-themes'
import { LOADING_LISTINGS } from '@/components/marketplace/themes/listing-format'
import { take } from '@/lib/marketplace/return-after-sign-in'

function renderWithQuery(ui: ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(<QueryClientProvider client={client}>{ui}</QueryClientProvider>)
}

beforeEach(() => {
  window.sessionStorage.clear()
  nav.push.mockReset()
  nav.pathname = '/marketplace'
  nav.params = new URLSearchParams()
  api.get.mockReset()
})

afterEach(() => {
  cleanup()
  window.sessionStorage.clear()
})

describe('Enterprise visitor catalog error and sign-in routing', () => {
  it('routes Enterprise install actions through VisitorAccessProvider to /sign-in?return_to=...', () => {
    function InstallProbe() {
      const { requireSignIn } = useMarketplaceAccess()
      return (
        <button type="button" onClick={() => requireSignIn('agents', 42)}>
          Install
        </button>
      )
    }

    renderWithQuery(
      <VisitorAccessProvider>
        <InstallProbe />
      </VisitorAccessProvider>,
    )

    fireEvent.click(screen.getByRole('button', { name: 'Install' }))
    expect(nav.push).toHaveBeenCalledWith('/sign-in?return_to=%2Fmarketplace%3Ftab%3Dagents%26item%3D42%26add%3D1')
    expect(take()).toBe('/marketplace?tab=agents&item=42&add=1')
  })

  it('replaces stuck Loading themes… with an error card and working Try again button when public catalog fails', async () => {
    api.get
      .mockRejectedValueOnce(new Error('Network error'))
      .mockResolvedValueOnce({ schema: 1, generatedAt: '2026-12-17T00:00:00Z', items: [] })

    renderWithQuery(
      <VisitorAccessProvider>
        <VisitorThemesTab />
      </VisitorAccessProvider>,
    )

    expect(await screen.findByRole('alert')).toHaveTextContent('Could not load Marketplace themes')
    expect(screen.queryByText(LOADING_LISTINGS)).not.toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Sign in' })).toHaveAttribute('href', '/sign-in?return_to=%2Fmarketplace')

    fireEvent.click(screen.getByRole('button', { name: CATALOG_ERROR_RETRY }))

    await waitFor(() => expect(screen.queryByTestId('visitor-catalog-error')).not.toBeInTheDocument())
    expect(api.get).toHaveBeenCalledTimes(2)
  })
})
