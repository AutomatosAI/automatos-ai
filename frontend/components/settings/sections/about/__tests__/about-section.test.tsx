/**
 * PRD-293 US-411 — Settings → About on the section frame: the edition and the version the API reports, as text;
 * "Not reported" when the answer holds no version; a failed read shows the failed card with Retry, and Retry
 * reads again; a failed read is logged and shows no version; nothing to save, so never a Save bar.
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ getSystemHealth: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/about',
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))

import { SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import type { AuthEdition } from '@/lib/auth-edition'
import { AboutSection } from '../about-section'

function renderAbout(edition: AuthEdition = 'local') {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <AboutSection isOperator readOnly={false} edition={edition} />
    </QueryClientProvider>,
  )
}

beforeEach(() => {
  api.getSystemHealth.mockReset()
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('Settings → About', () => {
  it.each([
    ['local', 'Local edition'],
    ['saas', 'Hosted edition'],
    ['enterprise', 'Enterprise edition'],
  ] as const)('%s: the edition and the version the API reports, as text', async (edition, label) => {
    api.getSystemHealth.mockResolvedValue({ overall_status: 'healthy', version: '0.12.0-rc.1' })
    renderAbout(edition)
    expect(await screen.findByTestId('about-version')).toHaveTextContent('0.12.0-rc.1')
    expect(screen.getByTestId('about-edition')).toHaveTextContent(label)
    expect(screen.queryByRole('textbox')).toBeNull()
    expect(screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)).toBeNull()
  })

  it('says "Not reported" when the answer holds no version of a release or a build', async () => {
    api.getSystemHealth.mockResolvedValue({ overall_status: 'healthy', version: '<script>' })
    renderAbout()
    expect(await screen.findByTestId('about-version')).toHaveTextContent('Not reported')
  })

  it('shows the failed card with Retry when the read fails, and Retry reads again', async () => {
    api.getSystemHealth.mockRejectedValueOnce(new Error('offline'))
    renderAbout()
    expect(await screen.findByText('About did not load')).toBeInTheDocument()
    expect(screen.getByText('Nothing was changed. This install keeps running as it is.')).toBeInTheDocument()
    expect(screen.queryByTestId('about-install')).toBeNull()
    api.getSystemHealth.mockResolvedValue({ version: 'a1b2c3d' })
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(await screen.findByTestId('about-version')).toHaveTextContent('a1b2c3d')
    expect(api.getSystemHealth).toHaveBeenCalledTimes(2)
  })

  it('shows no version, and logs, when the API does not answer', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {})
    api.getSystemHealth.mockRejectedValue(new Error('The API is not reachable.'))
    renderAbout('enterprise')

    expect(await screen.findByText('About did not load')).toBeInTheDocument()
    expect(warn).toHaveBeenCalledWith('[about] the API did not report its version:', expect.any(Error))
    expect(screen.queryByTestId('about-version')).toBeNull()
  })
})
