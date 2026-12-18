/**
 * PRD-233 S7 — the shared notice a SaaS-only route renders in the local edition.
 */
import { describe, it, expect, vi, afterEach } from 'vitest'
import { render, screen, cleanup } from '@testing-library/react'
import { SaasOnlyNotice, SAAS_ONLY_NOTICE_COPY, ENTERPRISE_ONLY_NOTICE_COPY } from '../saas-only-notice'

describe('SaasOnlyNotice', () => {
  afterEach(() => {
    cleanup()
    vi.unstubAllEnvs()
    vi.resetModules()
  })

  it('names the surface and carries the owner\'s copy verbatim', () => {
    render(<SaasOnlyNotice surface="Team" />)

    expect(screen.getByTestId('saas-only-notice')).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Team' })).toBeInTheDocument()
    expect(SAAS_ONLY_NOTICE_COPY).toBe(
      'This area is part of the hosted edition; the local edition has no accounts, teams or plans.',
    )
    expect(screen.getByText(SAAS_ONLY_NOTICE_COPY)).toBeInTheDocument()
  })

  it('offers a way back into the product (chat)', () => {
    render(<SaasOnlyNotice surface="Workspace Admin" />)
    const back = screen.getByRole('link', { name: /back to chat/i })
    expect(back).toHaveAttribute('href', '/chat')
  })

  it('renders Enterprise-specific copy when AUTH_EDITION is enterprise', async () => {
    vi.resetModules()
    vi.stubEnv('NEXT_PUBLIC_AUTH_EDITION', 'enterprise')
    const mod = await import('../saas-only-notice')
    const EnterpriseNotice = mod.SaasOnlyNotice

    render(<EnterpriseNotice surface="Invitations" />)

    expect(screen.getByTestId('saas-only-notice')).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Invitations' })).toBeInTheDocument()
    expect(screen.getByText(ENTERPRISE_ONLY_NOTICE_COPY)).toBeInTheDocument()
    expect(screen.queryByText(SAAS_ONLY_NOTICE_COPY)).toBeNull()
  })
})
