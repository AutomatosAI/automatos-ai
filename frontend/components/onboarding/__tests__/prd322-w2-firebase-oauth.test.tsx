/**
 * PRD-322 Wave 2 (US-202) — Firebase Hosting dual-auth setup card & OAuth 2.0 PKCE callback page.
 */
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const { apiGet, apiRequest, mockSearchParams } = vi.hoisted(() => ({
  apiGet: vi.fn(),
  apiRequest: vi.fn(),
  mockSearchParams: new URLSearchParams(),
}))

vi.mock('next/navigation', () => ({
  useSearchParams: () => mockSearchParams,
}))

vi.mock('next/link', () => ({
  default: ({ href, children, ...rest }: { href: string; children: React.ReactNode }) => (
    <a href={href} {...rest}>{children}</a>
  ),
}))

vi.mock('@/lib/api-client', () => ({
  apiClient: {
    get: apiGet,
    request: apiRequest,
  },
}))

vi.mock('@/lib/theme-host/api', () => ({
  useStepUp: <T extends (...args: never[]) => unknown>(fn: T) => fn,
}))

vi.mock('@/lib/edition-name', () => ({
  isEnterprise: false,
}))

import OAuthCallbackPage from '@/app/tools/oauth/callback/page'
import { OAUTH_PENDING_PREFIX } from '@/components/onboarding/firebase-oauth-section'
import { SetupConnectionCard } from '@/components/onboarding/setup-connection-card'
import type { TurnSetupConnection } from '@/types'

const FIREBASE_SETUP: TurnSetupConnection = {
  credentialType: 'google_firebase_hosting',
  displayName: 'Google Firebase Hosting',
  category: 'deploy_target',
  deepLinkUrl: 'https://console.firebase.google.com/',
  deepLinkLabel: 'Open Firebase Console',
  setupSteps: ['Open Firebase Console and accept ToS on the $0 Spark plan.'],
  requiredScopes: ['roles/firebasehosting.admin'],
  fields: [
    { name: 'project_id', label: 'Firebase Project ID', kind: 'text', required: true, placeholder: 'my-project' },
    { name: 'site_id', label: 'Hosting Site ID', kind: 'text', required: false, placeholder: 'my-project' },
    { name: 'service_account_json', label: 'Service Account JSON', kind: 'secret_multiline', required: true, placeholder: '{}' },
  ],
  slotName: null,
  reason: null,
  supportsVaultRef: true,
}

beforeEach(() => {
  apiGet.mockReset()
  apiRequest.mockReset()
  window.sessionStorage.clear()
  for (const key of Array.from(mockSearchParams.keys())) {
    mockSearchParams.delete(key)
  }
})

afterEach(() => {
  cleanup()
})

describe('PRD-322 Wave 2 Firebase Hosting OAuth & Setup Card', () => {
  it('hides the Google OAuth option when server oauth_enabled is false', async () => {
    apiGet.mockResolvedValueOnce({ oauth_enabled: false })
    render(<SetupConnectionCard setup={FIREBASE_SETUP} canManage />)

    await waitFor(() => expect(apiGet).toHaveBeenCalledWith('/api/connectors/oauth/firebase/status'))
    expect(screen.queryByTestId('firebase-oauth-section')).toBeNull()
    expect(screen.getByTestId('setup-connection-deep-link')).toHaveAttribute(
      'href',
      'https://console.firebase.google.com/',
    )
  })

  it('shows Google OAuth with scope warning when oauth_enabled is true and starts PKCE flow', async () => {
    apiGet.mockResolvedValueOnce({
      oauth_enabled: true,
      scope_warning: 'Google OAuth grants account-wide Firebase Hosting access.',
    })
    apiRequest.mockResolvedValueOnce({
      authorize_url: 'https://accounts.google.com/o/oauth2/v2/auth?state=st_123',
      state: 'st_123',
      expires_in: 600,
      credential_id: 42,
    })

    render(<SetupConnectionCard setup={FIREBASE_SETUP} canManage />)
    expect(await screen.findByTestId('firebase-oauth-section')).toBeInTheDocument()
    expect(screen.getByText(/account-wide Firebase Hosting access/i)).toBeInTheDocument()

    // Clicking without Project ID shows validation error
    fireEvent.click(screen.getByTestId('firebase-oauth-start-btn'))
    expect(await screen.findByTestId('firebase-oauth-error')).toHaveTextContent(/Project ID/i)
  })

  it('completes OAuth callback using sessionStorage credential_id and clears state', async () => {
    window.sessionStorage.setItem(
      `${OAUTH_PENDING_PREFIX}state-abc-999`,
      JSON.stringify({ credentialId: 42, projectId: 'demo-site-12345' }),
    )
    mockSearchParams.set('code', 'google-auth-code')
    mockSearchParams.set('state', 'state-abc-999')
    apiRequest.mockResolvedValueOnce({ connected: true, provider: 'google_firebase_hosting' })

    render(<OAuthCallbackPage />)

    await waitFor(() => {
      expect(screen.getByTestId('oauth-callback-card')).toHaveAttribute('data-phase', 'done')
    })
    expect(apiRequest).toHaveBeenCalledWith('/api/connectors/oauth/callback', {
      method: 'POST',
      body: JSON.stringify({
        credential_id: 42,
        code: 'google-auth-code',
        state: 'state-abc-999',
      }),
    })
    expect(window.sessionStorage.getItem(`${OAUTH_PENDING_PREFIX}state-abc-999`)).toBeNull()
  })

  it('fails closed on OAuth callback when provider returns error=access_denied', async () => {
    mockSearchParams.set('error', 'access_denied')
    render(<OAuthCallbackPage />)

    await waitFor(() => {
      expect(screen.getByTestId('oauth-callback-card')).toHaveAttribute('data-phase', 'error')
    })
    expect(apiRequest).not.toHaveBeenCalled()
  })
})
