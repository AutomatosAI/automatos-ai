import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render } from '@testing-library/react'
import React from 'react'

type CapturedProps = Record<string, unknown>

const clerkProviderSpy = vi.fn()
const signInSpy = vi.fn()
const useThemeMock = vi.fn<() => { resolvedTheme?: string }>()

vi.mock('@clerk/nextjs', () => ({
  ClerkProvider: (props: CapturedProps & { children?: React.ReactNode }) => {
    clerkProviderSpy(props)
    return <div data-testid="clerk-provider">{props.children}</div>
  },
  SignIn: (props: CapturedProps) => {
    signInSpy(props)
    return <div data-testid="clerk-sign-in" />
  },
  useAuth: vi.fn(),
  useUser: vi.fn(),
  useSession: vi.fn(),
  useOrganization: vi.fn(),
  useOrganizationList: vi.fn(),
  useClerk: vi.fn(),
}))

vi.mock('next-themes', () => ({
  useTheme: () => useThemeMock(),
}))

vi.mock('@/lib/auth-edition', () => ({
  isSaaS: true,
  isLocal: false,
  authEdition: 'saas',
}))

vi.mock('@/lib/edition-name', () => ({
  isEnterprise: false,
  resolveEdition: () => 'saas',
}))

vi.mock('@/components/clerk-api-client-provider', () => ({
  ClerkApiClientProvider: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}))

vi.mock('next/navigation', () => ({
  redirect: vi.fn(),
}))

import { AuthBoundary } from '@/components/providers'
import SignInPage from '@/app/sign-in/[[...rest]]/page'

describe('AuthBoundary Clerk appearance theme sync', () => {
  beforeEach(() => {
    clerkProviderSpy.mockReset()
    signInSpy.mockReset()
    useThemeMock.mockReset()
  })

  it('passes dark Studio variables and contrast elements when resolvedTheme is dark', () => {
    useThemeMock.mockReturnValue({ resolvedTheme: 'dark' })

    render(
      <AuthBoundary>
        <span>app</span>
      </AuthBoundary>,
    )

    expect(clerkProviderSpy).toHaveBeenCalledTimes(1)
    const appearance = clerkProviderSpy.mock.calls[0][0].appearance as {
      variables: Record<string, string>
      elements: Record<string, string>
    }

    expect(appearance.variables).toMatchObject({
      colorPrimary: '#f0e8db',
      colorBackground: '#221f1c',
      colorText: '#f0e8db',
      colorInputBackground: '#1a1714',
      colorInputText: '#f0e8db',
      colorTextSecondary: '#b0a38d',
      colorDanger: '#e86235',
    })

    expect(appearance.elements).toMatchObject({
      formFieldLabel: expect.stringContaining('text-foreground'),
      footer: expect.stringContaining('bg-card'),
      footerAction: expect.stringContaining('bg-transparent'),
      footerActionText: expect.stringContaining('text-muted-foreground'),
      dividerLine: expect.stringContaining('bg-border'),
      dividerText: expect.stringContaining('text-muted-foreground'),
      socialButtonsProviderIcon__github: expect.stringContaining('dark:invert'),
    })
  })

  it('passes light Studio variables when resolvedTheme is light', () => {
    useThemeMock.mockReturnValue({ resolvedTheme: 'light' })

    render(
      <AuthBoundary>
        <span>app</span>
      </AuthBoundary>,
    )

    expect(clerkProviderSpy).toHaveBeenCalledTimes(1)
    const appearance = clerkProviderSpy.mock.calls[0][0].appearance as {
      variables: Record<string, string>
    }

    expect(appearance.variables).toMatchObject({
      colorPrimary: '#1a1814',
      colorBackground: '#ffffff',
      colorText: '#1a1814',
      colorInputBackground: '#fbf8f1',
      colorInputText: '#1a1814',
      colorTextSecondary: '#5a5448',
      colorDanger: '#c44a1a',
    })
  })

  it('falls back to dark palette before client hydration when resolvedTheme is undefined', () => {
    useThemeMock.mockReturnValue({ resolvedTheme: undefined })

    render(
      <AuthBoundary>
        <span>app</span>
      </AuthBoundary>,
    )

    expect(clerkProviderSpy).toHaveBeenCalledTimes(1)
    const appearance = clerkProviderSpy.mock.calls[0][0].appearance as {
      variables: Record<string, string>
    }

    expect(appearance.variables.colorBackground).toBe('#221f1c')
    expect(appearance.variables.colorText).toBe('#f0e8db')
  })
})

describe('SignInPage Clerk props', () => {
  beforeEach(() => {
    signInSpy.mockReset()
  })

  it('inherits card appearance from ClerkProvider and uses fallbackRedirectUrl', () => {
    render(<SignInPage />)

    expect(signInSpy).toHaveBeenCalledTimes(1)
    const props = signInSpy.mock.calls[0][0] as {
      appearance?: { elements?: Record<string, string> }
      fallbackRedirectUrl?: string
      redirectUrl?: string
    }

    expect(props.fallbackRedirectUrl).toBe('/')
    expect(props.redirectUrl).toBeUndefined()
    expect(props.appearance?.elements).toEqual({ rootBox: 'mx-auto' })
  })
})
