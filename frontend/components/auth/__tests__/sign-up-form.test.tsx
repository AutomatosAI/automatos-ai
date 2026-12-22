/**
 * Tests for the `/sign-up` route wrapper using Clerk's prebuilt `<SignUp />` component.
 *
 * Verifies:
 * - SaaS edition renders Clerk `<SignUp />` inside the centered `bg-background` container with
 *   `signInUrl="/sign-in"`, `fallbackRedirectUrl="/"`, no `forceRedirectUrl`, and semantic theme tokens.
 * - Privacy and Terms links (`https://automatos.app/privacy`, `https://automatos.app/terms`) remain
 *   accessible below the card on every step.
 * - Local and enterprise editions redirect to `"/"` without mounting `<SignUp />`.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'
import React from 'react'

type CapturedSignUpProps = Record<string, unknown>

const { redirectMock, signUpPropsMock } = vi.hoisted(() => ({
  redirectMock: vi.fn((to: string) => {
    throw new Error(`NEXT_REDIRECT:${to}`)
  }),
  signUpPropsMock: vi.fn<(props: CapturedSignUpProps) => void>(),
}))

vi.mock('next/navigation', () => ({
  redirect: redirectMock,
}))

vi.mock('@clerk/nextjs', () => ({
  SignUp: (props: CapturedSignUpProps) => {
    signUpPropsMock(props)
    return <div data-testid="clerk-sign-up" />
  },
}))

async function loadSignUpPage(edition: 'saas' | 'local' | 'enterprise') {
  vi.stubEnv('NEXT_PUBLIC_AUTH_EDITION', edition)
  const mod = await import('@/app/sign-up/[[...rest]]/page')
  return mod.default
}

beforeEach(() => {
  redirectMock.mockClear()
  signUpPropsMock.mockClear()
})

afterEach(() => {
  cleanup()
  vi.unstubAllEnvs()
  vi.resetModules()
  vi.restoreAllMocks()
})

describe('/sign-up page with Clerk SignUp', () => {
  it('renders Clerk SignUp inside the centered bg-background container in SaaS mode', async () => {
    const SignUpPage = await loadSignUpPage('saas')
    const { container } = render(<SignUpPage />)

    expect(redirectMock).not.toHaveBeenCalled()
    expect(screen.getByTestId('clerk-sign-up')).toBeInTheDocument()
    expect(container.firstChild).toHaveClass('min-h-screen', 'bg-background')

    expect(signUpPropsMock).toHaveBeenCalledTimes(1)
    const props = signUpPropsMock.mock.calls[0][0]
    expect(props.signInUrl).toBe('/sign-in')
    expect(props.fallbackRedirectUrl).toBe('/')
    expect(props).not.toHaveProperty('forceRedirectUrl')

    const appearance = props.appearance as {
      elements: Record<string, string>
      layout: Record<string, string>
    }
    expect(appearance.elements.rootBox).toBe('mx-auto')
    expect(appearance.elements.card).toContain('bg-card')
    expect(appearance.elements.card).toContain('border-border')
    expect(appearance.elements.formFieldInput).toContain('text-foreground')
    expect(appearance.layout.privacyPageUrl).toBe('https://automatos.app/privacy')
    expect(appearance.layout.termsPageUrl).toBe('https://automatos.app/terms')
  })

  it("renders accessible Privacy and Terms links to the company site in a new tab", async () => {
    const SignUpPage = await loadSignUpPage('saas')
    render(<SignUpPage />)

    const privacy = screen.getByRole('link', { name: 'Privacy' })
    const terms = screen.getByRole('link', { name: 'Terms' })
    expect(privacy).toHaveAttribute('href', 'https://automatos.app/privacy')
    expect(terms).toHaveAttribute('href', 'https://automatos.app/terms')
    for (const link of [privacy, terms]) {
      expect(link).toHaveAttribute('target', '_blank')
      expect(link).toHaveAttribute('rel', 'noopener noreferrer')
    }
  })

  it.each(['local', 'enterprise'] as const)(
    'redirects to "/" in %s edition without mounting Clerk SignUp',
    async (edition) => {
      vi.spyOn(console, 'error').mockImplementation(() => {})
      const SignUpPage = await loadSignUpPage(edition)

      expect(() => render(<SignUpPage />)).toThrow('NEXT_REDIRECT:/')
      expect(redirectMock).toHaveBeenCalledWith('/')
      expect(signUpPropsMock).not.toHaveBeenCalled()
    },
  )
})
