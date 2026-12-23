import React from 'react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { fireEvent, render, screen } from '@testing-library/react'

const { authenticateWithRedirectMock, routerPushMock } = vi.hoisted(() => ({
  authenticateWithRedirectMock: vi.fn(),
  routerPushMock: vi.fn(),
}))

vi.mock('@clerk/nextjs', () => ({
  useSignIn: () => ({
    isLoaded: true,
    signIn: {
      authenticateWithRedirect: authenticateWithRedirectMock,
      create: vi.fn(),
      attemptSecondFactor: vi.fn(),
    },
    setActive: vi.fn(),
  }),
}))

vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: routerPushMock }),
}))

vi.mock('next/image', () => ({
  default: (props: { alt?: string; src?: string }) =>
    React.createElement('img', { alt: props.alt ?? '', src: props.src ?? '' }),
}))

import { SignInForm } from '../sign-in-form'

describe('SignInForm OAuth origin', () => {
  beforeEach(() => {
    authenticateWithRedirectMock.mockReset()
    routerPushMock.mockReset()
  })

  it.each([
    ['GitHub', 'oauth_github'],
    ['Google', 'oauth_google'],
  ] as const)('passes origin=sign-in on %s OAuth redirectUrl', (buttonLabel, strategy) => {
    render(<SignInForm />)

    fireEvent.click(screen.getByRole('button', { name: new RegExp(buttonLabel, 'i') }))

    expect(authenticateWithRedirectMock).toHaveBeenCalledWith({
      strategy,
      redirectUrl: '/sso-callback?origin=sign-in',
      redirectUrlComplete: '/',
    })
  })
})
