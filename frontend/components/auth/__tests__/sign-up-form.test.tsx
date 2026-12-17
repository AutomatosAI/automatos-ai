/**
 * Clerk production readiness ("Automatos billing options", 19 Oct 2026, section 4, bug 3): in
 * waitlist mode Clerk refuses the sign-up with `sign_up_restricted_waitlist`, and the app's own
 * sign-up form showed "You're on the list" without ever joining the waitlist, so the email was
 * lost. The form now joins Clerk's waitlist with the email it was given (clerk.joinWaitlist, the
 * call Studio's waitlist form makes) and only says "on the list" once Clerk has accepted it.
 *
 * Clerk, Next's router, image and link, and framer-motion are stubbed; the form and its parts
 * are real.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import React from 'react'

const {
  createMock,
  prepareMock,
  attemptMock,
  authenticateWithRedirectMock,
  setActiveMock,
  joinWaitlistMock,
  pushMock,
  authState,
  navState,
} = vi.hoisted(() => ({
  createMock: vi.fn(),
  prepareMock: vi.fn(),
  attemptMock: vi.fn(),
  authenticateWithRedirectMock: vi.fn(),
  setActiveMock: vi.fn(),
  joinWaitlistMock: vi.fn(),
  pushMock: vi.fn(),
  authState: { isLoaded: true },
  navState: { params: new URLSearchParams('') },
}))

vi.mock('@clerk/nextjs', () => ({
  useSignUp: () => ({
    isLoaded: authState.isLoaded,
    signUp: {
      create: createMock,
      prepareEmailAddressVerification: prepareMock,
      attemptEmailAddressVerification: attemptMock,
      authenticateWithRedirect: authenticateWithRedirectMock,
    },
    setActive: setActiveMock,
  }),
  useClerk: () => ({ joinWaitlist: joinWaitlistMock }),
}))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: pushMock, replace: vi.fn() }),
  useSearchParams: () => navState.params,
}))
vi.mock('next/image', () => ({
  default: (props: { alt?: string; src?: unknown }) =>
    React.createElement('img', { alt: props.alt ?? '', src: typeof props.src === 'string' ? props.src : '' }),
}))
vi.mock('next/link', () => ({
  default: ({ href, children }: { href: string; children: React.ReactNode }) => <a href={href}>{children}</a>,
}))
vi.mock('framer-motion', () => ({
  motion: { div: ({ children, className }: { children?: React.ReactNode; className?: string }) => <div className={className}>{children}</div> },
  AnimatePresence: ({ children }: { children?: React.ReactNode }) => <>{children}</>,
}))

import { SignUpForm } from '../sign-up-form'

const EMAIL = 'person@example.test'
const ON_THE_LIST = "You're on the list"
const WAITLIST_MODE = { errors: [{ code: 'sign_up_restricted_waitlist', message: 'Sign-ups are currently unavailable.' }] }

function submitSignUp(email = EMAIL) {
  fireEvent.change(screen.getByLabelText('Email'), { target: { value: email } })
  fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'correct-horse-battery' } })
  const form = screen.getByRole('button', { name: /create account/i }).closest('form')
  if (!form) throw new Error('the sign-up form is not rendered')
  fireEvent.submit(form)
}

beforeEach(() => {
  authState.isLoaded = true
  navState.params = new URLSearchParams('')
  createMock.mockReset()
  prepareMock.mockReset()
  attemptMock.mockReset()
  authenticateWithRedirectMock.mockReset()
  setActiveMock.mockReset()
  joinWaitlistMock.mockReset()
  pushMock.mockReset()
  vi.spyOn(console, 'error').mockImplementation(() => {})
})

afterEach(() => {
  vi.useRealTimers()
  cleanup()
  vi.restoreAllMocks()
})

describe('SignUpForm in waitlist mode', () => {
  it("joins Clerk's waitlist with the email it was given, then says so", async () => {
    createMock.mockRejectedValue(WAITLIST_MODE)
    joinWaitlistMock.mockResolvedValue({ id: 'wle_test' })
    render(<SignUpForm />)

    submitSignUp()

    expect(await screen.findByRole('heading', { name: ON_THE_LIST })).toBeInTheDocument()
    expect(joinWaitlistMock).toHaveBeenCalledTimes(1)
    expect(joinWaitlistMock).toHaveBeenCalledWith({ emailAddress: EMAIL })
    expect(screen.getByText(`We'll notify you at ${EMAIL} when your spot is ready`)).toBeInTheDocument()
    expect(prepareMock).not.toHaveBeenCalled()
  })

  it("shows Clerk's message, and never says 'on the list', when the join fails", async () => {
    createMock.mockRejectedValue(WAITLIST_MODE)
    joinWaitlistMock.mockRejectedValue({ errors: [{ longMessage: 'Too many requests. Try again in a minute.' }] })
    render(<SignUpForm />)

    submitSignUp()

    expect(await screen.findByText('Too many requests. Try again in a minute.')).toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: ON_THE_LIST })).toBeNull()
  })

  it('falls back to a plain message when the join fails without one', async () => {
    createMock.mockRejectedValue(WAITLIST_MODE)
    joinWaitlistMock.mockRejectedValue(new Error('network down'))
    render(<SignUpForm />)

    submitSignUp()

    expect(await screen.findByText('Could not add you to the waitlist. Please try again.')).toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: ON_THE_LIST })).toBeNull()
  })
})

describe('SignUpForm legal links', () => {
  it("links the company site's Privacy and Terms pages, in a new tab", () => {
    render(<SignUpForm />)

    const privacy = screen.getByRole('link', { name: 'Privacy' })
    const terms = screen.getByRole('link', { name: 'Terms' })
    expect(privacy).toHaveAttribute('href', 'https://automatos.app/privacy')
    expect(terms).toHaveAttribute('href', 'https://automatos.app/terms')
    for (const link of [privacy, terms]) {
      expect(link).toHaveAttribute('target', '_blank')
      expect(link).toHaveAttribute('rel', 'noopener noreferrer')
    }
  })

  it('keeps them once the visitor is on the waitlist', async () => {
    createMock.mockRejectedValue(WAITLIST_MODE)
    joinWaitlistMock.mockResolvedValue({ id: 'wle_test' })
    render(<SignUpForm />)

    submitSignUp()

    expect(await screen.findByRole('heading', { name: ON_THE_LIST })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Privacy' })).toHaveAttribute('href', 'https://automatos.app/privacy')
    expect(screen.getByRole('link', { name: 'Terms' })).toHaveAttribute('href', 'https://automatos.app/terms')
  })
})

describe('SignUpForm outside waitlist mode', () => {
  it('goes on to email verification and never touches the waitlist', async () => {
    createMock.mockResolvedValue({})
    prepareMock.mockResolvedValue({})
    render(<SignUpForm />)

    submitSignUp()

    expect(await screen.findByRole('heading', { name: 'Verify Email' })).toBeInTheDocument()
    expect(createMock).toHaveBeenCalledWith({ emailAddress: EMAIL, password: 'correct-horse-battery' })
    expect(joinWaitlistMock).not.toHaveBeenCalled()
  })

  it('shows any other sign-up error without joining the waitlist', async () => {
    createMock.mockRejectedValue({ errors: [{ code: 'form_identifier_exists', longMessage: 'That email address is taken.' }] })
    render(<SignUpForm />)

    submitSignUp()

    expect(await screen.findByText('That email address is taken.')).toBeInTheDocument()
    expect(joinWaitlistMock).not.toHaveBeenCalled()
    expect(screen.queryByRole('heading', { name: ON_THE_LIST })).toBeNull()
  })
})

describe('VerifyEmailForm recovery and numeric input', () => {
  async function reachVerifyStep() {
    createMock.mockResolvedValue({})
    prepareMock.mockResolvedValue({})
    render(<SignUpForm />)
    submitSignUp()
    await screen.findByRole('heading', { name: 'Verify Email' })
    prepareMock.mockClear()
  }

  it('uses numeric input attributes and strips non-digit characters', async () => {
    await reachVerifyStep()

    const codeInput = screen.getByLabelText('Verification Code')
    expect(codeInput).toHaveAttribute('inputMode', 'numeric')
    expect(codeInput).toHaveAttribute('pattern', '[0-9]*')

    fireEvent.change(codeInput, { target: { value: '12a-34b5678' } })
    expect(codeInput).toHaveValue('123456')
  })

  it('resends verification code with confirmation and 30-second cooldown', async () => {
    await reachVerifyStep()
    vi.useFakeTimers()

    const resendBtn = screen.getByRole('button', { name: /resend code/i })
    expect(resendBtn).toBeEnabled()

    await act(async () => {
      fireEvent.click(resendBtn)
      await Promise.resolve()
    })

    expect(prepareMock).toHaveBeenCalledTimes(1)
    expect(prepareMock).toHaveBeenCalledWith({ strategy: 'email_code' })
    expect(screen.getByRole('status')).toHaveTextContent(/new verification code/i)
    expect(screen.getByRole('button', { name: /resend code \(30s\)/i })).toBeDisabled()

    await act(async () => {
      vi.advanceTimersByTime(10_000)
    })
    expect(screen.getByRole('button', { name: /resend code \(20s\)/i })).toBeDisabled()

    await act(async () => {
      vi.advanceTimersByTime(20_000)
    })
    expect(screen.getByRole('button', { name: /^resend code$/i })).toBeEnabled()
  })

  it('returns to sign-up form on Change email with email intact and code/error cleared', async () => {
    await reachVerifyStep()
    attemptMock.mockRejectedValue({ errors: [{ longMessage: 'Incorrect verification code.' }] })

    const codeInput = screen.getByLabelText('Verification Code')
    fireEvent.change(codeInput, { target: { value: '123456' } })
    fireEvent.submit(codeInput.closest('form')!)
    expect(await screen.findByText('Incorrect verification code.')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: /change email/i }))

    expect(await screen.findByRole('heading', { name: 'Create your account' })).toBeInTheDocument()
    expect(screen.getByLabelText('Email')).toHaveValue(EMAIL)
    expect(screen.queryByText('Incorrect verification code.')).toBeNull()

    // Re-entering verification starts with an empty code
    submitSignUp()
    await screen.findByRole('heading', { name: 'Verify Email' })
    expect(screen.getByLabelText('Verification Code')).toHaveValue('')
  })

  it('redirects to sanitized redirect_url after email verification completes', async () => {
    navState.params = new URLSearchParams('redirect_url=/marketplace?tab=agents')
    attemptMock.mockResolvedValue({ status: 'complete', createdSessionId: 'sess_123' })
    setActiveMock.mockResolvedValue(undefined)

    await reachVerifyStep()
    const codeInput = screen.getByLabelText('Verification Code')
    fireEvent.change(codeInput, { target: { value: '654321' } })
    fireEvent.submit(codeInput.closest('form')!)

    await waitFor(() => expect(pushMock).toHaveBeenCalledWith('/marketplace?tab=agents'))
  })
})

describe('SignUpForm OAuth hardening and redirect sanitization', () => {
  it('disables all sign-up controls while OAuth redirect is pending and passes safe redirect_url', async () => {
    navState.params = new URLSearchParams('redirect_url=/marketplace?tab=agents')
    let rejectOAuth!: (reason?: unknown) => void
    authenticateWithRedirectMock.mockImplementation(
      () => new Promise((_, reject) => { rejectOAuth = reject }),
    )

    render(<SignUpForm />)
    fireEvent.click(screen.getByRole('button', { name: /github/i }))

    expect(authenticateWithRedirectMock).toHaveBeenCalledWith({
      strategy: 'oauth_github',
      redirectUrl: '/sso-callback?redirect_url=%2Fmarketplace%3Ftab%3Dagents',
      redirectUrlComplete: '/marketplace?tab=agents',
    })
    expect(screen.getByRole('button', { name: /github/i })).toBeDisabled()
    expect(screen.getByRole('button', { name: /google/i })).toBeDisabled()
    expect(screen.getByRole('button', { name: /create account/i })).toBeDisabled()

    await act(async () => {
      rejectOAuth({ errors: [{ longMessage: 'OAuth provider is temporarily unavailable.' }] })
      await Promise.resolve()
    })

    expect(await screen.findByText('OAuth provider is temporarily unavailable.')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /github/i })).toBeEnabled()
    expect(screen.getByRole('button', { name: /google/i })).toBeEnabled()
    expect(screen.getByRole('button', { name: /create account/i })).toBeEnabled()
  })

  it.each(['//evil.example', 'https://evil.example/steal', 'javascript:alert(1)'])(
    'falls back to "/" for unsafe redirect_url %s',
    async (unsafeUrl) => {
      navState.params = new URLSearchParams({ redirect_url: unsafeUrl })
      authenticateWithRedirectMock.mockResolvedValue(undefined)

      render(<SignUpForm />)
      fireEvent.click(screen.getByRole('button', { name: /google/i }))

      expect(authenticateWithRedirectMock).toHaveBeenCalledWith({
        strategy: 'oauth_google',
        redirectUrl: '/sso-callback',
        redirectUrlComplete: '/',
      })
    },
  )

  it('disables OAuth and submit controls before Clerk finishes loading', () => {
    authState.isLoaded = false
    render(<SignUpForm />)

    expect(screen.getByRole('button', { name: /github/i })).toBeDisabled()
    expect(screen.getByRole('button', { name: /google/i })).toBeDisabled()
    expect(screen.getByRole('button', { name: /create account/i })).toBeDisabled()
  })
})

describe('SignUpForm accessibility and light-mode contrast', () => {
  it('exposes dynamic aria-label on the password visibility toggle and avoids dark-only contrast classes', () => {
    const { container } = render(<SignUpForm />)

    expect(screen.getByRole('heading', { name: 'Create your account' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /create account/i })).toBeInTheDocument()

    const toggle = screen.getByRole('button', { name: 'Show password' })
    expect(screen.getByLabelText('Password')).toHaveAttribute('type', 'password')
    fireEvent.click(toggle)
    expect(screen.getByRole('button', { name: 'Hide password' })).toBeInTheDocument()
    expect(screen.getByLabelText('Password')).toHaveAttribute('type', 'text')

    expect(container.innerHTML).not.toContain('hover:text-white')
    expect(container.innerHTML).not.toContain('bg-black/50')
    expect(screen.getByText('Or register with')).toHaveClass('bg-card')
  })
})
