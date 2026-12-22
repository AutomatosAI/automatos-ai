import React from 'react'
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { render, screen, fireEvent, waitFor, act } from '@testing-library/react'

const {
    useSignInMock,
    routerPushMock,
    redirectMock,
} = vi.hoisted(() => ({
    useSignInMock: vi.fn(),
    routerPushMock: vi.fn(),
    redirectMock: vi.fn((to: string) => {
        throw new Error(`NEXT_REDIRECT:${to}`)
    }),
}))

vi.mock('@clerk/nextjs', () => ({
    useSignIn: () => useSignInMock(),
}))

vi.mock('next/navigation', () => ({
    useRouter: () => ({ push: routerPushMock }),
    redirect: redirectMock,
}))

vi.mock('next/image', () => ({
    default: (props: { alt?: string; src?: string }) =>
        React.createElement('img', { alt: props.alt ?? '', src: props.src ?? '' }),
}))

vi.mock('@/lib/auth-edition', () => ({
    isRouteAvailableInEdition: () => true,
}))

import ResetPasswordPage from '../page'

describe('ResetPasswordPage', () => {
    beforeEach(() => {
        useSignInMock.mockReset()
        routerPushMock.mockReset()
        redirectMock.mockClear()
    })

    afterEach(() => {
        vi.useRealTimers()
    })

    it('renders the email request step on direct visit and advances to step 2 after signIn.create succeeds', async () => {
        const createMock = vi.fn().mockResolvedValue({ status: 'needs_first_factor' })
        useSignInMock.mockReturnValue({
            isLoaded: true,
            signIn: { status: null, identifier: null, create: createMock, attemptFirstFactor: vi.fn() },
            setActive: vi.fn(),
        })

        render(<ResetPasswordPage />)

        expect(screen.getByText(/step 1 of 2/i)).toBeInTheDocument()
        expect(screen.getByLabelText(/email address/i)).toBeInTheDocument()
        expect(screen.queryByLabelText(/verification code/i)).toBeNull()
        expect(screen.getByRole('link', { name: /back to sign in/i })).toHaveAttribute('href', '/sign-in')

        fireEvent.change(screen.getByLabelText(/email address/i), {
            target: { value: 'alex@acme.io' },
        })
        fireEvent.click(screen.getByRole('button', { name: /send reset code/i }))

        await waitFor(() => {
            expect(createMock).toHaveBeenCalledWith({
                strategy: 'reset_password_email_code',
                identifier: 'alex@acme.io',
            })
        })
        expect(await screen.findByLabelText(/verification code/i)).toBeInTheDocument()
        expect(screen.getByText(/step 2 of 2/i)).toBeInTheDocument()
        expect(screen.getByText(/code sent to/i)).toBeInTheDocument()
        expect(screen.getByText('alex@acme.io')).toBeInTheDocument()
        expect(screen.getByRole('button', { name: /^edit$/i })).toBeInTheDocument()
        expect(screen.getByLabelText(/new password/i)).toBeInTheDocument()
    })

    it('opens directly on step 2 when Clerk already has a pending needs_first_factor reset attempt and lets Edit return cleanly to step 1', () => {
        const signInState = {
            status: 'needs_first_factor',
            identifier: 'alex@acme.io',
            create: vi.fn(),
            attemptFirstFactor: vi.fn(),
        }
        useSignInMock.mockReturnValue({
            isLoaded: true,
            signIn: signInState,
            setActive: vi.fn(),
        })

        const { rerender } = render(<ResetPasswordPage />)

        expect(screen.getByText(/step 2 of 2/i)).toBeInTheDocument()
        expect(screen.getByText(/code sent to/i)).toBeInTheDocument()
        expect(screen.getByText('alex@acme.io')).toBeInTheDocument()
        expect(screen.getByLabelText(/verification code/i)).toBeInTheDocument()
        expect(screen.getByLabelText(/new password/i)).toBeInTheDocument()
        expect(screen.queryByLabelText(/email address/i)).toBeNull()
        expect(screen.getByRole('link', { name: /back to sign in/i })).toHaveAttribute('href', '/sign-in')
        expect(screen.getByRole('button', { name: /resend code/i })).toBeInTheDocument()

        // Click Edit to return to step 1 with email preserved
        fireEvent.click(screen.getByRole('button', { name: /^edit$/i }))
        expect(screen.getByText(/step 1 of 2/i)).toBeInTheDocument()
        expect(screen.getByLabelText(/email address/i)).toHaveValue('alex@acme.io')
        expect(screen.queryByLabelText(/verification code/i)).toBeNull()

        // Re-render with a fresh signIn object still in needs_first_factor; step 1 must persist
        useSignInMock.mockReturnValue({
            isLoaded: true,
            signIn: { ...signInState },
            setActive: vi.fn(),
        })
        rerender(<ResetPasswordPage />)
        expect(screen.getByLabelText(/email address/i)).toBeInTheDocument()
        expect(screen.queryByLabelText(/verification code/i)).toBeNull()
    })

    it('toggles password visibility, supports resend with cooldown, and completes password reset', async () => {
        vi.useFakeTimers({ shouldAdvanceTime: true })
        const createMock = vi.fn().mockResolvedValue({ status: 'needs_first_factor' })
        const attemptFirstFactorMock = vi.fn().mockResolvedValue({
            status: 'complete',
            createdSessionId: 'sess_123',
        })
        const setActiveMock = vi.fn().mockResolvedValue(undefined)

        useSignInMock.mockReturnValue({
            isLoaded: true,
            signIn: {
                status: 'needs_first_factor',
                identifier: 'alex@acme.io',
                create: createMock,
                attemptFirstFactor: attemptFirstFactorMock,
            },
            setActive: setActiveMock,
        })

        render(<ResetPasswordPage />)

        // Toggle password visibility
        const passwordInput = screen.getByLabelText(/new password/i)
        expect(passwordInput).toHaveAttribute('type', 'password')
        fireEvent.click(screen.getByRole('button', { name: /show password/i }))
        expect(passwordInput).toHaveAttribute('type', 'text')
        fireEvent.click(screen.getByRole('button', { name: /hide password/i }))
        expect(passwordInput).toHaveAttribute('type', 'password')

        // Resend code triggers signIn.create and starts cooldown
        const resendBtn = screen.getByRole('button', { name: /resend code/i })
        fireEvent.click(resendBtn)
        await waitFor(() => {
            expect(createMock).toHaveBeenCalledWith({
                strategy: 'reset_password_email_code',
                identifier: 'alex@acme.io',
            })
        })
        expect(screen.getByRole('button', { name: /resend code \(\d+s\)/i })).toBeDisabled()

        // Advance past 30s cooldown
        await act(async () => {
            vi.advanceTimersByTime(30_000)
        })
        expect(screen.getByRole('button', { name: /^resend code$/i })).toBeEnabled()

        // Submit code and new password
        fireEvent.change(screen.getByLabelText(/verification code/i), { target: { value: '123456' } })
        fireEvent.change(passwordInput, { target: { value: 'NewStrongPass123!' } })
        fireEvent.click(screen.getByRole('button', { name: /reset password/i }))

        await waitFor(() => {
            expect(attemptFirstFactorMock).toHaveBeenCalledWith({
                strategy: 'reset_password_email_code',
                code: '123456',
                password: 'NewStrongPass123!',
            })
            expect(setActiveMock).toHaveBeenCalledWith({ session: 'sess_123' })
            expect(routerPushMock).toHaveBeenCalledWith('/')
        })
    })

    it('disables submit buttons when Clerk is not yet loaded', () => {
        useSignInMock.mockReturnValue({
            isLoaded: false,
            signIn: undefined,
            setActive: undefined,
        })

        render(<ResetPasswordPage />)

        expect(screen.getByRole('button', { name: /send reset code/i })).toBeDisabled()
    })

    it('disables step 2 submit button when !isLoaded', () => {
        useSignInMock.mockReturnValue({
            isLoaded: false,
            signIn: { status: 'needs_first_factor', identifier: 'alex@acme.io' },
            setActive: undefined,
        })

        render(<ResetPasswordPage />)

        expect(screen.getByRole('button', { name: /reset password/i })).toBeDisabled()
    })

    it('shows the submitted email on step 2 and returns to an editable step 1 on Edit without snapping back', async () => {
        const createMock = vi.fn().mockResolvedValue({ status: 'needs_first_factor' })
        const signInValue = {
            status: 'needs_first_factor',
            identifier: 'typo@acme.io',
            create: createMock,
            attemptFirstFactor: vi.fn().mockRejectedValue({
                errors: [{ longMessage: 'Invalid verification code.' }],
            }),
        }
        useSignInMock.mockImplementation(() => ({
            isLoaded: true,
            signIn: { ...signInValue },
            setActive: vi.fn(),
        }))

        const { rerender } = render(<ResetPasswordPage />)

        expect(screen.getByText('typo@acme.io')).toBeInTheDocument()
        expect(screen.getByText(/code sent to/i)).toBeInTheDocument()

        // Populate code and trigger resend cooldown + error on step 2
        fireEvent.change(screen.getByLabelText(/verification code/i), { target: { value: '000000' } })
        fireEvent.click(screen.getByRole('button', { name: /resend code/i }))
        await waitFor(() => {
            expect(screen.getByRole('button', { name: /resend code \(\d+s\)/i })).toBeDisabled()
        })

        fireEvent.click(screen.getByRole('button', { name: /^edit$/i }))

        // Back on step 1 with editable email preserved and notice/cooldown cleared
        const emailInput = screen.getByLabelText(/email address/i) as HTMLInputElement
        expect(emailInput.value).toBe('typo@acme.io')
        expect(screen.queryByLabelText(/verification code/i)).toBeNull()
        expect(screen.queryByText(/new verification code/i)).toBeNull()

        // Re-render while Clerk still reports needs_first_factor: must stay on step 1
        rerender(<ResetPasswordPage />)
        expect(screen.getByLabelText(/email address/i)).toBeInTheDocument()
        expect(screen.queryByLabelText(/verification code/i)).toBeNull()

        // Edit email and submit again
        fireEvent.change(emailInput, { target: { value: 'ada@automatos.ai' } })
        fireEvent.click(screen.getByRole('button', { name: /send reset code/i }))

        await waitFor(() => {
            expect(createMock).toHaveBeenLastCalledWith({
                strategy: 'reset_password_email_code',
                identifier: 'ada@automatos.ai',
            })
        })
        expect(await screen.findByText('ada@automatos.ai')).toBeInTheDocument()
        expect((screen.getByLabelText(/verification code/i) as HTMLInputElement).value).toBe('')
    })
})
