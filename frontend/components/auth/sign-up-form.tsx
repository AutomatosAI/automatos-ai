'use client'

import { useState } from 'react'
import { useClerk, useSignUp } from '@clerk/nextjs'
import { useRouter, useSearchParams } from 'next/navigation'
import {
    buildSsoCallbackUrl,
    extractClerkErrorCode,
    extractClerkErrorMessage,
    sanitizeRedirectUrl,
} from '@/lib/auth-redirect'
import {
    SignUpCard,
    useResendCooldown,
    type OAuthSignUpStrategy,
} from './sign-up-parts'

const WAITLIST_RESTRICTED_CODE = 'sign_up_restricted_waitlist'
const WAITLIST_JOIN_FAILED = 'Could not add you to the waitlist. Please try again.'
const RESEND_CONFIRMATION = 'A new verification code has been sent to your email.'

export function SignUpForm() {
    const { isLoaded, signUp, setActive } = useSignUp()
    const clerk = useClerk()
    const router = useRouter()
    const searchParams = useSearchParams()
    const redirectTarget = sanitizeRedirectUrl(searchParams?.get('redirect_url'))

    const [email, setEmail] = useState('')
    const [password, setPassword] = useState('')
    const [pendingVerification, setPendingVerification] = useState(false)
    const [onWaitlist, setOnWaitlist] = useState(false)
    const [code, setCode] = useState('')
    const [error, setError] = useState<string | null>(null)
    const [isLoading, setIsLoading] = useState(false)
    const [oauthLoading, setOauthLoading] = useState<OAuthSignUpStrategy | null>(null)
    const [isResending, setIsResending] = useState(false)
    const [resendMessage, setResendMessage] = useState<string | null>(null)
    const { cooldown: resendCooldown, startCooldown, resetCooldown } = useResendCooldown()

    const isBusy = isLoading || oauthLoading !== null

    const signUpWith = async (strategy: OAuthSignUpStrategy) => {
        if (!isLoaded || isBusy) return
        setOauthLoading(strategy)
        setError(null)
        try {
            await signUp.authenticateWithRedirect({
                strategy,
                redirectUrl: buildSsoCallbackUrl(redirectTarget),
                redirectUrlComplete: redirectTarget,
            })
        } catch (err: unknown) {
            const msg = extractClerkErrorMessage(err)
            console.error('OAuth Sign Up Error:', msg || err)
            setError(msg || 'Failed to start sign up. Please try again.')
            setOauthLoading(null)
        }
    }

    const joinWaitlist = async () => {
        try {
            await clerk.joinWaitlist({ emailAddress: email })
            setOnWaitlist(true)
        } catch (err: unknown) {
            const msg = extractClerkErrorMessage(err)
            console.error('Waitlist Error:', msg || err)
            setError(msg || WAITLIST_JOIN_FAILED)
        }
    }

    const handleSubmit = async (e: React.FormEvent) => {
        e.preventDefault()
        if (!isLoaded || isBusy) return
        setIsLoading(true)
        setError(null)
        try {
            await signUp.create({ emailAddress: email, password })
            await signUp.prepareEmailAddressVerification({ strategy: 'email_code' })
            setPendingVerification(true)
        } catch (err: unknown) {
            if (extractClerkErrorCode(err) === WAITLIST_RESTRICTED_CODE) {
                await joinWaitlist()
                return
            }
            const msg = extractClerkErrorMessage(err)
            console.error('Sign Up Error:', msg)
            setError(msg || 'Failed to create account. Please try again.')
        } finally {
            setIsLoading(false)
        }
    }

    const handleVerify = async (e: React.FormEvent) => {
        e.preventDefault()
        if (!isLoaded) return
        setIsLoading(true)
        setError(null)
        try {
            const completeSignUp = await signUp.attemptEmailAddressVerification({ code })
            if (completeSignUp.status === 'complete') {
                await setActive({ session: completeSignUp.createdSessionId })
                router.push(redirectTarget)
            } else {
                console.error('Verification failed', JSON.stringify(completeSignUp, null, 2))
                setError('Verification failed. Use the code sent to your email.')
            }
        } catch (err: unknown) {
            const msg = extractClerkErrorMessage(err)
            console.error('Verification Error:', msg)
            setError(msg || 'Failed to verify. Please try again.')
        } finally {
            setIsLoading(false)
        }
    }

    const handleResendCode = async () => {
        if (!isLoaded || isLoading || isResending || resendCooldown > 0) return
        setIsResending(true)
        setError(null)
        setResendMessage(null)
        try {
            await signUp.prepareEmailAddressVerification({ strategy: 'email_code' })
            setResendMessage(RESEND_CONFIRMATION)
            startCooldown()
        } catch (err: unknown) {
            const msg = extractClerkErrorMessage(err)
            console.error('Resend Verification Error:', msg || err)
            setError(msg || 'Failed to resend verification code. Please try again.')
        } finally {
            setIsResending(false)
        }
    }

    const handleChangeEmail = () => {
        setPendingVerification(false)
        setCode('')
        setError(null)
        setResendMessage(null)
        resetCooldown()
    }

    return (
        <SignUpCard
            email={email}
            password={password}
            code={code}
            error={error}
            onWaitlist={onWaitlist}
            pendingVerification={pendingVerification}
            isLoaded={isLoaded}
            isLoading={isLoading}
            isBusy={isBusy}
            oauthLoading={oauthLoading}
            isResending={isResending}
            resendCooldown={resendCooldown}
            resendMessage={resendMessage}
            onEmailChange={setEmail}
            onPasswordChange={setPassword}
            onCodeChange={setCode}
            onOAuthSelect={signUpWith}
            onSubmit={handleSubmit}
            onVerify={handleVerify}
            onResend={handleResendCode}
            onChangeEmail={handleChangeEmail}
        />
    )
}
