'use client'

import { useState } from 'react'
import { useClerk, useSignUp } from '@clerk/nextjs'
import { useRouter, useSearchParams } from 'next/navigation'
import { motion, AnimatePresence } from 'framer-motion'
import { AlertCircle } from 'lucide-react'
import { Card, CardContent, CardHeader, CardFooter } from '@/components/ui/card'
import { Alert, AlertDescription } from '@/components/ui/alert'
import Link from 'next/link'
import {
    buildSsoCallbackUrl,
    extractClerkErrorCode,
    extractClerkErrorMessage,
    sanitizeRedirectUrl,
} from '@/lib/auth-redirect'
import {
    LegalLinks,
    OAuthSignUpButtons,
    SignUpEmailForm,
    SignUpHeading,
    VerifyEmailForm,
    WaitlistJoined,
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
        <motion.div
            initial={{ opacity: 0, scale: 0.95 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.3 }}
            className="w-full max-w-md"
        >
            <Card className="overflow-hidden border-border bg-card">
                <CardHeader className="space-y-1 text-center pb-8 pt-8">
                    <SignUpHeading email={email} onWaitlist={onWaitlist} pendingVerification={pendingVerification} />
                </CardHeader>
                <CardContent className="space-y-6">
                    {error && (
                        <Alert variant="destructive" className="bg-destructive/10 border-destructive/20 text-destructive">
                            <AlertCircle className="h-4 w-4" />
                            <AlertDescription>{error}</AlertDescription>
                        </Alert>
                    )}
                    <AnimatePresence mode="wait">
                        {onWaitlist ? (
                            <motion.div key="waitlist-success" initial={{ opacity: 0, scale: 0.95 }} animate={{ opacity: 1, scale: 1 }} className="text-center py-6 space-y-4">
                                <WaitlistJoined />
                            </motion.div>
                        ) : !pendingVerification ? (
                            <motion.div key="signup-form" initial={{ opacity: 0, x: -20 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0, x: -20 }} className="space-y-6">
                                <OAuthSignUpButtons onSelect={signUpWith} disabled={!isLoaded || isBusy} loadingStrategy={oauthLoading} />
                                <SignUpEmailForm email={email} password={password} isLoading={isLoading} disabled={!isLoaded || isBusy}
                                    onEmailChange={setEmail} onPasswordChange={setPassword} onSubmit={handleSubmit} />
                            </motion.div>
                        ) : (
                            <motion.div key="verification-form" initial={{ opacity: 0, x: 20 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0, x: 20 }} className="space-y-6">
                                <VerifyEmailForm code={code} isLoading={isLoading} isResending={isResending}
                                    resendCooldown={resendCooldown} resendMessage={resendMessage}
                                    onCodeChange={setCode} onSubmit={handleVerify} onResend={handleResendCode} onChangeEmail={handleChangeEmail} />
                            </motion.div>
                        )}
                    </AnimatePresence>
                </CardContent>
                <CardFooter className="flex flex-col items-center gap-3 border-t border-border/30 pt-6">
                    <p className="text-sm text-muted-foreground">
                        Already have an account?{' '}
                        <Link href="/sign-in" className="text-primary hover:text-primary/90 font-medium hover:underline transition-all">
                            Sign in
                        </Link>
                    </p>
                    <LegalLinks />
                </CardFooter>
            </Card>
        </motion.div>
    )
}
