'use client'

/**
 * The sign-up card's pieces, split out of sign-up-form.tsx so the form stays inside the
 * 150-line component limit (AGENTS.md, Code shape). Markup and copy are unchanged; the form
 * keeps the state, the Clerk calls and the step transitions.
 */
import { useEffect, useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Eye, EyeOff, Lock, Mail, ArrowRight, ArrowLeft, Loader2, CheckCircle2, RefreshCw, AlertCircle } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Card, CardContent, CardHeader, CardFooter, CardTitle, CardDescription } from '@/components/ui/card'
import { Alert, AlertDescription } from '@/components/ui/alert'
import Link from 'next/link'
import Image from 'next/image'
import { PRIVACY_POLICY_URL, TERMS_URL } from '@/lib/legal-links'

export type OAuthSignUpStrategy = 'oauth_google' | 'oauth_github'
export const RESEND_COOLDOWN_SECONDS = 30

/** Countdown timer hook for verification code resend throttling. */
export function useResendCooldown(durationSeconds = RESEND_COOLDOWN_SECONDS) {
    const [cooldown, setCooldown] = useState(0)
    const isActive = cooldown > 0

    useEffect(() => {
        if (!isActive) return
        const id = setInterval(() => {
            setCooldown((prev) => (prev <= 1 ? 0 : prev - 1))
        }, 1000)
        return () => clearInterval(id)
    }, [isActive])

    return {
        cooldown,
        startCooldown: () => setCooldown(durationSeconds),
        resetCooldown: () => setCooldown(0),
    }
}

interface SignUpHeadingProps {
    email: string
    onWaitlist: boolean
    pendingVerification: boolean
}

/** Logo, title and line for the step the visitor is on: sign up, verify, or on the waitlist. */
export function SignUpHeading({ email, onWaitlist, pendingVerification }: SignUpHeadingProps) {
    return (
        <>
            <motion.div
                initial={{ y: -20, opacity: 0 }}
                animate={{ y: 0, opacity: 1 }}
                transition={{ delay: 0.1 }}
                className="flex justify-center mb-4"
            >
                {/* Brand Logo */}
                <Image
                    src="/brand/automatos-mark.png"
                    alt="Automatos AI"
                    width={48}
                    height={48}
                    className="rounded-md"
                />
            </motion.div>
            <CardTitle className="text-2xl font-bold text-foreground">
                {onWaitlist ? "You're on the list" : pendingVerification ? 'Verify Email' : 'Create your account'}
            </CardTitle>
            <CardDescription className="text-muted-foreground">
                {onWaitlist
                    ? "We'll notify you at " + email + " when your spot is ready"
                    : pendingVerification
                        ? 'We sent a verification code to ' + email
                        : 'Sign up to get started with Automatos AI'}
            </CardDescription>
        </>
    )
}

/** Shown once the email is on Clerk's waitlist. */
export function WaitlistJoined() {
    return (
        <>
            <div className="w-16 h-16 rounded-full bg-primary/20 flex items-center justify-center mx-auto">
                <CheckCircle2 className="w-8 h-8 text-primary" />
            </div>
            <p className="text-sm text-muted-foreground">
                We're onboarding users in waves. You'll receive an invite email when it's your turn.
            </p>
            <Link href="/sign-in">
                <Button variant="outline" className="mt-2 border-border/40 hover:bg-secondary/40">
                    Already have an invite? Sign in
                </Button>
            </Link>
        </>
    )
}

const LEGAL_LINK_CLASS = 'hover:text-foreground hover:underline transition-colors'

/** Privacy and Terms on the company site, under every step of the card. */
export function LegalLinks() {
    return (
        <p className="text-xs text-muted-foreground">
            <a href={PRIVACY_POLICY_URL} target="_blank" rel="noopener noreferrer" className={LEGAL_LINK_CLASS}>Privacy</a>
            {' · '}
            <a href={TERMS_URL} target="_blank" rel="noopener noreferrer" className={LEGAL_LINK_CLASS}>Terms</a>
        </p>
    )
}

interface OAuthSignUpButtonsProps {
    onSelect: (strategy: OAuthSignUpStrategy) => void
    disabled?: boolean
    loadingStrategy?: OAuthSignUpStrategy | null
}

/** GitHub and Google sign-up buttons, then the "Or register with" divider. */
export function OAuthSignUpButtons({ onSelect, disabled = false, loadingStrategy = null }: OAuthSignUpButtonsProps) {
    return (
        <>
            <div className="grid grid-cols-2 gap-4">
                <Button
                    variant="outline"
                    className="bg-secondary/20 border-border/40 hover:bg-secondary/40 hover:text-foreground transition-all duration-220"
                    onClick={() => onSelect('oauth_github')}
                    disabled={disabled}
                    type="button"
                >
                    {loadingStrategy === 'oauth_github' ? (
                        <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                    ) : (
                        <svg aria-hidden="true" className="mr-2 h-4 w-4" viewBox="0 0 24 24">
                            <path
                                d="M12 .297c-6.63 0-12 5.373-12 12 0 5.303 3.438 9.8 8.205 11.385.6.113.82-.258.82-.577 0-.285-.01-1.04-.015-2.04-3.338.724-4.042-1.61-4.042-1.61C4.422 18.07 3.633 17.7 3.633 17.7c-1.087-.744.084-.729.084-.729 1.205.084 1.838 1.236 1.838 1.236 1.07 1.835 2.809 1.305 3.495.998.108-.776.417-1.305.76-1.605-2.665-.3-5.466-1.332-5.466-5.93 0-1.31.465-2.38 1.235-3.22-.135-.303-.54-1.523.105-3.176 0 0 1.005-.322 3.3 1.23.96-.267 1.98-.399 3-.405 1.02.006 2.04.138 3 .405 2.28-1.552 3.285-1.23 3.285-1.23.645 1.653.24 2.873.12 3.176.765.84 1.23 1.91 1.23 3.22 0 4.61-2.805 5.625-5.475 5.92.42.36.81 1.096.81 2.22 0 1.606-.015 2.896-.015 3.286 0 .315.21.69.825.57C20.565 22.092 24 17.592 24 12.297c0-6.627-5.373-12-12-12"
                                fill="currentColor"
                            />
                        </svg>
                    )}
                    GitHub
                </Button>
                <Button
                    variant="outline"
                    className="bg-secondary/20 border-border/40 hover:bg-secondary/40 hover:text-foreground transition-all duration-220"
                    onClick={() => onSelect('oauth_google')}
                    disabled={disabled}
                    type="button"
                >
                    {loadingStrategy === 'oauth_google' ? (
                        <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                    ) : (
                        <svg aria-hidden="true" className="mr-2 h-4 w-4" viewBox="0 0 24 24">
                            <path
                                d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z"
                                fill="#4285F4"
                            />
                            <path
                                d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z"
                                fill="#34A853"
                            />
                            <path
                                d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.07H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.93l2.85-2.22.81-.62z"
                                fill="#FBBC05"
                            />
                            <path
                                d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.07l3.66 2.84c.87-2.6 3.3-4.53 6.16-4.53z"
                                fill="#EA4335"
                            />
                        </svg>
                    )}
                    Google
                </Button>
            </div>

            <div className="relative">
                <div className="absolute inset-0 flex items-center">
                    <span className="w-full border-t border-border/30" />
                </div>
                <div className="relative flex justify-center text-xs uppercase">
                    <span className="bg-card px-2 text-muted-foreground">
                        Or register with
                    </span>
                </div>
            </div>
        </>
    )
}

interface SignUpEmailFormProps {
    email: string
    password: string
    isLoading: boolean
    disabled?: boolean
    onEmailChange: (value: string) => void
    onPasswordChange: (value: string) => void
    onSubmit: (e: React.FormEvent) => void
}

/** Email and password, submitted to Clerk's sign-up (or, in waitlist mode, to its waitlist). */
export function SignUpEmailForm({
    email,
    password,
    isLoading,
    disabled = false,
    onEmailChange,
    onPasswordChange,
    onSubmit,
}: SignUpEmailFormProps) {
    const [showPassword, setShowPassword] = useState(false)
    const isDisabled = isLoading || disabled

    return (
        <form onSubmit={onSubmit} className="space-y-4">
            <div className="space-y-2">
                <Label htmlFor="email" className="text-foreground">Email</Label>
                <div className="relative group">
                    <Mail className="absolute left-3 top-2.5 h-4 w-4 text-muted-foreground group-focus-within:text-primary transition-colors" />
                    <Input
                        id="email"
                        type="email"
                        placeholder="name@example.com"
                        value={email}
                        onChange={(e) => onEmailChange(e.target.value)}
                        className="pl-9 bg-secondary/20 border-border/40 focus:border-primary/50 focus:bg-secondary/30 transition-all"
                        disabled={isDisabled}
                        required
                    />
                </div>
            </div>
            <div className="space-y-2">
                <Label htmlFor="password" className="text-foreground">Password</Label>
                <div className="relative group">
                    <Lock className="absolute left-3 top-2.5 h-4 w-4 text-muted-foreground group-focus-within:text-primary transition-colors" />
                    <Input
                        id="password"
                        type={showPassword ? 'text' : 'password'}
                        value={password}
                        onChange={(e) => onPasswordChange(e.target.value)}
                        className="pl-9 pr-9 bg-secondary/20 border-border/40 focus:border-primary/50 focus:bg-secondary/30 transition-all"
                        disabled={isDisabled}
                        required
                        minLength={8}
                    />
                    <button
                        type="button"
                        onClick={() => setShowPassword(!showPassword)}
                        aria-label={showPassword ? 'Hide password' : 'Show password'}
                        aria-pressed={showPassword}
                        disabled={isDisabled}
                        className="absolute right-3 top-2.5 text-muted-foreground hover:text-foreground transition-colors disabled:opacity-50"
                    >
                        {showPassword ? (
                            <EyeOff className="h-4 w-4" />
                        ) : (
                            <Eye className="h-4 w-4" />
                        )}
                    </button>
                </div>
            </div>

            <Button
                type="submit"
                className="w-full font-medium"
                disabled={isDisabled}
            >
                {isLoading ? (
                    <>
                        <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                        Creating account...
                    </>
                ) : (
                    <>
                        Create account
                        <ArrowRight className="ml-2 h-4 w-4" />
                    </>
                )}
            </Button>
        </form>
    )
}

interface VerifyEmailFormProps {
    code: string
    isLoading: boolean
    isResending?: boolean
    resendCooldown?: number
    resendMessage?: string | null
    onCodeChange: (value: string) => void
    onSubmit: (e: React.FormEvent) => void
    onResend: () => void
    onChangeEmail: () => void
}

/** The six-digit code Clerk emailed, for a sign-up that is not on the waitlist. */
export function VerifyEmailForm({
    code,
    isLoading,
    isResending = false,
    resendCooldown = 0,
    resendMessage = null,
    onCodeChange,
    onSubmit,
    onResend,
    onChangeEmail,
}: VerifyEmailFormProps) {
    const resendDisabled = isLoading || isResending || resendCooldown > 0
    const resendLabel = isResending
        ? 'Sending...'
        : resendCooldown > 0
            ? `Resend code (${resendCooldown}s)`
            : 'Resend code'

    return (
        <form onSubmit={onSubmit} className="space-y-6">
            <div className="space-y-2 text-center">
                <Label htmlFor="code" className="sr-only">Verification Code</Label>
                <Input
                    id="code"
                    type="text"
                    inputMode="numeric"
                    pattern="[0-9]*"
                    value={code}
                    onChange={(e) => onCodeChange(e.target.value.replace(/\D/g, '').slice(0, 6))}
                    maxLength={6}
                    className="w-full text-center text-2xl tracking-[0.4em] font-mono h-14 bg-secondary/20 border-border/40 rounded-xl focus:ring-2 ring-primary/50 transition-all placeholder:tracking-normal"
                    placeholder="000000"
                    autoComplete="one-time-code"
                />
                <p className="text-xs text-muted-foreground pt-1">
                    Enter the 6-digit code sent to your email
                </p>
                {resendMessage && (
                    <p role="status" className="text-xs text-primary font-medium pt-1">
                        {resendMessage}
                    </p>
                )}
            </div>

            <Button
                type="submit"
                className="w-full font-medium"
                disabled={isLoading || code.length < 6}
            >
                {isLoading ? (
                    <>
                        <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                        Verifying...
                    </>
                ) : (
                    <>
                        Verify Email
                        <CheckCircle2 className="ml-2 h-4 w-4" />
                    </>
                )}
            </Button>

            <div className="flex items-center justify-between gap-2 pt-1">
                <button
                    type="button"
                    onClick={onResend}
                    disabled={resendDisabled}
                    className="inline-flex items-center gap-1.5 text-sm font-medium text-foreground hover:text-primary transition-colors disabled:text-muted-foreground disabled:opacity-60 disabled:cursor-not-allowed"
                >
                    <RefreshCw className={`h-4 w-4 ${isResending ? 'animate-spin' : ''}`} />
                    <span>{resendLabel}</span>
                </button>
                <button
                    type="button"
                    onClick={onChangeEmail}
                    disabled={isLoading}
                    className="inline-flex items-center gap-1.5 text-sm font-medium text-foreground hover:text-primary transition-colors disabled:opacity-50"
                >
                    <ArrowLeft className="h-4 w-4" />
                    <span>Change email</span>
                </button>
            </div>
        </form>
    )
}

export interface SignUpCardProps {
    email: string
    password: string
    code: string
    error: string | null
    onWaitlist: boolean
    pendingVerification: boolean
    isLoaded: boolean
    isLoading: boolean
    isBusy: boolean
    oauthLoading: OAuthSignUpStrategy | null
    isResending: boolean
    resendCooldown: number
    resendMessage: string | null
    onEmailChange: (value: string) => void
    onPasswordChange: (value: string) => void
    onCodeChange: (value: string) => void
    onOAuthSelect: (strategy: OAuthSignUpStrategy) => void
    onSubmit: (e: React.FormEvent) => void
    onVerify: (e: React.FormEvent) => void
    onResend: () => void
    onChangeEmail: () => void
}

/** Card layout and animated step switcher for the sign-up flow. */
export function SignUpCard({
    email,
    password,
    code,
    error,
    onWaitlist,
    pendingVerification,
    isLoaded,
    isLoading,
    isBusy,
    oauthLoading,
    isResending,
    resendCooldown,
    resendMessage,
    onEmailChange,
    onPasswordChange,
    onCodeChange,
    onOAuthSelect,
    onSubmit,
    onVerify,
    onResend,
    onChangeEmail,
}: SignUpCardProps) {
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
                                <OAuthSignUpButtons onSelect={onOAuthSelect} disabled={!isLoaded || isBusy} loadingStrategy={oauthLoading} />
                                <SignUpEmailForm email={email} password={password} isLoading={isLoading} disabled={!isLoaded || isBusy}
                                    onEmailChange={onEmailChange} onPasswordChange={onPasswordChange} onSubmit={onSubmit} />
                            </motion.div>
                        ) : (
                            <motion.div key="verification-form" initial={{ opacity: 0, x: 20 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0, x: 20 }} className="space-y-6">
                                <VerifyEmailForm code={code} isLoading={isLoading} isResending={isResending}
                                    resendCooldown={resendCooldown} resendMessage={resendMessage}
                                    onCodeChange={onCodeChange} onSubmit={onVerify} onResend={onResend} onChangeEmail={onChangeEmail} />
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
