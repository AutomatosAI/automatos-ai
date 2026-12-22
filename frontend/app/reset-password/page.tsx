'use client'

import { useEffect, useRef, useState } from 'react'
import { useSignIn } from '@clerk/nextjs'
import { useRouter, redirect } from 'next/navigation'
import Link from 'next/link'
import { isRouteAvailableInEdition } from '@/lib/auth-edition'
import { motion } from 'framer-motion'
import {
    ArrowLeft,
    ArrowRight,
    Loader2,
    AlertCircle,
    Lock,
    KeyRound,
    Mail,
    Eye,
    EyeOff,
    CheckCircle2,
} from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card'
import { Alert, AlertDescription } from '@/components/ui/alert'
import Image from 'next/image'

const RESEND_COOLDOWN_SECONDS = 30

type ResetStep = 'request' | 'reset'

function extractClerkError(err: unknown, fallback: string): string {
    const clerkErr = err as { errors?: Array<{ longMessage?: string; message?: string }> }
    return clerkErr?.errors?.[0]?.longMessage || clerkErr?.errors?.[0]?.message || fallback
}

interface RequestCodeFormProps {
    email: string
    onEmailChange: (value: string) => void
    onSubmit: (e: React.FormEvent) => void
    disabled: boolean
    isLoading: boolean
}

function RequestCodeForm({ email, onEmailChange, onSubmit, disabled, isLoading }: RequestCodeFormProps) {
    return (
        <form onSubmit={onSubmit} className="space-y-4">
            <div className="space-y-2">
                <Label htmlFor="email" className="text-foreground">Email Address</Label>
                <div className="relative group">
                    <Mail className="absolute left-3 top-2.5 h-4 w-4 text-muted-foreground group-focus-within:text-primary transition-colors" />
                    <Input
                        id="email"
                        type="email"
                        autoComplete="email"
                        placeholder="name@example.com"
                        value={email}
                        onChange={(e) => onEmailChange(e.target.value)}
                        className="pl-9"
                        required
                    />
                </div>
            </div>

            <Button type="submit" className="w-full font-medium" disabled={disabled}>
                {isLoading ? (
                    <>
                        <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                        Sending code...
                    </>
                ) : (
                    <>
                        Send Reset Code
                        <ArrowRight className="ml-2 h-4 w-4" />
                    </>
                )}
            </Button>
        </form>
    )
}

interface ResetPasswordFormProps {
    email: string
    code: string
    newPassword: string
    showPassword: boolean
    onCodeChange: (value: string) => void
    onPasswordChange: (value: string) => void
    onTogglePassword: () => void
    onChangeEmail: () => void
    onSubmit: (e: React.FormEvent) => void
    onResend: () => void
    disabled: boolean
    isLoading: boolean
    isResending: boolean
    resendCooldown: number
}

function ResetPasswordForm({
    email,
    code,
    newPassword,
    showPassword,
    onCodeChange,
    onPasswordChange,
    onTogglePassword,
    onChangeEmail,
    onSubmit,
    onResend,
    disabled,
    isLoading,
    isResending,
    resendCooldown,
}: ResetPasswordFormProps) {
    const resendDisabled = disabled || isResending || resendCooldown > 0
    return (
        <form onSubmit={onSubmit} className="space-y-4">
            <div className="flex items-center justify-between gap-2 pb-3 border-b border-border/60">
                <span className="text-xs text-muted-foreground truncate">
                    {email ? (
                        <>
                            Sent to <span className="font-medium text-foreground">{email}</span>
                        </>
                    ) : (
                        'Verification code sent'
                    )}
                </span>
                <button
                    type="button"
                    onClick={onChangeEmail}
                    disabled={disabled || isResending}
                    className="text-xs font-medium text-muted-foreground hover:text-foreground underline underline-offset-4 transition-colors shrink-0 disabled:opacity-50 disabled:cursor-not-allowed"
                >
                    Change email
                </button>
            </div>
            <div className="space-y-2">
                <Label htmlFor="code" className="text-foreground">Verification Code</Label>
                <div className="relative group">
                    <KeyRound className="absolute left-3 top-2.5 h-4 w-4 text-muted-foreground group-focus-within:text-primary transition-colors" />
                    <Input
                        id="code"
                        type="text"
                        autoComplete="one-time-code"
                        placeholder="Enter code from email"
                        value={code}
                        onChange={(e) => onCodeChange(e.target.value)}
                        className="pl-9"
                        required
                    />
                </div>
            </div>
            <div className="space-y-2">
                <Label htmlFor="new-password" className="text-foreground">New Password</Label>
                <div className="relative group">
                    <Lock className="absolute left-3 top-2.5 h-4 w-4 text-muted-foreground group-focus-within:text-primary transition-colors" />
                    <Input
                        id="new-password"
                        type={showPassword ? 'text' : 'password'}
                        autoComplete="new-password"
                        placeholder="Enter new password"
                        value={newPassword}
                        onChange={(e) => onPasswordChange(e.target.value)}
                        className="pl-9 pr-10"
                        required
                        minLength={8}
                    />
                    <button
                        type="button"
                        onClick={onTogglePassword}
                        aria-label={showPassword ? 'Hide password' : 'Show password'}
                        className="absolute right-3 top-2.5 text-muted-foreground hover:text-foreground transition-colors"
                    >
                        {showPassword ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                    </button>
                </div>
            </div>

            <Button type="submit" className="w-full font-medium" disabled={disabled}>
                {isLoading ? (
                    <>
                        <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                        Resetting...
                    </>
                ) : (
                    <>
                        Reset Password
                        <ArrowRight className="ml-2 h-4 w-4" />
                    </>
                )}
            </Button>

            <div className="flex justify-center">
                <button
                    type="button"
                    onClick={onResend}
                    disabled={resendDisabled}
                    className="text-sm text-primary hover:underline disabled:text-muted-foreground disabled:no-underline disabled:cursor-not-allowed transition-colors"
                >
                    {isResending
                        ? 'Sending code...'
                        : resendCooldown > 0
                            ? `Resend code (${resendCooldown}s)`
                            : 'Resend code'}
                </button>
            </div>
        </form>
    )
}

interface ResetPasswordCardProps {
    step: ResetStep
    error: string | null
    notice: string | null
    children: React.ReactNode
}

function ResetPasswordCard({ step, error, notice, children }: ResetPasswordCardProps) {
    return (
        <div className="min-h-screen flex items-center justify-center p-4 bg-background">
            <motion.div
                initial={{ opacity: 0, scale: 0.95 }}
                animate={{ opacity: 1, scale: 1 }}
                transition={{ duration: 0.3 }}
                className="w-full max-w-md"
            >
                <Card className="overflow-hidden border-border bg-card">
                    <CardHeader className="space-y-1 text-center pb-6 pt-8">
                        <motion.div
                            initial={{ y: -20, opacity: 0 }}
                            animate={{ y: 0, opacity: 1 }}
                            transition={{ delay: 0.1 }}
                            className="flex justify-center mb-4"
                        >
                            <Image
                                src="/brand/automatos-mark.png"
                                alt="Automatos AI"
                                width={48}
                                height={48}
                                className="rounded-md"
                            />
                        </motion.div>
                        <CardTitle className="text-2xl font-bold text-foreground">
                            Reset Password
                        </CardTitle>
                        <CardDescription className="text-muted-foreground">
                            {step === 'request'
                                ? 'Enter your email address and we will send you a verification code.'
                                : 'Check your email for a verification code.'}
                        </CardDescription>
                    </CardHeader>
                    <CardContent className="space-y-6">
                        {error && (
                            <Alert variant="destructive" className="bg-destructive/10 border-destructive/30 text-destructive">
                                <AlertCircle className="h-4 w-4" />
                                <AlertDescription>{error}</AlertDescription>
                            </Alert>
                        )}
                        {notice && !error && (
                            <Alert className="bg-primary/5 border-primary/20 text-foreground">
                                <CheckCircle2 className="h-4 w-4 text-primary" />
                                <AlertDescription>{notice}</AlertDescription>
                            </Alert>
                        )}

                        {children}

                        <div className="flex justify-center pt-1">
                            <Link
                                href="/sign-in"
                                className="inline-flex items-center gap-1.5 text-sm text-muted-foreground hover:text-foreground transition-colors"
                            >
                                <ArrowLeft className="h-4 w-4" aria-hidden="true" />
                                Back to sign in
                            </Link>
                        </div>
                    </CardContent>
                </Card>
            </motion.div>
        </div>
    )
}

export default function ResetPasswordPage() {
    // PRD-233 S7: a Clerk sign-in sub-flow — there is no login in the local
    // edition, so send visitors home before the Clerk hook runs (as sign-in does).
    if (!isRouteAvailableInEdition('/reset-password')) {
        redirect('/')
    }
    const { isLoaded, signIn, setActive } = useSignIn()
    const [step, setStep] = useState<ResetStep>(() =>
        signIn?.status === 'needs_first_factor' ? 'reset' : 'request',
    )
    const [email, setEmail] = useState(() => signIn?.identifier ?? '')
    const [code, setCode] = useState('')
    const [newPassword, setNewPassword] = useState('')
    const [showPassword, setShowPassword] = useState(false)
    const [error, setError] = useState<string | null>(null)
    const [notice, setNotice] = useState<string | null>(null)
    const [isLoading, setIsLoading] = useState(false)
    const [isResending, setIsResending] = useState(false)
    const [resendCooldown, setResendCooldown] = useState(0)
    const hasHydratedPendingResetRef = useRef(false)
    const router = useRouter()

    useEffect(() => {
        if (!isLoaded || !signIn || hasHydratedPendingResetRef.current) return
        hasHydratedPendingResetRef.current = true
        if (signIn.status === 'needs_first_factor') {
            setStep('reset')
            if (signIn.identifier) {
                setEmail((prev) => prev || signIn.identifier || '')
            }
        }
    }, [isLoaded, signIn])

    const isCoolingDown = resendCooldown > 0
    useEffect(() => {
        if (!isCoolingDown) return
        const interval = setInterval(() => {
            setResendCooldown((prev) => (prev <= 1 ? 0 : prev - 1))
        }, 1000)
        return () => clearInterval(interval)
    }, [isCoolingDown])

    const handleRequestCode = async (e: React.FormEvent) => {
        e.preventDefault()
        if (!isLoaded || !signIn) return

        setIsLoading(true)
        setError(null)
        setNotice(null)
        try {
            await signIn.create({
                strategy: 'reset_password_email_code',
                identifier: email.trim(),
            })
            setStep('reset')
            setResendCooldown(RESEND_COOLDOWN_SECONDS)
            setNotice('Verification code sent. Check your email.')
        } catch (err: unknown) {
            setError(extractClerkError(err, 'Could not send reset email. Please check your email address.'))
        } finally {
            setIsLoading(false)
        }
    }

    const handleResendCode = async () => {
        if (!isLoaded || !signIn || resendCooldown > 0 || isResending) return
        const identifier = email.trim() || signIn.identifier || ''
        if (!identifier) {
            setStep('request')
            setError(null)
            setNotice(null)
            return
        }

        setIsResending(true)
        setError(null)
        setNotice(null)
        try {
            await signIn.create({
                strategy: 'reset_password_email_code',
                identifier,
            })
            setResendCooldown(RESEND_COOLDOWN_SECONDS)
            setNotice('A new verification code has been sent to your email.')
        } catch (err: unknown) {
            setError(extractClerkError(err, 'Could not resend verification code. Please try again.'))
        } finally {
            setIsResending(false)
        }
    }

    const handleReset = async (e: React.FormEvent) => {
        e.preventDefault()
        if (!isLoaded || !signIn) return

        setIsLoading(true)
        setError(null)
        setNotice(null)
        try {
            const result = await signIn.attemptFirstFactor({
                strategy: 'reset_password_email_code',
                code,
                password: newPassword,
            })
            if (result.status === 'complete') {
                await setActive({ session: result.createdSessionId })
                router.push('/')
            } else {
                setError('Could not complete password reset. Please try again.')
            }
        } catch (err: unknown) {
            setError(extractClerkError(err, 'Password reset failed. Please check your code and try again.'))
        } finally {
            setIsLoading(false)
        }
    }

    const handleChangeEmail = () => {
        hasHydratedPendingResetRef.current = true
        setStep('request')
        setCode('')
        setError(null)
        setNotice(null)
        setResendCooldown(0)
    }

    const submitDisabled = !isLoaded || isLoading
    const displayEmail = email.trim() || signIn?.identifier || ''

    return (
        <ResetPasswordCard step={step} error={error} notice={notice}>
            {step === 'request' ? (
                <RequestCodeForm
                    email={email}
                    onEmailChange={setEmail}
                    onSubmit={handleRequestCode}
                    disabled={submitDisabled}
                    isLoading={isLoading}
                />
            ) : (
                <ResetPasswordForm
                    email={displayEmail}
                    code={code}
                    newPassword={newPassword}
                    showPassword={showPassword}
                    onCodeChange={setCode}
                    onPasswordChange={setNewPassword}
                    onTogglePassword={() => setShowPassword((prev) => !prev)}
                    onChangeEmail={handleChangeEmail}
                    onSubmit={handleReset}
                    onResend={handleResendCode}
                    disabled={submitDisabled}
                    isLoading={isLoading}
                    isResending={isResending}
                    resendCooldown={resendCooldown}
                />
            )}
        </ResetPasswordCard>
    )
}
