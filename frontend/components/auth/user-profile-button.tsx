'use client'

import Link from 'next/link'
import { useEffect, useState } from 'react'
import { UserButton } from '@clerk/nextjs'
import { useUser } from '@/lib/auth-hooks'
import { isSaaS } from '@/lib/auth-edition'
import { isEnterprise } from '@/lib/edition-name'
import { apiClient, type ProfileResponse } from '@/lib/api-client'
import { initialsFor } from '@/lib/initials'
import { settingsSectionHref } from '@/lib/settings/sections'
import { ProfileMenu } from './profile-menu'

/** Settings → Profile, at its own address (PRD-293 §4.3). */
const PROFILE_HREF = settingsSectionHref('profile')

/**
 * PRD-37: User Profile Button Component
 * 
 * Shows sign in button when logged out, user menu when logged in.
 * Drop-in component for navigation bars.
 *
 * PRD-233 S6: in the local edition there is no Clerk and no account — the slot
 * shows the operator (avatar or initials + name from GET /api/profile) and
 * links to /settings/profile, where the name Auto greets them by is set.
 */

const LOCAL_OPERATOR_FALLBACK_LABEL = 'Operator'

function LocalOperatorButton() {
    const [profile, setProfile] = useState<ProfileResponse | null>(null)

    useEffect(() => {
        let cancelled = false
        apiClient
            .getProfile()
            .then((data) => {
                if (!cancelled) setProfile(data)
            })
            .catch(() => {
                // The link still works without a name; the page itself reports errors.
            })
        return () => {
            cancelled = true
        }
    }, [])

    const label = profile?.name?.trim() || profile?.email || LOCAL_OPERATOR_FALLBACK_LABEL

    return (
        <Link
            href={PROFILE_HREF}
            aria-label={`${label}, your profile`}
            title={label}
            className="flex items-center gap-2 rounded-full pr-2 hover:bg-secondary transition-colors"
        >
            {profile?.avatar_url ? (
                <img
                    src={profile.avatar_url}
                    alt=""
                    className="w-9 h-9 rounded-full border border-primary/30 object-cover"
                />
            ) : (
                <span
                    aria-hidden="true"
                    className="flex items-center justify-center w-9 h-9 rounded-full bg-primary text-primary-foreground text-xs font-semibold"
                >
                    {initialsFor(profile?.name, profile?.email)}
                </span>
            )}
            <span className="hidden sm:inline text-sm font-medium text-foreground max-w-[10rem] truncate">{label}</span>
        </Link>
    )
}

interface UserProfileButtonProps {
    afterSignInUrl?: string
    afterSignUpUrl?: string
}

export function UserProfileButton({
    afterSignInUrl = '/chat',
    afterSignUpUrl = '/chat',
}: UserProfileButtonProps) {
    const { isSignedIn, isLoaded } = useUser()

    // PRD-277 US-502: enterprise has accounts but no Clerk — the same menu the SaaS header shows,
    // fed by lib/auth-hooks (the API's who-am-I); its Sign out ends the session at the API.
    if (isEnterprise) {
        return <ProfileMenu />
    }

    // Local edition: no Clerk, no account — the slot is the operator's profile.
    // (UserButton is a Clerk COMPONENT and would throw without ClerkProvider.)
    if (!isSaaS) {
        return <LocalOperatorButton />
    }

    if (!isLoaded) {
        // Loading skeleton
        return (
            <div className="w-8 h-8 rounded-full bg-muted animate-pulse" />
        )
    }

    if (!isSignedIn) {
        return (
            <Link
                href="/sign-in"
                className="px-4 py-2 text-sm font-medium text-white bg-agent rounded-lg hover:bg-agent transition-colors"
            >
                Sign In
            </Link>
        )
    }

    return (
        <UserButton
            afterSignOutUrl="/"
            appearance={{
                elements: {
                    avatarBox: 'w-9 h-9',
                    userButtonPopoverCard: 'bg-secondary border border-border',
                    userButtonPopoverFooter: 'hidden',
                    userPreviewMainIdentifier: 'text-foreground',
                    userPreviewSecondaryIdentifier: 'text-muted-foreground',
                    userButtonPopoverActionButton: 'text-foreground hover:bg-secondary',
                    userButtonPopoverActionButtonText: 'text-foreground',
                    userButtonPopoverActionButtonIcon: 'text-muted-foreground',
                },
            }}
            userProfileMode="navigation"
            userProfileUrl={PROFILE_HREF}
        />
    )
}
