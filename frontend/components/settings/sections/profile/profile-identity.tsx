'use client'

/**
 * PRD-293 US-403 — the top of a Profile card: the person's picture, or their initials when they have none, with
 * the name they go by and their email. Shared by the local form (where it follows the unsaved edits) and the
 * enterprise card; it imports nothing that reaches a sign-in provider.
 */
import { initialsFor } from '@/lib/initials'
import { AVATAR_INITIALS } from './copy'

export interface ProfileIdentityProps {
  readonly name: string
  readonly email: string | null
  /** The picture's address; the initials when empty. */
  readonly avatarUrl?: string
  /** Shown when there is neither a name nor an email. */
  readonly fallback: string
}

export function ProfileIdentity({ name, email, avatarUrl, fallback }: ProfileIdentityProps) {
  const shownName = name.trim() || email || fallback
  return (
    <div className="flex items-center gap-4 py-3" data-testid="profile-identity">
      {avatarUrl ? (
        <img src={avatarUrl} alt={shownName} className="h-14 w-14 rounded-full border-2 border-primary/30 object-cover" />
      ) : (
        <div aria-label={AVATAR_INITIALS}
          className="flex h-14 w-14 items-center justify-center rounded-full bg-primary text-lg font-semibold text-primary-foreground">
          {initialsFor(name, email)}
        </div>
      )}
      <div className="flex min-w-0 flex-col">
        <span className="truncate text-[15px] font-semibold text-foreground">{shownName}</span>
        {email && <span className="truncate text-[13px] text-muted-foreground">{email}</span>}
      </div>
    </div>
  )
}
