'use client'

/**
 * PRD-293 US-403 (§4.1, D7) — Settings → Profile (You, everyone's), on the section frame, one body per edition:
 *
 * - **local:** the operator's profile (display name, username, avatar URL; email as text with why it cannot be
 *   changed), read with `GET /api/profile` and saved with the section's one Save, `PUT /api/profile`, which sends
 *   only the fields that changed. A failed read is the failed card with Retry; a refused save keeps the edits
 *   and the bar says the server's sentence.
 * - **hosted:** the sign-in provider's account panel (D7), which saves each change itself: no Save bar.
 * - **enterprise:** read-only (§4.1): the read-only line, the person and their workspace as text, and the
 *   sentence that says the organisation's identity provider changes them.
 *
 * Each edition's side column has the workspace's ID (local, hosted) and the edition with the version the API
 * reports. The shell draws the section's one head; the section draws none of its own.
 */
import { SectionFrame } from '@/components/settings/parts/section-frame'
import type { LoadingCards } from '@/components/settings/parts/section-frame'
import { SECTION_READY } from '@/components/settings/parts/section-read'
import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import type { DraftArea } from '@/components/shared/page/draft/draft-registry'
import { ReadOnlyLine } from '@/components/shared/page/read-only-line'
import { authEdition } from '@/lib/auth-edition'
import type { AuthEdition } from '@/lib/auth-edition'
import { AccountPanel, useAccountPanelState } from './account-panel'
import { MANAGED_BY_ORGANISATION, PROFILE_PART_LABEL } from './copy'
import { EnterpriseAccountCards } from './enterprise-account'
import { PROFILE_AREA, ProfileFormCard } from './profile-form-card'
import { InstallFactsCard, WorkspaceIdCard } from './profile-side'
import { useProfileRead } from './use-profile-read'

/** The local form is the section's one area; the other editions have nothing to save. */
const PROFILE_AREAS: readonly DraftArea[] = [{ id: PROFILE_AREA, label: PROFILE_PART_LABEL }]
const LOADING_CARDS: LoadingCards = { main: 1, side: 2 }

type EditionBodyProps = Pick<SectionBodyProps, 'readOnly'> & { readonly edition: AuthEdition }

function ProfileSide({ edition, withWorkspaceId }: { readonly edition: AuthEdition; readonly withWorkspaceId: boolean }) {
  return (
    <>
      {withWorkspaceId && <WorkspaceIdCard />}
      <InstallFactsCard edition={edition} />
    </>
  )
}

function LocalProfile({ readOnly, edition }: EditionBodyProps) {
  const { read, profile, save } = useProfileRead()
  const ready = read.state === 'ready' && profile !== undefined
  return (
    <SectionFrame
      section="profile" areas={PROFILE_AREAS} readOnly={readOnly} read={read} loadingCards={LOADING_CARDS}
      main={ready ? <ProfileFormCard profile={profile} readOnly={readOnly} onSave={save} /> : null}
      side={ready ? <ProfileSide edition={edition} withWorkspaceId /> : null}
    />
  )
}

function HostedProfile({ readOnly, edition }: EditionBodyProps) {
  const { read, signedIn } = useAccountPanelState()
  return (
    <SectionFrame
      section="profile" readOnly={readOnly} read={read} loadingCards={LOADING_CARDS}
      main={<AccountPanel signedIn={signedIn} />}
      side={<ProfileSide edition={edition} withWorkspaceId={signedIn} />}
    />
  )
}

/** Read-only in this edition (§4.1): the line is drawn here unless the shell already drew it. */
function EnterpriseProfile({ readOnly, edition }: EditionBodyProps) {
  return (
    <SectionFrame
      section="profile" readOnly read={SECTION_READY}
      main={(
        <>
          {!readOnly && <ReadOnlyLine label={MANAGED_BY_ORGANISATION} />}
          <EnterpriseAccountCards />
        </>
      )}
      side={<ProfileSide edition={edition} withWorkspaceId={false} />}
    />
  )
}

export interface ProfileSectionProps extends SectionBodyProps {
  /** The edition this web app was built for; the app's own by default. */
  readonly edition?: AuthEdition
}

export function ProfileSection({ readOnly, edition = authEdition }: ProfileSectionProps) {
  if (edition === 'enterprise') return <EnterpriseProfile readOnly={readOnly} edition={edition} />
  if (edition === 'local') return <LocalProfile readOnly={readOnly} edition={edition} />
  return <HostedProfile readOnly={readOnly} edition={edition} />
}
