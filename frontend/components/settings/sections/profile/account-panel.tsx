'use client'

/**
 * PRD-293 US-403, D7 — the hosted edition's Profile: the sign-in provider's own account panel, in the page. It
 * keeps its own sections and saves each change itself (name and username, picture, email addresses, password,
 * two-step sign-in, signed-in devices), so it is drawn as it is: no Save bar, no rows of ours around it. Its
 * pages move on the address's hash, which never asks before leaving. Deleting the account is hidden until it can
 * really erase the person's data (D7).
 *
 * The one file of this section that imports the sign-in provider; the hosted edition is the only one that draws it.
 */
import type { ComponentProps } from 'react'
import { UserProfile, useUser } from '@clerk/nextjs'

import { SECTION_LOADING, SECTION_READY } from '@/components/settings/parts/section-read'
import type { SectionRead } from '@/components/settings/parts/section-read'
import { SIGNED_OUT_LINE } from './copy'

type PanelAppearance = ComponentProps<typeof UserProfile>['appearance']

/** The panel takes the main column's width; the delete-account block is not drawn (D7). */
const PANEL_APPEARANCE: PanelAppearance = {
  elements: {
    rootBox: { width: '100%' },
    cardBox: { width: '100%', maxWidth: '100%' },
    profileSection__danger: { display: 'none' },
  },
}

export interface AccountPanelState {
  /** Loading until the provider knows who is signed in. */
  readonly read: SectionRead
  readonly signedIn: boolean
}

export function useAccountPanelState(): AccountPanelState {
  const { isLoaded, isSignedIn } = useUser()
  return { read: isLoaded ? SECTION_READY : SECTION_LOADING, signedIn: isSignedIn === true }
}

export function AccountPanel({ signedIn }: { readonly signedIn: boolean }) {
  if (!signedIn) {
    return <p className="m-0 text-sm text-muted-foreground" data-testid="profile-signed-out">{SIGNED_OUT_LINE}</p>
  }
  return (
    <div data-testid="profile-account-panel">
      <UserProfile routing="hash" appearance={PANEL_APPEARANCE} />
    </div>
  )
}
