'use client'

/**
 * PRD-266 US-005c — "Pair a browser", in the side column, on a local install in paired mode only (an enterprise or
 * hosted browser signs in): every browser pairs, with a code from "Pair a phone", typed into the screen an
 * unpaired browser shows (components/settings/phones-devices/pair-browser-screen.tsx).
 */
import { SideCard } from '@/components/settings/parts/section-frame'

import { PAIR_BROWSER_AFTER, PAIR_BROWSER_BEFORE, PAIR_BROWSER_TITLE, THIS_WEB_APP } from './copy'

export function PairBrowserCard({ webUrl }: { readonly webUrl: string | null }) {
  return (
    <SideCard title={PAIR_BROWSER_TITLE} testId="pair-browser">
      <p className="m-0 text-[13px] leading-normal text-muted-foreground">
        {PAIR_BROWSER_BEFORE}{' '}
        {webUrl ? <span className="break-all font-mono text-foreground">{webUrl}</span> : THIS_WEB_APP}{' '}
        {PAIR_BROWSER_AFTER}
      </p>
    </SideCard>
  )
}
