'use client'

/**
 * PRD-315 4.3 — a link into a part of Tools & Integrations (`/tools#telemetry-datasources`) opens that block and goes
 * to it. The blocks are at the foot of the page, so this waits until the lists above them are drawn: gone to sooner,
 * the block would be pushed off the screen as they fill.
 */
import { useEffect, useState } from 'react'

import { useScrollToHash } from '@/components/settings/shell/use-scroll-to-hash'

function HashScroll() {
  useScrollToHash()
  return null
}

/** `ready` may turn false again while a search is read: the hash is followed once, when it was first true. */
export function FollowHash({ ready }: { readonly ready: boolean }) {
  const [started, setStarted] = useState(false)
  useEffect(() => {
    if (ready) setStarted(true)
  }, [ready])
  return started ? <HashScroll /> : null
}
