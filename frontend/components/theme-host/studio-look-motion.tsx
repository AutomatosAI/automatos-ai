'use client'

import { MotionConfig } from 'framer-motion'
import type { ReactNode } from 'react'

import { useResolvedStudioLook, useStudioLookApplies } from '@/hooks/use-resolved-studio-look'
import type { Motion } from '@/lib/studio-look/contract'

/**
 * PRD-301 §4.4 — a Studio look's motion reaches framer-motion as well as CSS (globals.css
 * `data-look-motion`). With *reduced* or *off*, framer-motion's transform and layout animations are skipped
 * ("always"). Otherwise it keeps the reader's own setting ("user", as the app-wide MotionConfig does), so
 * the browser's reduced-motion preference still wins over *full*. Always rendered, so the tree's shape
 * never changes when the look does.
 */
const FULL_MOTION: Motion = 'full'

export function StudioLookMotion({ children }: { readonly children: ReactNode }) {
  const applies = useStudioLookApplies()
  const motion = useResolvedStudioLook().data?.look?.motion ?? FULL_MOTION
  const reduced = applies && motion !== FULL_MOTION
  return <MotionConfig reducedMotion={reduced ? 'always' : 'user'}>{children}</MotionConfig>
}
