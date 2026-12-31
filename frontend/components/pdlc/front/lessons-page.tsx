'use client'

import { PdlcCompoundQueue } from '../pdlc-compound-queue'
import { FrontHeader } from '@/components/pdlc/front/front-header'

/** `/pdlc/compound`: what was learned from past changes, waiting for a person to keep it or not. */
export function PdlcLessonsPage() {
  return (
    <div className="space-y-6 pb-24">
      <FrontHeader title="Lessons" lede="What was learned from past changes, for you to keep or drop." />
      <PdlcCompoundQueue />
    </div>
  )
}
