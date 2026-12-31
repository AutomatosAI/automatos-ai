'use client'

import { useCallback } from 'react'

import { LoadFailedNote, LoadingState } from '@/components/shared'
import { listPdlcApps } from '@/lib/api/pdlc'
import { PdlcReviewBotPanel } from '../pdlc-review-bot-panel'
import { FrontHeader } from '@/components/pdlc/front/front-header'
import { useLoaded } from './use-loaded'

/** `/pdlc/reviews`: what the automatic code review found, and how strict it is. */
export function PdlcReviewsPage() {
  const load = useCallback(() => listPdlcApps(), [])
  const { data, error, loading, reload } = useLoaded(load, 'Could not load your apps.')
  return (
    <div className="space-y-6 pb-24">
      <FrontHeader title="Reviews" lede="What the automatic code review found in your changes, and how strict it is." />
      <LoadFailedNote error={error} loading={loading} onRetry={() => void reload()} />
      {!data && loading && <LoadingState label="Loading your apps" />}
      {data && <PdlcReviewBotPanel apps={data.items} />}
    </div>
  )
}
