'use client'

/**
 * PRD-315 8.3 — one part of a section that reads its own data, while that read is out or when it failed: the
 * loading shape, or the failed card with Retry, in the part's own place. The rest of the section stays usable, so
 * one failed read never takes away what another answered.
 */
import { SECTION_COLUMNS } from '@/components/settings/parts/section-frame'
import { LoadFailedCard, PageLoading } from '@/components/shared/page/load-states'
import type { SectionRead } from './section-read'

export interface PartStateProps {
  /** The part, as the words say it: "Theme" reads "Theme did not load". */
  readonly name: string
  readonly read: SectionRead
  /** How many cards the part holds once it has read. */
  readonly cards?: number
}

/** Nothing once the part is ready: the part draws itself then. */
export function PartState({ name, read, cards = 1 }: PartStateProps) {
  if (read.state === 'ready') return null
  if (read.state === 'failed') return <LoadFailedCard name={name} detail={read.detail} onRetry={read.retry} />
  return <PageLoading name={name} mainCards={cards} columns={SECTION_COLUMNS} />
}
