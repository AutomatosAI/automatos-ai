'use client'

/** PRD-315 3.5: the Activity list in both styles when its read failed. It said there was no activity. */
import { ErrorState } from '@/components/shared/error-state'

export const ACTIVITY_NOT_LOADED = 'Activity did not load'

export function ActivityNotLoaded({ onRetry }: { readonly onRetry: () => void }) {
  return (
    <ErrorState
      title={ACTIVITY_NOT_LOADED}
      description="Your agents and Playbooks are not affected. Try again in a moment."
      onRetry={onRetry}
      className="py-10"
    />
  )
}
