/**
 * For the Settings page's tests: a draft holding one unsaved card under its own leave guard, by the section's own
 * "same page" rule, as a section's frame (and the Advanced card) has.
 */
import { sameSettingsSection } from '@/components/settings/parts/section-frame'
import { DraftProvider, useDraftPart } from '@/components/shared/page/draft/draft-registry'
import { LeaveGuard } from '@/components/shared/page/draft/leave-guard'
import type { SettingsSectionId } from '@/lib/settings/sections'

function UnsavedPart({ label }: { readonly label: string }) {
  useDraftPart({ id: label, area: label, label, dirty: true, save: async () => {}, discard: () => {} })
  return null
}

export interface UnsavedProps {
  readonly id: SettingsSectionId
  /** The card's label, which the question names. */
  readonly label: string
  readonly testId: string
}

export function Unsaved({ id, label, testId }: UnsavedProps) {
  return (
    <DraftProvider areas={[{ id: label, label }]}>
      <LeaveGuard name="Stand-in" samePage={sameSettingsSection(id)} dialogTestId={testId}>
        <UnsavedPart label={label} />
      </LeaveGuard>
    </DraftProvider>
  )
}
