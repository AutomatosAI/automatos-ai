'use client'

/**
 * PRD-251C (C8, US-C406) — Brand kit, Voice: how the owner rewrites Auto. When a person
 * approves a post whose copy they changed from Auto's draft, the pair is kept, and Auto's
 * composer writes like the approved versions. Owners and admins remove any example, which asks first
 * (PRD-315 8.5): a removed one is never used again. Hidden when Socials is off (the list answers 404 then).
 * PRD-315 6.7: a card that opens and closes; closed, it says how many there are.
 */
import { useState } from 'react'

import { DeleteConfirmation } from '@/components/shared/delete-confirmation'
import { SettingsCard } from '@/components/shared/fold/settings-card'
import type { CardOpening } from '@/components/shared/fold/use-card-state'
import { Button } from '@/components/ui/button'
import { useRemoveVoiceExample, useVoiceExamples } from '@/hooks/use-socials-results'
import type { SocialVoiceExample } from '@/lib/socials-results-types'
import { counted } from './brand-kit-summaries'

const VOICE_EXAMPLES = 'Voice examples'
const LOADING = 'Loading…'
export const VOICE_EXAMPLES_NOTE =
  "When you rewrite Auto's copy before approving a post, the two versions are kept here, and Auto writes like your versions."
export const NO_VOICE_EXAMPLES = "None yet: approve a post whose copy you changed from Auto's draft, and it shows here."

interface ExampleRowProps {
  example: SocialVoiceExample
  /** Null for a person who only reads them. */
  onRemove: ((example: SocialVoiceExample) => void) | null
  removing: boolean
}

function ExampleRow({ example, onRemove, removing }: ExampleRowProps) {
  return (
    <li aria-label={example.approved} className="flex flex-col gap-1.5 rounded-lg border border-border p-3">
      <p className="m-0 text-[13px] text-muted-foreground"><span className="font-medium">Auto wrote:</span> {example.draft}</p>
      <p className="m-0 text-[13px] text-foreground"><span className="font-medium">You approved:</span> {example.approved}</p>
      {onRemove && (
        <Button type="button" size="sm" variant="ghost" className="self-end" disabled={removing} onClick={() => onRemove(example)}>
          Remove
        </Button>
      )}
    </li>
  )
}

interface RemoveExampleProps {
  example: SocialVoiceExample
  /** Says why itself when the server refuses, then throws. */
  onRemove: () => Promise<unknown>
  onClose: () => void
}

function RemoveExampleQuestion({ example, onRemove, onClose }: RemoveExampleProps) {
  return (
    <DeleteConfirmation
      open
      onOpenChange={(next) => !next && onClose()}
      title="Remove this voice example?"
      description="Auto no longer writes like it. The post itself stays. This cannot be undone."
      confirmLabel="Remove"
      onConfirm={async () => { await onRemove() }}
    >
      <p className="m-0 line-clamp-3 text-sm text-foreground">“{example.approved}”</p>
    </DeleteConfirmation>
  )
}

export function BrandVoiceExamples({ canEdit, opening }: { canEdit: boolean; opening: CardOpening }) {
  const examples = useVoiceExamples()
  const remove = useRemoveVoiceExample()
  const [asked, setAsked] = useState<SocialVoiceExample | null>(null)
  if (examples.isError) return null
  const rows = examples.data?.examples ?? []
  const count = rows.length > 0 ? counted(rows.length, 'example') : 'None yet'
  return (
    <SettingsCard
      testId="brand-card-examples" title={VOICE_EXAMPLES} summary={examples.isLoading ? LOADING : count} {...opening}
      description={`${VOICE_EXAMPLES_NOTE} One you remove is gone at once: there is nothing to save.`}
    >
      <section aria-label={VOICE_EXAMPLES}>
        {rows.length === 0 ? (
          <p className="m-0 text-sm text-muted-foreground">{examples.isLoading ? LOADING : NO_VOICE_EXAMPLES}</p>
        ) : (
          <ul className="m-0 flex list-none flex-col gap-2.5 p-0">
            {rows.map((example) => (
              <ExampleRow key={example.id} example={example} removing={remove.isLoading} onRemove={canEdit ? setAsked : null} />
            ))}
          </ul>
        )}
      </section>
      {asked && <RemoveExampleQuestion example={asked} onRemove={() => remove.mutateAsync(asked.id)} onClose={() => setAsked(null)} />}
    </SettingsCard>
  )
}
