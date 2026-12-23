'use client'

/**
 * PRD-251B US-B301 — the Brand kit tab: one brand kit, on its own Deliverables tab, for
 * Templates and Socials alike (it replaces the BrandKitDialog everywhere; Template Studio
 * and Socials link here). Always visible: everyone in the workspace reads it, and owners
 * and admins (workspace:manage) change it.
 *
 * PRD-315 6.7: the brand board (PRD-255 US-010: the kit on one page, drawn again after each
 * save, to download as a PDF or a PNG) stays beside cards that start closed, each saying its
 * values in one line; which are open is kept in this browser. The kit's own cards share one
 * Save (brand-kit-cards.tsx). The style references with what Auto takes from them, the owner's
 * voice examples (PRD-251C US-C406) and the AI tools keep their own changes, and say so.
 */
import { Sparkles } from 'lucide-react'

import { OpenCloseAll } from '@/components/shared/fold/settings-card'
import { useCardState } from '@/components/shared/fold/use-card-state'
import { Button } from '@/components/ui/button'
import { FieldHelp } from '@/components/ui/help-tooltip'
import { useWorkspace } from '@/components/workspace-provider'
import { useBrandStyle } from '@/hooks/use-brand-style'
import { canEditBrandKit } from '../socials/socials-status'
import { BrandAiTools } from './brand-ai-tools'
import { BrandBoardPreview } from './brand-board-preview'
import { BRAND_CARD_IDS, BRAND_CARDS_KEPT_AS } from './brand-kit-card-ids'
import { BrandKitCards } from './brand-kit-cards'
import { KitChangedElsewhere } from './brand-kit-changed-elsewhere'
import { BrandReferences } from './brand-references'
import { BrandVoiceExamples } from './brand-voice-examples'
import { useBrandKitForm } from './use-brand-kit-form'

export const READ_ONLY_NOTE = 'Only owners and admins change the brand kit.'

export function BrandKitTab() {
  const { workspace } = useWorkspace()
  const canEdit = canEditBrandKit(workspace?.role)
  const form = useBrandKitForm()
  const style = useBrandStyle()
  const cards = useCardState(BRAND_CARD_IDS, 'closed', BRAND_CARDS_KEPT_AS)
  return (
    <div className="flex flex-col gap-4">
      <div>
        <h2 className="text-xl font-bold text-foreground">Brand kit</h2>
        <p className="text-sm text-muted-foreground">
          Applied to every document and social post rendered from a template: logo, colours, fonts, voice, and the style Auto follows in every image it asks for.
        </p>
        {!canEdit && <p className="mt-1 text-xs text-muted-foreground">{READ_ONLY_NOTE}</p>}
      </div>
      <KitChangedElsewhere form={form} canEdit={canEdit} />
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-[18rem_minmax(0,1fr)]">
        {/* On a wide page the board stays beside the cards while they scroll. */}
        <div>
          <div className="xl:sticky xl:top-8"><BrandBoardPreview changes={form.boardVersion} /></div>
        </div>
        <div className="flex min-w-0 flex-col gap-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            {canEdit && form.kit && form.hasSuggestions && (
              <Button type="button" variant="outline" size="sm" className="gap-2" onClick={form.applySuggestions}>
                <Sparkles className="h-4 w-4" aria-hidden /> Use my profile details
                <FieldHelp id="deliverables.brand_kit.use_profile" />
              </Button>
            )}
            <div className="ml-auto"><OpenCloseAll cards={cards} /></div>
          </div>
          <BrandKitCards form={form} canEdit={canEdit} cards={cards} />
          <BrandReferences style={style} canEdit={canEdit} opening={cards.bind('references')} />
          <BrandVoiceExamples canEdit={canEdit} opening={cards.bind('examples')} />
          <BrandAiTools canEdit={canEdit} opening={cards.bind('tools')} />
        </div>
      </div>
    </div>
  )
}
