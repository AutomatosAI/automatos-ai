'use client'

/**
 * The brand kit's own fields (PRD-251B US-B301, PRD-255 US-007) as cards that open and close (PRD-315 6.7): the name
 * and the logos, the colours and their roles, the fonts and the type scale, the company contact, the voice and the
 * social handles, the spacing, and how amounts and dates print. Closed, a card says its values in one line. They are
 * one kit with one Save, under them. Owners and admins (workspace:manage) change them, everyone reads them.
 *
 * A backend without the colour roles has none of the design system: those parts are not drawn.
 */
import { useEffect, type ReactNode } from 'react'
import { Loader2 } from 'lucide-react'

import { BrandKitSocial } from '@/components/documents/blocks/BrandKitSocial'
import type { BrandKit } from '@/components/documents/blocks/types'
import { SettingsCard } from '@/components/shared/fold/settings-card'
import type { CardState } from '@/components/shared/fold/use-card-state'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { KIT_CARD_TITLES, unsavedKitCards, type KitCardId } from './brand-kit-card-ids'
import { BrandKitColours } from './brand-kit-colours'
import { BrandColours, BrandFonts, CompanyFields } from './brand-kit-fields'
import { BrandImageField } from './brand-kit-images'
import { BrandKitLocale } from './brand-kit-locale'
import { BrandKitLogoVariants } from './brand-kit-logo-variants'
import { KitSaveBar } from './brand-kit-save-bar'
import { BrandKitSpacing } from './brand-kit-spacing'
import { brandColours, coloursLine, companyLine, fontsLine, identityLine, localeLine, spacingLine, voiceLine } from './brand-kit-summaries'
import { BrandKitType } from './brand-kit-type'
import type { BrandKitForm } from './use-brand-kit-form'

interface KitCardsProps {
  form: BrandKitForm
  canEdit: boolean
  cards: CardState
}

interface FieldsProps {
  form: BrandKitForm
  kit: BrandKit
  canEdit: boolean
}

function IdentityFields({ form, kit, canEdit }: FieldsProps) {
  const { suggestions, logo, mark, patch } = form
  return (
    <>
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <div>
          <Label htmlFor="brand-name" className="text-xs">Brand name</Label>
          <Input id="brand-name" value={kit.name} onChange={(e) => patch({ name: e.target.value })} placeholder={suggestions.name?.value || 'Acme'} />
        </div>
        <div>
          <Label htmlFor="brand-tagline" className="text-xs">Tagline</Label>
          <Input id="brand-tagline" value={kit.tagline} onChange={(e) => patch({ tagline: e.target.value })} />
        </div>
      </div>
      <BrandImageField
        title="Logo" help="deliverables.brand_kit.logo" image={logo} stored={!!kit.logo_path} url={kit.logo_url}
        uploadLabel="Upload logo (PNG/JPEG)" replaceLabel="Replace logo" fileLabel="Logo file" urlId="brand-logo-url"
        urlPlaceholder="https://…/logo.png" disabled={!canEdit} onUrl={(logo_url) => patch({ logo_url })}
      />
      <BrandImageField
        title="Logo mark (square)" help="deliverables.brand_kit.logo_mark" image={mark} stored={!!kit.logo_mark_path}
        url={kit.logo_mark_url} uploadLabel="Upload logo mark (square PNG/JPEG)" replaceLabel="Replace logo mark"
        fileLabel="Logo mark file" urlId="brand-logo-mark-url" urlPlaceholder="https://…/mark.png" disabled={!canEdit}
        onUrl={(logo_mark_url) => patch({ logo_mark_url })}
      />
      {kit.palette && <BrandKitLogoVariants kit={kit} dark={form.dark} mono={form.mono} canEdit={canEdit} />}
    </>
  )
}

/** The three brand colours beside the card's line. */
function ColoursSummary({ kit }: { kit: BrandKit }) {
  return (
    <span className="flex flex-wrap items-center gap-2">
      <span className="flex gap-1" aria-hidden="true">
        {brandColours(kit).map((colour, index) => (
          <span key={`${index}-${colour}`} className="h-4 w-4 rounded border border-border" style={{ background: colour }} />
        ))}
      </span>
      {coloursLine(kit)}
    </span>
  )
}

interface KitCard {
  readonly id: KitCardId
  readonly description: string
  readonly summary: ReactNode
  readonly fields: ReactNode
}

/** The cards this kit has, in the page's order. */
function kitCards({ form, kit, canEdit }: FieldsProps): KitCard[] {
  const { patch } = form
  const cards: ReadonlyArray<KitCard | null> = [
    {
      id: 'identity', description: 'The name, the tagline and the logo. An image is kept as soon as it is uploaded.', summary: identityLine(kit),
      fields: <IdentityFields form={form} kit={kit} canEdit={canEdit} />,
    },
    {
      id: 'colours', description: 'The brand colours, and the job each colour has in a document.', summary: <ColoursSummary kit={kit} />,
      fields: (
        <>
          <BrandColours kit={kit} patch={patch} />
          {kit.palette && <BrandKitColours kit={kit} edits={form.palette} canEdit={canEdit} patch={patch} />}
        </>
      ),
    },
    {
      id: 'fonts', description: 'The fonts, and the size of each kind of text. A font file is kept as soon as it is uploaded.', summary: fontsLine(kit),
      fields: (
        <>
          <BrandFonts kit={kit} patch={patch} patchStored={form.patchStored} />
          {kit.palette && <BrandKitType kit={kit} patch={patch} />}
        </>
      ),
    },
    {
      id: 'company', description: 'The contact details a document prints.', summary: companyLine(kit),
      fields: <CompanyFields company={kit.company} onChange={form.patchCompany} />,
    },
    {
      id: 'voice', description: 'How the brand sounds, who signs, and its name on each network.', summary: voiceLine(kit),
      fields: (
        <BrandKitSocial
          key={form.loads} handles={kit.social_handles} voice={kit.voice}
          onHandlesChange={(social_handles) => patch({ social_handles })} onVoiceChange={(voice) => patch({ voice })}
        />
      ),
    },
    kit.palette && kit.logo_rules ? {
      id: 'spacing', description: 'The grid every gap is a multiple of, the page margin, and how the letterhead places the logo.', summary: spacingLine(kit),
      fields: <BrandKitSpacing kit={kit} logoUrl={form.logo.objectUrl || kit.logo_url || null} patch={patch} />,
    } : null,
    kit.palette && kit.date_style !== undefined ? {
      id: 'locale', description: 'How amounts and dates print.', summary: localeLine(kit),
      fields: <BrandKitLocale kit={kit} patch={patch} />,
    } : null,
  ]
  return cards.filter((card): card is KitCard => card !== null)
}

/** A save refused for a colour names the role under its swatch: the card opens, so the reason is seen. */
function useOpenForRefusedColours({ form, cards }: Pick<KitCardsProps, 'form' | 'cards'>): void {
  const { roleErrors } = form.palette
  useEffect(() => {
    if (Object.keys(roleErrors).length > 0) cards.setOpen('colours', true)
    // Only a new refusal opens it: the person may close the card again.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [roleErrors])
}

export function BrandKitCards({ form, canEdit, cards }: KitCardsProps) {
  const { kit, stored, loadError } = form
  useOpenForRefusedColours({ form, cards })
  if (loadError) return <p className="py-6 text-center text-sm text-destructive">{loadError}</p>
  if (!kit) {
    return (
      <p className="flex items-center justify-center gap-2 py-8 text-sm text-muted-foreground">
        <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> Loading the brand kit…
      </p>
    )
  }
  const unsaved = unsavedKitCards(kit, stored)
  return (
    <div data-testid="brand-kit-cards" className="flex flex-col gap-3">
      {kitCards({ form, kit, canEdit }).map(({ id, description, summary, fields }) => (
        <SettingsCard
          key={id} testId={`brand-card-${id}`} title={KIT_CARD_TITLES[id]} description={description} summary={summary}
          unsaved={unsaved.includes(id)} {...cards.bind(id)}
        >
          <fieldset disabled={!canEdit} className="min-w-0 space-y-4">{fields}</fieldset>
        </SettingsCard>
      ))}
      {canEdit && <KitSaveBar form={form} unsaved={unsaved} />}
    </div>
  )
}
