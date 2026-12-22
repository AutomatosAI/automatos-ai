'use client'

/**
 * PRD-301 §4.7 (US-301 to US-304) — Settings → Look (You): how Studio looks for this person. Their look is the
 * workspace look with their own changes on top; Save stores only what differs from the workspace look
 * (PUT /api/themes/studio-look/mine), so everything they leave alone follows the workspace. A group the workspace
 * locked is drawn read-only, "Set by your workspace".
 *
 * Under an installed theme the section says that theme has looks of its own and links to *Make it yours* (/looks):
 * Studio's look applies while the style is Studio (D5), so there is no editor here then.
 */
import Link from 'next/link'
import { useMemo } from 'react'

import { FOCUS_RING } from '@/components/settings/parts/chips'
import { SECTION_READY } from '@/components/settings/parts/section-read'
import { SectionFrame } from '@/components/settings/parts/section-frame'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import { SIDE_TEXT } from '@/components/settings/sections/themes/section-link'
import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import { useUiStyleOptional } from '@/contexts/ui-style-context'
import { useSaveMyStudioLook } from '@/hooks/use-studio-look'
import { myLookBody } from '@/lib/studio-look/draft'
import { isInstalledThemeStyle } from '@/lib/theme-host/registry'
import { LOOKS_HREF } from '@/lib/ticket-links'
import { cn } from '@/lib/utils'
import { THEME_LOOKS_LINE, THEME_LOOKS_LINK, THEME_LOOKS_TITLE } from './copy'
import { LookEditorFrame } from './look-editor-frame'
import type { LookEditorWrite } from './look-editor-frame'

const LINK_CLASS = cn('rounded-sm text-[13px] font-medium text-foreground underline underline-offset-[3px] hover:text-muted-foreground', FOCUS_RING)

function ThemeLooksNote() {
  return (
    <SectionFrame
      section="look" readOnly read={SECTION_READY}
      main={(
        <SettingsCard alwaysOpen title={THEME_LOOKS_TITLE} testId="look-theme-note">
          <div className="flex flex-col gap-3 py-3">
            <p className={SIDE_TEXT}>{THEME_LOOKS_LINE}</p>
            <Link href={LOOKS_HREF} className={LINK_CLASS}>{THEME_LOOKS_LINK}</Link>
          </div>
        </SettingsCard>
      )}
    />
  )
}

function MyLookEditor({ readOnly }: { readonly readOnly: boolean }) {
  const { save, errors } = useSaveMyStudioLook()
  const write = useMemo<LookEditorWrite>(() => ({
    save: (draft, state, base) => save(myLookBody(draft, base, state)),
    errors,
  }), [save, errors])
  return <LookEditorFrame layer="mine" readOnly={readOnly} write={write} />
}

export function LookSection({ readOnly }: SectionBodyProps) {
  const style = useUiStyleOptional()?.style
  if (style !== undefined && isInstalledThemeStyle(style)) return <ThemeLooksNote />
  return <MyLookEditor readOnly={readOnly} />
}
