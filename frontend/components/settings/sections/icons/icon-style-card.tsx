'use client'

/**
 * PRD-293 US-410 — the icon style: one tile per style, its icons drawn in that style, the one in use marked in
 * words. Choosing a style saves it at once, outside the section's Save, as a switch does: "Saved" for a moment,
 * or why it was not saved, and the tile in use goes back.
 */
import { useEffect, useState } from 'react'

import { PremiumIcon } from '@/components/shared/premium-icon'
import { FOCUS_RING, StateChip, TOUCH_TARGET } from '@/components/settings/parts/chips'
import { RefusedLine, SavedWord } from '@/components/settings/parts/save-status'
import { SettingRow } from '@/components/settings/parts/setting-row'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import { useInstantSave } from '@/components/settings/parts/use-instant-save'
import { TileGrid } from '@/components/shared/page/columns'
import { cn } from '@/lib/utils'
import { ICON_STYLES, IN_USE, STYLE_LINE, STYLE_TITLE } from './copy'
import type { IconStyle } from './copy'

const PREVIEW_SIZE = 20

function styleLabel(id: string): string {
  return ICON_STYLES.find((style) => style.id === id)?.label ?? id
}

interface StyleTileProps {
  readonly style: IconStyle
  readonly inUse: boolean
  readonly disabled: boolean
  readonly onChoose: () => void
}

function StyleTile({ style, inUse, disabled, onChoose }: StyleTileProps) {
  return (
    <button
      type="button" aria-pressed={inUse} disabled={disabled} onClick={onChoose} data-testid={`icon-style-${style.id}`}
      className={cn(
        'flex flex-col items-start gap-2 rounded-lg border p-3 text-left disabled:cursor-not-allowed',
        inUse ? 'border-primary bg-secondary' : 'border-border bg-card hover:bg-secondary/50',
        FOCUS_RING, TOUCH_TARGET,
      )}
    >
      <span className="flex w-full items-center gap-1">
        {style.preview.map((icon) => <PremiumIcon key={icon} name={icon} size={PREVIEW_SIZE} style={style.id} />)}
        {inUse && <span className="ml-auto"><StateChip tone="resting">{IN_USE}</StateChip></span>}
      </span>
      <span className="text-[13px] font-medium text-foreground">{style.label}</span>
      <span className="text-xs leading-snug text-muted-foreground">{style.description}</span>
    </button>
  )
}

export interface IconStyleCardProps {
  /** The style in use, as read. */
  readonly active: string
  readonly readOnly: boolean
  /** Saves the chosen style; rejects when it was refused. */
  readonly onSave: (style: string) => Promise<void>
}

export function IconStyleCard({ active, readOnly, onSave }: IconStyleCardProps) {
  const save = useInstantSave()
  /** The style chosen while its save is on its way, until the section reads it back. */
  const [chosen, setChosen] = useState<string | null>(null)
  useEffect(() => setChosen(null), [active])
  const shown = chosen ?? active

  const choose = async (style: string) => {
    if (style === shown) return
    setChosen(style)
    if (!(await save.run(() => onSave(style)))) setChosen(null)
  }

  return (
    <SettingsCard alwaysOpen title={STYLE_TITLE} description={STYLE_LINE} testId="icon-style-card">
      {readOnly ? (
        <SettingRow label={STYLE_TITLE} readOnly value={styleLabel(active)} />
      ) : (
        <div className="flex flex-col gap-3 py-4">
          <TileGrid tile="small" testId="icon-styles">
            {ICON_STYLES.map((style) => (
              <StyleTile key={style.id} style={style} inUse={style.id === shown} disabled={save.phase === 'saving'}
                onChoose={() => { void choose(style.id) }} />
            ))}
          </TileGrid>
          <SavedWord save={save} />
          <RefusedLine save={save} />
        </div>
      )}
    </SettingsCard>
  )
}
