'use client'

/**
 * PRD-291 §4.3 — one Capability or skill: its name, badges, description and meta line, the word On or Off,
 * and, for an editor, the switch, with "Saved" or the failure beside the one that changed last.
 */
import { Check, Shield } from 'lucide-react'
import type { ReactNode } from 'react'

import { Badge } from '@/components/ui/badge'
import { Switch } from '@/components/ui/switch'
import { cn } from '@/lib/utils'
import { NOT_SAVED, NO_DESCRIPTION, OFF, ON, SAVED, VERIFIED } from './capabilities-copy'

export interface SwitchRowProps {
  /** A DOM-safe key for the row ('plugin-<id>', 'skill-<id>'). */
  readonly rowId: string
  readonly name: string
  readonly version: string | null
  readonly verified?: boolean
  readonly category: string | null
  readonly description: string | null
  readonly meta: ReactNode
  readonly on: boolean
  /** True after this row's switch saved, false after it failed, null otherwise. */
  readonly saved: boolean | null
  readonly canEdit: boolean
  readonly disabled: boolean
  /** Draw the row as a tile of its own (a card in a grid) instead of a divided row of a list. */
  readonly tile?: boolean
  onToggle(): void
}

/** Wraps the controls under the text when the row is too narrow for both. */
const ROW_CLASS = 'flex flex-wrap items-center gap-x-3.5 gap-y-2 px-4 py-3.5'
const DIVIDED_CLASS = 'border-t border-border first:border-t-0'
const TILE_CLASS = 'rounded-lg border border-border bg-card'

function Outcome({ saved }: { saved: boolean | null }) {
  if (saved === null) return null
  if (!saved) return <span role="alert" className="text-xs text-destructive">{NOT_SAVED}</span>
  return (
    <span role="status" className="inline-flex items-center gap-1 text-xs text-[hsl(var(--success))]">
      <Check className="h-3 w-3" aria-hidden="true" />
      {SAVED}
    </span>
  )
}

function Badges({ version, verified, category }: Pick<SwitchRowProps, 'version' | 'verified' | 'category'>) {
  return (
    <>
      {version && <Badge variant="outline" className="shrink-0 text-xs">v{version}</Badge>}
      {verified && (
        <Badge variant="secondary" className="shrink-0 text-xs text-[hsl(var(--success))]">
          <Shield className="mr-1 h-3 w-3" aria-hidden="true" />
          {VERIFIED}
        </Badge>
      )}
      {category && <Badge variant="secondary" className="shrink-0 text-xs">{category}</Badge>}
    </>
  )
}

export function SwitchRow(props: SwitchRowProps) {
  const { rowId, name, description, meta, on, saved, canEdit, disabled, onToggle } = props
  const nameId = `${rowId}-name`
  return (
    <li className={cn(ROW_CLASS, props.tile ? TILE_CLASS : DIVIDED_CLASS)} data-testid="capability-row">
      <div className="min-w-[12rem] flex-1">
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <span id={nameId} className="break-words text-sm font-medium text-foreground">{name}</span>
          <Badges version={props.version} verified={props.verified} category={props.category} />
        </div>
        <p className="line-clamp-2 break-words text-xs text-muted-foreground">{description ?? NO_DESCRIPTION}</p>
        <div className="mt-1 text-xs text-muted-foreground">{meta}</div>
      </div>
      <div className="ml-auto flex shrink-0 items-center gap-3.5">
        <Outcome saved={saved} />
        <span className="w-6 text-right text-xs text-muted-foreground" data-testid="capability-word">{on ? ON : OFF}</span>
        {canEdit && <Switch checked={on} disabled={disabled} onCheckedChange={onToggle} aria-labelledby={nameId} />}
      </div>
    </li>
  )
}
