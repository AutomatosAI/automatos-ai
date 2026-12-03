'use client'

/**
 * PRD-291 §4.3 — one Capability or skill: its name, badges, description and meta line, the word On or Off,
 * and, for an editor, the switch, with "Saved" or the failure beside the one that changed last.
 */
import { Check, Shield } from 'lucide-react'
import type { ReactNode } from 'react'

import { Badge } from '@/components/ui/badge'
import { Switch } from '@/components/ui/switch'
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

/**
 * A divided row: the text and the controls side by side, the controls on the right of the first line; when the
 * row is too narrow for both (a 22rem column) the controls drop under the text.
 */
const ROW_CLASS = 'flex min-w-0 flex-wrap items-center gap-x-3.5 gap-y-2 border-t border-border px-4 py-3.5 first:border-t-0'
/** A tile has a fixed shape: text, then a foot row that is always there. */
const TILE_CLASS = 'flex min-w-0 flex-col gap-3 rounded-lg border border-border bg-card px-4 py-3.5'
/** The foot row: the save outcome on the left, the On/Off word and the switch on the right, never wrapped. */
const FOOT_CLASS = 'mt-auto flex min-h-6 items-center justify-between gap-3'

function Outcome({ saved }: { saved: boolean | null }) {
  if (saved === null) return null
  if (!saved) return <span role="alert" className="break-words text-xs text-destructive">{NOT_SAVED}</span>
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

function RowText({ props, nameId, className }: { props: SwitchRowProps; nameId: string; className: string }) {
  return (
    <div className={className}>
      <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1">
        <span id={nameId} className="min-w-0 break-words text-sm font-medium text-foreground">{props.name}</span>
        <Badges version={props.version} verified={props.verified} category={props.category} />
      </div>
      <p className="line-clamp-2 break-words text-xs text-muted-foreground">{props.description ?? NO_DESCRIPTION}</p>
      <div className="mt-1 min-w-0 text-xs text-muted-foreground">{props.meta}</div>
    </div>
  )
}

/** The On/Off word and, for an editor, the switch. A viewer reads the word only. */
function Controls({ props, nameId }: { props: SwitchRowProps; nameId: string }) {
  const { on, canEdit, disabled, onToggle } = props
  return (
    <>
      <span className="w-6 text-right text-xs text-muted-foreground" data-testid="capability-word">{on ? ON : OFF}</span>
      {canEdit && <Switch checked={on} disabled={disabled} onCheckedChange={onToggle} aria-labelledby={nameId} />}
    </>
  )
}

export function SwitchRow(props: SwitchRowProps) {
  const nameId = `${props.rowId}-name`
  if (props.tile) {
    return (
      <li className={TILE_CLASS} data-testid="capability-row">
        <RowText props={props} nameId={nameId} className="min-w-0" />
        <div className={FOOT_CLASS} data-testid="capability-foot">
          <div className="min-w-0"><Outcome saved={props.saved} /></div>
          <div className="flex shrink-0 items-center gap-3.5"><Controls props={props} nameId={nameId} /></div>
        </div>
      </li>
    )
  }
  return (
    <li className={ROW_CLASS} data-testid="capability-row">
      <RowText props={props} nameId={nameId} className="min-w-[12rem] flex-1" />
      <div className="ml-auto flex shrink-0 flex-wrap items-center justify-end gap-x-3.5 gap-y-1">
        <Outcome saved={props.saved} />
        <Controls props={props} nameId={nameId} />
      </div>
    </li>
  )
}
