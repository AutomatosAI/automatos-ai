'use client'

/**
 * PRD-293 §4.5, §4.9 — a card of rows: its title, one line, no divider under the title, rows parted by hairlines.
 *
 * A card that opens and closes has a real button for its header (`aria-expanded`). Closed, it shows its title
 * and the one-line summary the section builds from its current values; open, its line and its rows. Either way
 * it says "Changed" when the section says it holds a value that is not the default, and "Unsaved" when it holds
 * edits not yet saved. A closed card keeps its rows mounted (hidden), so their edits are kept.
 *
 * A card marked always open has no button. The "For the whole install" card is the same card with an
 * info-tinted border and a chip saying so.
 */
import { useId, type ReactNode } from 'react'
import { Building2, ChevronDown, ChevronRight } from 'lucide-react'

import { cn } from '@/lib/utils'
import { FOCUS_RING, StateChip, UnsavedChip } from './chips'
import { CHANGED, CLOSE_ALL, FOR_THE_WHOLE_INSTALL, OPEN_ALL } from './parts-copy'
import type { CardState } from './use-card-state'

interface CardContent {
  readonly title: string
  /** The card's one line. */
  readonly description?: ReactNode
  /** The section says the card holds a value that is not the default. */
  readonly changed?: boolean
  /** The section says the card holds edits not yet saved. */
  readonly unsaved?: boolean
  /** The rows. */
  readonly children: ReactNode
  readonly testId?: string
}

type Opening =
  | { readonly alwaysOpen: true; readonly open?: never; readonly onOpenChange?: never; readonly summary?: never }
  | {
      readonly alwaysOpen?: false
      readonly open: boolean
      readonly onOpenChange: (open: boolean) => void
      /** One line built from the card's current values, shown while it is closed. */
      readonly summary?: ReactNode
    }

export type SettingsCardProps = CardContent & Opening

const TITLE_CLASS = 'text-[15px] font-semibold leading-snug text-foreground'
const LINE_CLASS = 'text-[13px] leading-normal text-muted-foreground'

function Marks({ changed, unsaved }: { readonly changed?: boolean; readonly unsaved?: boolean }) {
  return (
    <>
      {changed && <StateChip tone="warning" testId="card-changed">{CHANGED}</StateChip>}
      {unsaved && <UnsavedChip />}
    </>
  )
}

function InstallChip() {
  return (
    <div className="flex">
      <StateChip tone="info" testId="install-chip">
        <Building2 className="h-3 w-3 shrink-0" aria-hidden="true" />
        {FOR_THE_WHOLE_INSTALL}
      </StateChip>
    </div>
  )
}

/** The header of a card that stays open: title, marks, its line. */
function StaticHeader({ title, description, changed, unsaved }: Omit<CardContent, 'children'>) {
  return (
    <div className="flex flex-col gap-[3px] pb-1">
      <div className="flex flex-wrap items-center gap-2">
        <h2 className={cn('m-0', TITLE_CLASS)}>{title}</h2>
        <Marks changed={changed} unsaved={unsaved} />
      </div>
      {description && <p className={cn('m-0', LINE_CLASS)}>{description}</p>}
    </div>
  )
}

interface ToggleHeaderProps extends Omit<CardContent, 'children'> {
  readonly open: boolean
  readonly summary?: ReactNode
  readonly bodyId: string
  readonly onToggle: () => void
}

/** The header of a card that opens: a button with the title, the marks, and the summary or the line. */
function ToggleHeader({ title, description, changed, unsaved, open, summary, bodyId, onToggle }: ToggleHeaderProps) {
  const Chevron = open ? ChevronDown : ChevronRight
  const line = open ? description : summary
  return (
    <h2 className="m-0">
      <button
        type="button"
        aria-expanded={open}
        aria-controls={bodyId}
        onClick={onToggle}
        className={cn('flex w-full items-start gap-3 rounded-md bg-transparent p-0 text-left text-foreground', FOCUS_RING)}
      >
        <span className="flex pt-0.5"><Chevron className="h-4 w-4 shrink-0 text-muted-foreground" aria-hidden="true" /></span>
        <span className="flex min-w-0 flex-1 flex-col gap-1">
          <span className="flex flex-wrap items-center gap-2">
            <span className={TITLE_CLASS}>{title}</span>
            <Marks changed={changed} unsaved={unsaved} />
          </span>
          {line && (
            <span data-testid={open ? undefined : 'card-summary'} className={open ? LINE_CLASS : 'text-[13px] leading-normal text-foreground'}>
              {line}
            </span>
          )}
        </span>
      </button>
    </h2>
  )
}

const ROWS_CLASS = 'flex-col divide-y divide-border/60'

function CardFrame({ card, install }: { readonly card: SettingsCardProps; readonly install: boolean }) {
  const bodyId = useId()
  const { title, description, changed, unsaved } = card
  const toggle = card.alwaysOpen === true ? null : { open: card.open, onOpenChange: card.onOpenChange, summary: card.summary }
  return (
    <section
      data-testid={card.testId}
      className={cn(
        'flex flex-col gap-1 rounded-lg border bg-card',
        install ? 'border-info/50' : 'border-border',
        toggle === null ? 'px-6 pb-2 pt-5' : 'px-6 py-4',
      )}
    >
      {install && <InstallChip />}
      {toggle === null ? (
        <>
          <StaticHeader title={title} description={description} changed={changed} unsaved={unsaved} />
          <div className={cn('flex', ROWS_CLASS)}>{card.children}</div>
        </>
      ) : (
        <>
          <ToggleHeader
            title={title} description={description} changed={changed} unsaved={unsaved}
            open={toggle.open} summary={toggle.summary} bodyId={bodyId}
            onToggle={() => toggle.onOpenChange(!toggle.open)}
          />
          {/* Closed rows stay mounted, hidden, so what was typed in them is kept. */}
          <div id={bodyId} hidden={!toggle.open} className={cn(toggle.open ? 'flex' : 'hidden', ROWS_CLASS, 'pl-7 pt-2.5')}>
            {card.children}
          </div>
        </>
      )}
    </section>
  )
}

export function SettingsCard(props: SettingsCardProps) {
  return <CardFrame card={props} install={false} />
}

/** An operator's card on the same page as the workspace's setting (§4.9). */
export function InstallCard(props: SettingsCardProps) {
  return <CardFrame card={props} install />
}

export interface OpenCloseAllProps {
  readonly cards: Pick<CardState, 'openAll' | 'closeAll'>
}

/** "Open all" and "Close all", above a section's cards. */
export function OpenCloseAll({ cards }: OpenCloseAllProps) {
  const link = cn('rounded-sm text-[12.5px] font-medium leading-tight text-foreground underline underline-offset-[3px] hover:text-muted-foreground', FOCUS_RING)
  return (
    <div className="flex justify-end gap-4">
      <button type="button" className={link} onClick={cards.openAll}>{OPEN_ALL}</button>
      <button type="button" className={link} onClick={cards.closeAll}>{CLOSE_ALL}</button>
    </div>
  )
}
