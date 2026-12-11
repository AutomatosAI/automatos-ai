'use client'

/**
 * PRD-300 §5.13 (US-214) — changing one tile by saying, in the panel at the side (the design's way B), opened by the
 * tile's menu "Change": the tile's name and its line (what it is and where it comes from, as its source line says),
 * "What should change?" with Send, the quick choices (Weekly, Monthly, As a table, Remove), Auto's answer, and the
 * note that Auto changes how the tile asks and draws and never sees the figures. On a narrow screen it is a sheet.
 *
 * What goes to Auto from here is the sentence, with the dashboard's and the tile's names (the page writes it).
 * Remove changes the document here, by Data's edit; it is then an unsaved change like any other.
 */
import { useState } from 'react'
import { Trash2, X } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { Sheet, SheetContent, SheetDescription, SheetTitle } from '@/components/ui/sheet'
import { BAR_BUTTON, BAR_ICON } from '@/components/dashboards/open/bar-button'
import type { TileFacts } from '@/components/dashboards/tiles/components-page/tile-lookup'
import { sourceLineOf } from '@/components/dashboards/tiles/source-line'
import { useIsTabletOrBelow } from '@/hooks/use-mobile'
import {
  AUTO,
  CHANGE_A_TILE,
  CHANGE_EXAMPLE,
  CHANGING_A_TILE,
  CLOSE,
  PART_WORDS,
  QUICK_REMOVE,
  QUICK_SENTENCES,
  TILE_CHANGE_NOTE,
  WHAT_SHOULD_CHANGE,
  SEND,
  tileLine,
} from '@/lib/dashboards/labels'

import { DescribeBox } from './describe-box'
import { WorkingLine } from './draft-parts'

export interface TilePanelProps {
  readonly facts: TileFacts
  readonly running: boolean
  readonly doing: string | null
  /** Auto's answer to the last sentence sent from the panel, or null. */
  readonly answer: string | null
  readonly onSend: (sentence: string) => void
  readonly onStop: () => void
  readonly onRemove: () => void
  readonly onClose: () => void
}

const QUICK = 'h-7 rounded-md border border-border bg-card px-2.5 text-[12px] text-foreground hover:bg-secondary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-50'

/** "Chart · Shop · List orders · refreshes hourly": what the tile is, and its source line. */
export function panelLine(facts: TileFacts, now: Date): string {
  const kind = PART_WORDS[facts.kind]
  return facts.feed === undefined ? kind : tileLine([kind, sourceLineOf(facts.feed, now)])
}

function PanelBody({ facts, running, doing, answer, onSend, onStop, onRemove }: Omit<TilePanelProps, 'onClose'>) {
  const [sentence, setSentence] = useState('')
  const send = (text: string) => {
    setSentence('')
    onSend(text)
  }
  return (
    <div className="flex flex-col gap-3.5">
      <DescribeBox slim label={WHAT_SHOULD_CHANGE} placeholder={CHANGE_EXAMPLE} action={SEND} running={running} sentence={sentence} onSentence={setSentence} onSend={send} onStop={onStop} />
      <div className="flex flex-wrap gap-1.5">
        {Object.values(QUICK_SENTENCES).map((quick) => (
          <button key={quick.label} type="button" className={QUICK} disabled={running} onClick={() => onSend(quick.sentence)}>
            {quick.label}
          </button>
        ))}
        <button type="button" className={`${QUICK} inline-flex items-center gap-1.5 text-destructive`} disabled={running} onClick={onRemove}>
          <Trash2 aria-hidden className={BAR_ICON} />
          {QUICK_REMOVE}
        </button>
      </div>
      {running && <WorkingLine doing={doing} />}
      {answer !== null && (
        <div className="border-t border-border pt-3.5 text-[13px]" data-testid="panel-answer">
          <p className="mb-1 font-mono text-[10.5px] uppercase tracking-[0.08em] text-muted-foreground">{AUTO}</p>
          <p className="whitespace-pre-line">{answer}</p>
        </div>
      )}
      <p className="font-mono text-[10.5px] leading-normal text-muted-foreground">{TILE_CHANGE_NOTE}</p>
    </div>
  )
}

function Heading({ facts }: { facts: TileFacts }) {
  return (
    <>
      <h2 className="font-serif text-[21px] font-medium">{facts.label}</h2>
      <p className="font-mono text-[10.5px] text-muted-foreground">{panelLine(facts, new Date())}</p>
    </>
  )
}

export function TilePanel(props: TilePanelProps) {
  const narrow = useIsTabletOrBelow()
  const { facts, onClose } = props
  if (narrow) {
    return (
      <Sheet open onOpenChange={(open) => (open ? undefined : onClose())}>
        <SheetContent side="bottom" className="flex max-h-[85vh] flex-col gap-3 overflow-y-auto" aria-label={CHANGE_A_TILE}>
          <SheetTitle className="font-serif text-[21px] font-medium">{facts.label}</SheetTitle>
          <SheetDescription className="font-mono text-[10.5px]">{panelLine(facts, new Date())}</SheetDescription>
          <PanelBody {...props} />
        </SheetContent>
      </Sheet>
    )
  }
  return (
    <aside aria-label={CHANGE_A_TILE} className="flex w-[380px] flex-none flex-col gap-3.5 self-start rounded-xl border border-border bg-card p-5" data-testid="tile-panel">
      <div className="flex items-center gap-2">
        <p className="flex-1 font-mono text-[10.5px] uppercase tracking-[0.1em] text-muted-foreground">{CHANGING_A_TILE}</p>
        <Button type="button" size="icon" variant="ghost" className={`${BAR_BUTTON} w-7 px-0`} aria-label={CLOSE} onClick={onClose}>
          <X aria-hidden className={BAR_ICON} />
        </Button>
      </div>
      <Heading facts={facts} />
      <PanelBody {...props} />
    </aside>
  )
}
