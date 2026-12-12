'use client'

/**
 * PRD-300, the "Tell Auto" bar (A1, A5, A6, A9) — the dock pinned to the bottom of a dashboard (open, or new and being
 * described): what the screen docks above the rest (the save band and its note), "Earlier" when opened, the answer
 * card for the latest exchange, the example chips (not while Auto works or a change is open), and the bar. One per dashboard; centred, at
 * most 840 wide, with a fade of the page's surface above it. It is `sticky` at the bottom of the page's column, so the
 * dashboard scrolls under it and its last tiles end above it: the dock takes its own height in the flow, which is
 * the bottom padding the design asks for. On a phone it spans the width and the chips scroll sideways.
 */
import { useState, type ReactNode } from 'react'

import type { TileMark } from '@/components/dashboards/tiles/tile-context'
import { TELL_AUTO_REGION } from '@/lib/dashboards/labels-tell-auto'

import { AnswerCard } from './answer-card'
import { EXAMPLE_CHIP } from './bar-look'
import { EarlierList } from './earlier-list'
import type { ExampleChips } from './example-chips'
import { earlierOf } from './exchanges'
import { TellAutoBar } from './tell-auto-bar'
import type { Attached } from './use-attached'
import type { Sentences } from './use-sentences'

export interface TellAutoDockProps {
  readonly sentences: Sentences
  readonly attached: Attached
  readonly labelOf: (id: string) => string
  readonly chips: ExampleChips
  /** The marks the open change's tiles carry, for the card's legend. */
  readonly legend: readonly TileMark[]
  /** "Attach a tile" is offered: there are tiles to attach. */
  readonly canAttach: boolean
  readonly onSend: (sentence: string) => void
  /** Docked above the rest: the save band, its note, a refusal. */
  readonly above?: ReactNode
}

function ChipRow({ chips, onChoose }: { chips: ExampleChips; onChoose: (sentence: string) => void }) {
  if (chips.sentences.length === 0) return null
  return (
    <div role="group" aria-label={chips.label} className="flex items-center gap-2 overflow-x-auto pb-0.5" data-testid="example-chips">
      <span className="flex-none text-[12px] text-muted-foreground">{chips.label}</span>
      {chips.sentences.map((sentence) => (
        <button key={sentence} type="button" className={EXAMPLE_CHIP} onClick={() => onChoose(sentence)}>
          {sentence}
        </button>
      ))}
    </div>
  )
}

function DockCard({ sentences, legend, onSend }: Pick<TellAutoDockProps, 'sentences' | 'legend' | 'onSend'>) {
  const { card, field } = sentences
  if (card === null) return null
  return (
    <AnswerCard
      exchange={card}
      doing={sentences.turn.doing}
      legend={legend}
      onKeep={() => sentences.keep()}
      onUndo={sentences.undo}
      onDismiss={sentences.dismiss}
      onTryAgain={() => onSend(field.text.trim() === '' ? card.sentence : field.text.trim())}
      onEditSentence={() => {
        field.put(card.sentence, true)
        sentences.dismiss()
      }}
    />
  )
}

export function TellAutoDock(props: TellAutoDockProps) {
  const { sentences, attached, labelOf, chips, canAttach, onSend, above } = props
  const [earlierOpen, setEarlierOpen] = useState(false)
  const earlier = earlierOf(sentences.exchanges)
  const running = sentences.turn.running
  // Ideas while the person chooses what to say: not while Auto works or a change waits for Keep or Undo.
  const showChips = !running && sentences.open === null
  return (
    <div
      role="region"
      aria-label={TELL_AUTO_REGION}
      className="pointer-events-none sticky bottom-0 z-20 bg-gradient-to-t from-background via-background to-transparent pb-3 pt-10 sm:px-10 sm:pb-6"
      data-testid="tell-auto-dock"
    >
      <div className="pointer-events-auto mx-auto flex w-full max-w-[840px] flex-col gap-2.5">
        {above}
        {earlierOpen && earlier.length > 0 && (
          <EarlierList
            exchanges={earlier}
            onChoose={(sentence) => {
              sentences.field.put(sentence, true)
              setEarlierOpen(false)
            }}
          />
        )}
        <DockCard sentences={sentences} legend={props.legend} onSend={onSend} />
        {showChips && <ChipRow chips={chips} onChoose={(sentence) => sentences.field.put(sentence)} />}
        <TellAutoBar
          field={sentences.field}
          running={running}
          changeOpen={sentences.open !== null}
          attached={attached.ids.map((id) => ({ id, label: labelOf(id) }))}
          picking={attached.picking}
          earlier={earlier.length}
          earlierOpen={earlierOpen}
          onEarlier={() => setEarlierOpen((open) => !open)}
          onAttach={canAttach ? () => attached.setPicking(!attached.picking) : undefined}
          onDetach={attached.detach}
          onDetachLast={attached.detachLast}
          onSend={onSend}
          onStop={sentences.turn.stop}
        />
      </div>
    </div>
  )
}
