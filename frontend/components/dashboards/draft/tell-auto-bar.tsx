'use client'

/**
 * PRD-300, the "Tell Auto" bar (A1, A4, A8, A9) — the bar itself, as the design's anatomy draws it: the tiles attached
 * (a chip each, with its remove button), the field (1 to 6 lines, then it scrolls), and the footer row: "Earlier · N",
 * "Attach a tile", the hint, and Send, which is Stop while Auto works.
 *
 * Keys, as the design's interaction notes say: Enter sends, Shift+Enter adds a line; Escape stops while Auto works,
 * else closes Earlier, else leaves the field; Backspace at the start of the field detaches the last tile. Every icon
 * button has a label.
 */
import { useEffect, type KeyboardEvent } from 'react'
import { ArrowUp, History, Paperclip, Square, X } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { SEND, STOP } from '@/lib/dashboards/labels'
import {
  ATTACH_A_TILE,
  PICK_A_TILE,
  SEND_HINT,
  STOP_HINT,
  TELL_AUTO,
  TELL_AUTO_NEXT,
  detachTile,
  earlierCount,
} from '@/lib/dashboards/labels-tell-auto'
import { cn } from '@/lib/utils'

import { BAR_CONTROL, BAR_ICON_SIZE, QUIET_CONTROL, TILE_CHIP } from './bar-look'
import type { Field } from './use-field'

export interface NamedTile {
  readonly id: string
  readonly label: string
}

export interface TellAutoBarProps {
  readonly field: Field
  readonly running: boolean
  /** A change is open: the next sentence keeps it first, and the placeholder says so. */
  readonly changeOpen: boolean
  readonly attached: readonly NamedTile[]
  readonly picking: boolean
  readonly earlier: number
  readonly earlierOpen: boolean
  readonly onEarlier: () => void
  /** Toggles "Attach a tile"; none where there is no tile to attach. */
  readonly onAttach?: () => void
  readonly onDetach: (id: string) => void
  readonly onDetachLast: () => boolean
  readonly onSend: (sentence: string) => void
  readonly onStop: () => void
}

const MAX_FIELD_PX = 6 * 22
const ENTER = 'Enter'
const ESCAPE = 'Escape'
const BACKSPACE = 'Backspace'

function placeholderOf(props: TellAutoBarProps): string {
  if (props.picking) return PICK_A_TILE
  return props.changeOpen ? TELL_AUTO_NEXT : TELL_AUTO
}

/** Grows the field with its text, up to six lines. */
function useGrowing(field: Field) {
  useEffect(() => {
    const box = field.ref.current
    if (box === null) return
    box.style.height = 'auto'
    box.style.height = `${Math.min(box.scrollHeight, MAX_FIELD_PX)}px`
  }, [field.ref, field.text])
}

function keyHandler(props: TellAutoBarProps) {
  const { field, running, earlierOpen, attached } = props
  return (event: KeyboardEvent<HTMLTextAreaElement>) => {
    const box = event.currentTarget
    if (event.key === ENTER && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault()
      if (!running && field.text.trim() !== '') props.onSend(field.text.trim())
    } else if (event.key === ESCAPE) {
      event.preventDefault()
      if (running) props.onStop()
      else if (earlierOpen) props.onEarlier()
      else box.blur()
    } else if (event.key === BACKSPACE && attached.length > 0 && box.selectionStart === 0 && box.selectionEnd === 0) {
      if (props.onDetachLast()) event.preventDefault()
    }
  }
}

function TileChips({ attached, onDetach }: Pick<TellAutoBarProps, 'attached' | 'onDetach'>) {
  if (attached.length === 0) return null
  return (
    <ul className="flex flex-wrap gap-1.5" data-testid="attached-tiles">
      {attached.map((tile) => (
        <li key={tile.id} className={TILE_CHIP}>
          <span className="truncate">{tile.label}</span>
          <button type="button" aria-label={detachTile(tile.label)} onClick={() => onDetach(tile.id)} className="inline-flex h-9 w-9 items-center justify-center rounded-md text-muted-foreground hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring sm:h-6 sm:w-6">
            <X aria-hidden className="h-3.5 w-3.5" />
          </button>
        </li>
      ))}
    </ul>
  )
}

function SendOrStop({ running, ready, onSend, onStop }: { running: boolean; ready: boolean; onSend: () => void; onStop: () => void }) {
  if (running) {
    return (
      <Button type="button" variant="outline" className={BAR_CONTROL} onClick={onStop}>
        <Square aria-hidden className={BAR_ICON_SIZE} />
        {STOP}
      </Button>
    )
  }
  return (
    <Button type="button" className={cn(BAR_CONTROL, 'bg-accent text-accent-foreground hover:bg-accent/90')} disabled={!ready} onClick={onSend}>
      <ArrowUp aria-hidden className={BAR_ICON_SIZE} />
      {SEND}
    </Button>
  )
}

function Footer(props: TellAutoBarProps) {
  const { running, field, earlier, earlierOpen, picking, onAttach } = props
  return (
    <div className="flex min-h-9 flex-wrap items-center gap-x-2.5 gap-y-1">
      {earlier > 0 && (
        <button type="button" className={QUIET_CONTROL} aria-expanded={earlierOpen} onClick={props.onEarlier}>
          <History aria-hidden className={BAR_ICON_SIZE} />
          {earlierCount(earlier)}
        </button>
      )}
      {onAttach !== undefined && (
        <button type="button" className={QUIET_CONTROL} aria-pressed={picking} onClick={onAttach}>
          <Paperclip aria-hidden className={BAR_ICON_SIZE} />
          {ATTACH_A_TILE}
        </button>
      )}
      <span className="ml-auto hidden text-[12px] text-muted-foreground sm:inline">{running ? STOP_HINT : SEND_HINT}</span>
      <SendOrStop running={running} ready={field.text.trim() !== ''} onSend={() => props.onSend(field.text.trim())} onStop={props.onStop} />
    </div>
  )
}

export function TellAutoBar(props: TellAutoBarProps) {
  const { field, attached, onDetach } = props
  useGrowing(field)
  return (
    <div
      className="flex flex-col gap-1.5 rounded-2xl border border-foreground/25 bg-card pb-2.5 pl-4 pr-3 pt-3 shadow-md focus-within:ring-2 focus-within:ring-ring"
      data-testid="tell-auto-bar"
    >
      <TileChips attached={attached} onDetach={onDetach} />
      <textarea
        ref={field.ref}
        rows={1}
        value={field.text}
        aria-label={TELL_AUTO}
        placeholder={placeholderOf(props)}
        onChange={(event) => field.setText(event.target.value)}
        onKeyDown={keyHandler(props)}
        className="min-h-[22px] w-full resize-none overflow-y-auto border-0 bg-transparent p-0 text-[15px] leading-[22px] text-foreground shadow-none outline-none placeholder:text-muted-foreground"
      />
      <Footer {...props} />
    </div>
  )
}
