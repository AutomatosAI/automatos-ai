'use client'

/**
 * PRD-300 D24 (editing in place) — the controls on a part's edit frame, in the look of the Command Center's Customize
 * (components/activity/widgets/command-centre-dashboard.tsx `WidgetFrameControls`): the drag handle, and a strip of
 * 10 px chips, the chosen one pressed (`aria-pressed`, `primary`): its width (Quarter, Third, Half, 2/3, Full) and a
 * bar chart's colours (One colour, Colour each bar); a chart's kind is a select of its own (./kind-select.tsx). Each
 * chip has its words; nothing rests on the colour.
 * Then the small buttons: Ask Auto and Remove ("More" is ./part-more.tsx).
 */
import { GripVertical, Sparkles, X } from 'lucide-react'
import type { DragEvent, RefObject } from 'react'

import { partAskAuto, partHandle, partRemove } from '@/lib/dashboards/labels-in-place'
import { cn } from '@/lib/utils'

/** What a drag carries, for a browser that starts no drag without it. */
const DRAG_TYPE = 'text/plain'
/** Where the pointer holds the frame's picture while it is dragged (px from its top left). */
const DRAG_HOLD = 16
const ICON = 'h-3.5 w-3.5'

/** A frame's small control: the Command Center's look (24 px, translucent, bordered). */
export const FRAME_TOOL =
  'inline-flex h-6 w-6 flex-none items-center justify-center rounded bg-background/80 text-muted-foreground backdrop-blur-sm border border-border/50 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring'

export interface ChipsProps<T extends string> {
  readonly label: string
  readonly choices: readonly T[]
  readonly words: Readonly<Record<T, string>>
  readonly value: T
  readonly onPick: (value: T) => void
}

export function Chips<T extends string>({ label, choices, words, value, onPick }: ChipsProps<T>) {
  return (
    <div role="group" aria-label={label}
      className="flex flex-wrap items-center justify-end gap-0.5 rounded-md border border-border/50 bg-background/80 p-0.5 text-[10px] backdrop-blur-sm">
      {choices.map((choice) => (
        <button key={choice} type="button" aria-pressed={choice === value}
          onClick={() => (choice === value ? undefined : onPick(choice))}
          className={cn(
            'rounded-sm px-1.5 py-0.5 font-medium transition-colors',
            choice === value ? 'bg-primary/20 text-primary' : 'text-muted-foreground hover:bg-secondary/50',
          )}>
          {words[choice]}
        </button>
      ))}
    </div>
  )
}

export interface DragHandleProps {
  readonly name: string
  /** The frame, drawn as the picture that is dragged. */
  readonly frame: RefObject<HTMLElement>
  readonly onStart: () => void
  readonly onEnd: () => void
}

export function DragHandle({ name, frame, onStart, onEnd }: DragHandleProps) {
  const start = (event: DragEvent<HTMLElement>) => {
    const transfer = event.dataTransfer as DataTransfer | null | undefined
    transfer?.setData(DRAG_TYPE, name)
    if (frame.current !== null) transfer?.setDragImage(frame.current, DRAG_HOLD, DRAG_HOLD)
    onStart()
  }
  return (
    <span role="img" draggable aria-label={partHandle(name)} title={partHandle(name)} onDragStart={start} onDragEnd={onEnd}
      className={cn(FRAME_TOOL, 'cursor-grab active:cursor-grabbing')}>
      <GripVertical aria-hidden className={ICON} />
    </span>
  )
}

export function AskAutoButton({ name, onAsk }: { name: string; onAsk: () => void }) {
  return (
    <button type="button" className={FRAME_TOOL} aria-label={partAskAuto(name)} title={partAskAuto(name)} onClick={onAsk}>
      <Sparkles aria-hidden className={ICON} />
    </button>
  )
}

export function RemoveButton({ name, onRemove }: { name: string; onRemove: () => void }) {
  return (
    <button type="button" className={cn(FRAME_TOOL, 'hover:text-destructive')} aria-label={partRemove(name)} title={partRemove(name)}
      onClick={onRemove}>
      <X aria-hidden className={ICON} />
    </button>
  )
}
