'use client'

import { useId, useState, type ReactNode } from 'react'
import { Split } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { RUNS, SKIPPED, type Look } from '@/components/workflow-map/looks'
import { WorkflowMap } from '@/components/workflow-map/workflow-map'
import { useCasePath } from '@/hooks/use-workflows-api'
import type { CasePath, Picture, PictureCard } from '@/types/workflows'
import { ErrorNote } from '@/components/shared'
import { failureOf } from './say'

const SELECT = 'h-9 w-full rounded-md border border-input bg-background px-2 text-sm text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring'

function Questions({ way, onPick }: { way: CasePath; onPick: (path: string, value: unknown) => void }) {
  const form = useId()
  if (way.questions.length === 0) return <p className="text-sm text-muted-foreground">Every run takes the same way: nothing in this workflow depends on what a step finds.</p>
  return (
    <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
      {way.questions.map(({ path, label, values, taken }) => (
        <div key={path} className="space-y-1">
          <label htmlFor={`${form}-${path}`} className="text-sm text-foreground first-letter:uppercase">{label}</label>
          <select
            id={`${form}-${path}`} className={SELECT} value={values.findIndex((one) => JSON.stringify(one.value) === JSON.stringify(taken))}
            onChange={(event) => onPick(path, values[Number(event.target.value)].value)}
          >
            {values.map((one, at) => <option key={at} value={at}>{one.says}</option>)}
          </select>
        </div>
      ))}
    </div>
  )
}

function TransformPreviews({ way, picture }: { way: CasePath; picture: Picture }) {
  const previews = way.transformed ?? way.transforms ?? way.outputs
  if (!previews) return null
  const entries = Object.entries(previews)
  if (entries.length === 0) return null
  const titles = Object.fromEntries(picture.cards.map((card) => [card.id, card.title]))
  return (
    <div aria-label="Transform preview" className="space-y-2 border-t border-border pt-3">
      <p className="text-sm font-medium text-foreground">Transform preview</p>
      <div className="grid gap-2 sm:grid-cols-2">
        {entries.map(([stepId, values]) => (
          <div key={stepId} className="space-y-1 rounded-md border border-border bg-muted/40 p-2.5">
            <p className="text-xs font-medium text-foreground">{titles[stepId] ?? stepId}</p>
            <pre
              tabIndex={0}
              aria-label={`${titles[stepId] ?? stepId} output`}
              className="max-h-40 overflow-auto font-mono text-[11px] text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              {JSON.stringify(values, null, 2)}
            </pre>
          </div>
        ))}
      </div>
    </div>
  )
}

export interface PictureWithCasesProps {
  source: string
  picture: Picture
  look?: (card: PictureCard) => Look | undefined
  under?: (card: PictureCard) => ReactNode
  /** Drawn beside the "What if" button. */
  beside?: ReactNode
}

/** The picture, and "What if": pick what a step finds, and see which steps run then. Nothing is started. */
export function PictureWithCases({ source, picture, look, under, beside }: PictureWithCasesProps) {
  const [asking, setAsking] = useState(false)
  const [given, setGiven] = useState<Record<string, unknown>>({})
  const way = useCasePath(source, given, asking)
  const ran = asking && way.data ? new Set(way.data.ran) : null
  const cards = picture.cards.filter((card) => card.state !== 'gone')
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap gap-2">
        <Button size="sm" variant="outline" aria-expanded={asking} onClick={() => setAsking(!asking)}>
          <Split className="mr-1.5 h-4 w-4" aria-hidden="true" />{asking ? 'Close “What if”' : 'What if…'}
        </Button>
        {beside}
      </div>
      {asking && (
        <section aria-label="What if" className="space-y-3 rounded-xl border border-border bg-card p-4">
          <ErrorNote error={failureOf(way.error)} className="text-sm" />
          {way.data && <Questions way={way.data} onPick={(path, value) => setGiven({ ...given, [path]: value })} />}
          {ran && (
            <p role="status" className="text-sm text-muted-foreground">
              {cards.length === ran.size ? 'Then every step runs.' : `Then these are skipped: ${cards.filter((card) => !ran.has(card.id)).map((card) => `“${card.title}”`).join(', ')}.`}
            </p>
          )}
          {way.data && <TransformPreviews way={way.data} picture={picture} />}
        </section>
      )}
      <WorkflowMap picture={picture} look={ran ? (card) => (card.state === 'gone' ? look?.(card) : ran.has(card.id) ? RUNS : SKIPPED) : look} under={under} />
    </div>
  )
}
