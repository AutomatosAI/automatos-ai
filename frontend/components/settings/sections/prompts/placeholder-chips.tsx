'use client'

/**
 * PRD-294 §4.3, §4.8 — the names the code fills into the prompt, as chips under its text. When the server refused
 * a version, each name its sentence names is drawn in the error tone with the word "Refused" (a name the prompt
 * does not take is added as its own chip), and the server's sentence is said under them.
 */
import { cn } from '@/lib/utils'

import { NAMES_LABEL, NO_NAMES, REFUSED_WORD } from './copy'
import { namesIn } from './prompt-model'

const CHIP_CLASS = 'inline-flex h-[24px] items-center gap-1.5 rounded-full border px-2.5 font-mono text-[12px] text-foreground'
const RESTING = 'border-border bg-secondary'
const REFUSED = 'border-destructive/60 bg-destructive/15'

function token(name: string): string {
  return `{${name}}`
}

export interface PlaceholderChipsProps {
  /** null: the names are not said, only a refusal is (a workspace's own prompt, PRD-307). */
  readonly names: readonly string[] | null
  /** The server's sentence for the last refused save, or null. */
  readonly refused: string | null
}

function RefusedLine({ refused }: { readonly refused: string | null }) {
  if (!refused) return null
  return <p role="alert" className="m-0 text-[12.5px] text-destructive" data-testid="prompt-text-refused">{refused}</p>
}

export function PlaceholderChips({ names, refused }: PlaceholderChipsProps) {
  if (names === null) return <RefusedLine refused={refused} />
  const named = namesIn(refused)
  const shown = [...names, ...named.filter((name) => !names.includes(name))]
  return (
    <div className="flex flex-col gap-2" data-testid="prompt-names">
      <span className="text-[12.5px] font-medium text-muted-foreground">{NAMES_LABEL}</span>
      {shown.length === 0 && <span className="text-[12.5px] text-muted-foreground">{NO_NAMES}</span>}
      <ul className="m-0 flex list-none flex-wrap gap-1.5 p-0">
        {shown.map((name) => {
          const isRefused = named.includes(name)
          return (
            <li key={name} className={cn(CHIP_CLASS, isRefused ? REFUSED : RESTING)} data-testid={`prompt-name-${name}`} data-refused={isRefused}>
              {token(name)}
              {isRefused && <span className="font-sans text-[11px] font-medium">{REFUSED_WORD}</span>}
            </li>
          )
        })}
      </ul>
      <RefusedLine refused={refused} />
    </div>
  )
}
