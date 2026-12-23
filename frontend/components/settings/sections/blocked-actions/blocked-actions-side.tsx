'use client'

/**
 * PRD-293 US-410 — the side column of Settings → Blocked actions: what is blocked now, set against the built-in
 * list the install came with (the row's default), who last saved it here and when, and "Reset this section" (US-108): a confirm that lists every
 * slug the reset blocks again or stops blocking and a box to tick, then the category's reset. Nothing here takes
 * part in the section's Save. Read-only, the facts only.
 */
import { SideCard } from '@/components/settings/parts/section-frame'
import { DangerAction } from '@/components/settings/parts/danger-action'
import type { ConfirmWords } from '@/components/settings/parts/confirm-with-tick'
import {
  FACTS_TITLE, RESET_CONFIRM, RESET_CONFIRM_TITLE, RESET_LINE, RESET_NOTE, RESET_TICK, RESET_TITLE, UNREADABLE_FACT,
  UNREADABLE_REPLACED, addedLine, blockedAgainLine, blockedNowLine, builtInLine, lastChangedLine, noLongerBlockedLine,
  resetIntro,
} from './copy'
import { addedToBuiltIn, builtInMissing, parseDeniedActions } from './deny-list'

interface ListFacts {
  /** The stored slugs; null when the stored value is unreadable. */
  readonly stored: string[] | null
  readonly builtIn: string[]
  readonly missing: string[]
  readonly added: string[]
}

function factsOf(raw: string | null, rawDefault: string | null): ListFacts {
  const stored = parseDeniedActions(raw)
  const builtIn = parseDeniedActions(rawDefault) ?? []
  return { stored, builtIn, missing: builtInMissing(stored, builtIn), added: addedToBuiltIn(stored, builtIn) }
}

/** What a reset changes, one line each; empty when the list already is the built-in one. */
function resetChanges(facts: ListFacts): string[] {
  const unreadable = facts.stored === null ? [UNREADABLE_REPLACED] : []
  return [...unreadable, ...facts.missing.map(blockedAgainLine), ...facts.added.map(noLongerBlockedLine)]
}

function resetWords(facts: ListFacts, changes: readonly string[]): ConfirmWords {
  return {
    title: RESET_CONFIRM_TITLE, intro: resetIntro(facts.builtIn.length), changes,
    note: RESET_NOTE, tickLabel: RESET_TICK, confirmLabel: RESET_CONFIRM,
  }
}

const FACT_LINE = 'm-0 text-[13px] leading-normal text-muted-foreground'

function Facts({ facts }: { readonly facts: ListFacts }) {
  if (facts.stored === null) return <p className="m-0 text-[13.5px] font-medium text-destructive">{UNREADABLE_FACT}</p>
  return (
    <>
      <p className="m-0 text-[13.5px] font-medium text-foreground">{blockedNowLine(facts.stored.length)}</p>
      <p className={FACT_LINE} data-testid="blocked-built-in">{builtInLine(facts.builtIn.length, facts.missing)}</p>
      <p className={FACT_LINE} data-testid="blocked-added">{addedLine(facts.added.length)}</p>
    </>
  )
}

/** Who last saved the list here and when; nothing when the read does not say. */
function LastChanged({ setAt, setBy }: { readonly setAt?: string | null; readonly setBy?: string | null }) {
  const line = lastChangedLine(setAt, setBy)
  return line === null ? null : <p className={FACT_LINE} data-testid="blocked-set-by">{line}</p>
}

export interface BlockedActionsSideProps {
  /** The row's stored value and its default (the built-in list). */
  readonly stored: string | null
  readonly builtIn: string | null
  /** When the list was last saved here, and by whom, as the read gives them. */
  readonly setAt?: string | null
  readonly setBy?: string | null
  readonly readOnly: boolean
  /** The category's reset; rejects when refused. */
  readonly onReset: () => Promise<void>
}

export function BlockedActionsSide({ stored, builtIn, setAt, setBy, readOnly, onReset }: BlockedActionsSideProps) {
  const facts = factsOf(stored, builtIn)
  const changes = resetChanges(facts)
  return (
    <>
      <SideCard title={FACTS_TITLE} testId="blocked-facts">
        <Facts facts={facts} />
        <LastChanged setAt={setAt} setBy={setBy} />
      </SideCard>
      {!readOnly && (
        <DangerAction
          title={RESET_TITLE} description={RESET_LINE} actionLabel={RESET_TITLE}
          confirm={resetWords(facts, changes)} onConfirm={onReset} disabled={changes.length === 0}
          testId="blocked-reset"
        />
      )}
    </>
  )
}
