'use client'

import { ErrorNote } from '@/components/shared'
import { Button } from '@/components/ui/button'
import type { PdlcApp } from '@/lib/api/pdlc'
import type { PdlcAppWords } from '@/lib/api/pdlc-words'
import { FRONT_BUTTON, SaidLine } from './front-parts'
import type { FirstCheck } from './use-first-check'

/** What to do first on an app's page: save the open form, say how it is tested, put its settings right, check it, or look at
 * a change that waits. `start`: nothing of that, so check or build something. */
export type LoudButton = 'save' | 'testing' | 'settings' | 'check' | 'changes' | 'start'

export interface LastCheckProps {
  readonly app: PdlcApp
  readonly words: PdlcAppWords | null
  readonly check: FirstCheck
  /** Opens the app's settings where its tests are set up. Null: this person can't change what is missing there. */
  readonly onSettings: (() => void) | null
  /** Which of its buttons is the page's one loud button, if it is here. */
  readonly loud: LoudButton
  /** This person may start one, and checks are switched on. */
  readonly canRun: boolean
}

/** Whether a check of the app's own main version can start. A server that doesn't say so yet offers the first one only. */
export function mayCheck({ app, words, check, canRun }: Pick<LastCheckProps, 'app' | 'words' | 'check' | 'canRun'>): boolean {
  if (!canRun || check.running || check.left || !words) return false
  return words.check_again ? words.check_again.may : words.state === 'not_checked' && Boolean(app.check_command)
}

/** Nothing is known about the app before its first check. */
export function isFirstCheck(app: PdlcApp, words: PdlcAppWords | null): boolean {
  return !app.main_baseline && words?.state === 'not_checked'
}

/** What a check on this page is doing now. */
function progress(app: PdlcApp, check: FirstCheck): string | null {
  if (check.running) return `The check of ${app.name} is running. It can take a few minutes, and you can leave this page.`
  return check.finished ? `The check of ${app.name} is finished.` : null
}

/** What failed the last time the app itself was checked, what to do about it, and the button that checks it again. */
export function LastCheck(props: LastCheckProps) {
  const { app, words, check, canRun, onSettings, loud } = props
  const failing = words?.failing ?? []
  const offered = mayCheck(props)
  const isFirst = isFirstCheck(app, words)
  // How it is tested has its own part above this one, which says who has to do what about it.
  const fix = app.check_command ? words?.fix : null
  // Without something to put right there is nothing to explain: a check that runs already is in the page's first line.
  const whyNot = canRun && fix && words?.check_again?.may === false ? words.check_again.why_not : null
  const lost = !check.running ? check.left : null
  const isEmpty = failing.length === 0 && !fix && !check.error && !lost && !offered && !whyNot
  return (
    <>
      <SaidLine>{progress(app, check)}</SaidLine>
      {!isEmpty && (
        <section aria-label="The last check" className="flex flex-col gap-3.5">
          {failing.length > 0 && (
            <div>
              <h2 className="!font-sans text-[15px] font-semibold tracking-normal">What failed</h2>
              <ul className="mt-1 list-disc break-words pl-5">{failing.map((name) => <li key={name}>{name}</li>)}</ul>
            </div>
          )}
          {fix && <p>{fix}</p>}
          {fix && onSettings && (
            <Button type="button" variant={loud === 'settings' ? 'default' : 'outline'} className={`${FRONT_BUTTON} self-start`} onClick={onSettings}>Open the app&apos;s settings</Button>
          )}
          <ErrorNote error={check.error} className="text-sm" />
          {lost && (
            <div className="flex flex-wrap items-center gap-4">
              <p>The check was still running when we last looked.</p>
              <Button type="button" variant="outline" className={FRONT_BUTTON} onClick={() => void check.start({ run: lost })}>Look again</Button>
            </div>
          )}
          {offered && (
            <Button type="button" variant={loud === 'check' ? 'default' : 'outline'} className={`${FRONT_BUTTON} self-start`} onClick={() => void check.start()}>
              {isFirst ? 'Run the first check' : 'Check again'}
            </Button>
          )}
          {whyNot && <p className="text-muted-foreground">{whyNot}</p>}
        </section>
      )}
    </>
  )
}
