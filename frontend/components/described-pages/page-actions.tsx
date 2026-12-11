'use client'

/**
 * PRD-300 §5.2 (US-221): the page's host for what its buttons raise. A `Button` raises its A2UI action; `PageSurface`
 * hands it here; this decides what happens. It acts on the four event names only and says one sentence for any other.
 *
 * Every address is built from the module's own ids and the record the address names, never from text in the message:
 *
 * - `open_page`: the module's page by its id (`pageHref`), keeping the record.
 * - `open_room`, `open_ticket`: what the server says this button opens for this viewer and record
 *   (`useModulePageOpens`, by the button's id), only when it is that kind.
 * - `record_action`: the module's declared action by its name. It asks first with the action's own sentence, in the
 *   shared alert dialog, then runs through the same route as before (`useRunModuleRecordAction`).
 */
import { useRouter } from 'next/navigation'
import { useCallback, useMemo, useState, type ReactNode } from 'react'
import { toast } from 'sonner'

import { DeleteConfirmation } from '@/components/shared'
import { useModulePageOpens } from '@/hooks/use-module-page-opens'
import { useRunModuleRecordAction } from '@/hooks/use-module-records'
import type { PageAction, PageActionListener } from '@/lib/a2ui/page-action'
import { componentOf } from '@/lib/dashboards/document'
import type { PageMessage } from '@/lib/dashboards/types'
import { pageHref } from '@/lib/described-pages/address'
import {
  ACTION_NEEDS_RECORD,
  ACTION_NOT_NOW,
  CANCEL,
  NOTHING_TO_OPEN,
  UNKNOWN_BUTTON_EVENT,
  UNREADABLE_RECORDS,
  actionConfirmSentence,
  actionDoneSentence,
  unknownActionSentence,
  unknownPageSentence,
} from '@/lib/described-pages/labels'
import { openHref } from '@/lib/described-pages/opens'
import { buttonActionOf, buttonEventOf, recordPartOf } from '@/lib/described-pages/record-parts'
import type { ButtonEvent, PageOpens, RecordActionView, RecordsAnswer } from '@/lib/described-pages/types'
import { actionOf } from '@/lib/described-pages/values'
import { themeErrorMessage } from '@/lib/theme-host/api'

import { useDescribedPage, type DescribedPageScope } from './scope'

/** An action waiting for the person to say yes: the action, the record and the button's label as the title. */
interface Asking {
  readonly action: RecordActionView
  readonly recordId: string
  readonly title: string
}

/** What the host does with one event: go somewhere, ask first, or say why not. */
export type PageStep =
  | { readonly kind: 'go'; readonly href: string }
  | { readonly kind: 'ask'; readonly asking: Asking }
  | { readonly kind: 'say'; readonly sentence: string }

/** What the host knows when an event arrives. */
export interface StepFacts {
  readonly message: PageMessage
  readonly pages: DescribedPageScope['pages']
  readonly records: RecordsAnswer | null
  readonly recordId: string | null
  readonly opens: PageOpens | undefined
}

const say = (sentence: string): PageStep => ({ kind: 'say', sentence })

/** The button's own label, as the message holds it, for the dialog's title. */
function labelOf(message: PageMessage, buttonId: string): string | null {
  const part = componentOf(message, buttonId)
  const button = part === undefined ? null : recordPartOf(part)
  return button?.component === 'Button' ? button.label : null
}

function actionStep(event: ButtonEvent, facts: StepFacts): PageStep {
  if (facts.records === null) return say(UNREADABLE_RECORDS)
  const action = actionOf(facts.records, event.value)
  if (action === undefined) return say(unknownActionSentence(event.value))
  if (facts.recordId === null) return say(ACTION_NEEDS_RECORD)
  if (!action.can_run || !facts.records.writable) return say(ACTION_NOT_NOW)
  const title = labelOf(facts.message, event.buttonId) ?? action.label
  return { kind: 'ask', asking: { action, recordId: facts.recordId, title } }
}

function openStep(event: ButtonEvent, facts: StepFacts): PageStep {
  const opened = facts.opens?.[event.buttonId]
  const fits = opened !== undefined && (event.name === 'open_room' ? 'room' in opened : 'ticket' in opened)
  return opened !== undefined && fits ? { kind: 'go', href: openHref(opened) } : say(NOTHING_TO_OPEN)
}

/** What the host does with an action a component raised. Pure: the hook below carries it out. */
export function stepFor(raised: PageAction, facts: StepFacts): PageStep {
  const event = buttonEventOf(raised)
  if (event === null) return say(UNKNOWN_BUTTON_EVENT)
  switch (event.name) {
    case 'open_page': {
      const href = pageHref(facts.pages, event.value, facts.recordId)
      return href === null ? say(unknownPageSentence(event.value)) : { kind: 'go', href }
    }
    case 'open_room':
    case 'open_ticket':
      return openStep(event, facts)
    case 'record_action':
      return actionStep(event, facts)
  }
}

/** True when a button of the page opens a room or a ticket: only then is the server asked what they open. */
export function hasTargetButtons(message: PageMessage): boolean {
  return message.createSurface.components.some((part) => {
    const name = part.component === 'Button' ? buttonActionOf(part.action)?.event.name : undefined
    return name === 'open_room' || name === 'open_ticket'
  })
}

function ActionConfirmation({ asking, onClose }: { asking: Asking; onClose: () => void }) {
  const { moduleId } = useDescribedPage()
  const run = useRunModuleRecordAction(moduleId)
  const { action, recordId, title } = asking
  const confirm = async () => {
    try {
      await run.mutateAsync({ type: action.type, recordId, action: action.name })
      toast.success(actionDoneSentence(action.label))
    } catch (error) {
      toast.error(themeErrorMessage(error))
      throw error
    }
  }
  return (
    <DeleteConfirmation
      open
      onOpenChange={(open) => !open && onClose()}
      title={title}
      description={action.confirm ?? actionConfirmSentence(action.label)}
      confirmLabel={action.label}
      cancelLabel={CANCEL}
      destructive={false}
      onConfirm={confirm}
    />
  )
}

export interface PageActionHost {
  readonly onAction: PageActionListener
  /** The sentence for the last event the host would not act on, or null. */
  readonly notice: string | null
  /** The dialog an action asks with, while it asks. */
  readonly confirmation: ReactNode
}

/** The host of one module page's actions, inside the page's scope. */
export function usePageActionHost(message: PageMessage): PageActionHost {
  const { moduleId, pageId, pages, records, recordId } = useDescribedPage()
  const router = useRouter()
  const targets = useMemo(() => hasTargetButtons(message), [message])
  const opens = useModulePageOpens(moduleId, pageId, targets ? recordId : null)
  const [asking, setAsking] = useState<Asking | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const onAction = useCallback<PageActionListener>(
    (raised) => {
      const step = stepFor(raised, { message, pages, records, recordId, opens: opens.data })
      setNotice(step.kind === 'say' ? step.sentence : null)
      if (step.kind === 'go') router.push(step.href)
      if (step.kind === 'ask') setAsking(step.asking)
    },
    [message, pages, records, recordId, opens.data, router],
  )
  const confirmation = asking === null ? null : <ActionConfirmation asking={asking} onClose={() => setAsking(null)} />
  return { onAction, notice, confirmation }
}
