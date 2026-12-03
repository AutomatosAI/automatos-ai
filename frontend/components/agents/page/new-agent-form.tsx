'use client'

/**
 * PRD-291 §4.6 (US-107), §4.9a, D15, O4 — the New agent form, in place of the tabs at `/agents/new`: the main
 * column holds Agent name (required), Description and Tags; the side column holds Category (required) and the
 * Runtime choice where session mode is on. Create agent and any error line come after both columns, last in
 * reading order at every width. The agent opens on General with every tab available.
 *
 * It sits inside the page's `DraftProvider` and `LeaveGuard` (so `useDraftPart` and `useLeaveNavigate`
 * work), but outside any open agent: `useAgentPage()` and `useSettingsDraft()` are not available here.
 * A viewer is not offered the form (§4.7, US-108).
 */
import Link from 'next/link'
import { Loader2, Lock, Plus } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { ROSTER_HREF } from '@/lib/agents/agent-address'
import { BACK_TO_ROSTER, READ_ONLY } from './agent-page-copy'
import { TabColumns } from './tab-layout'
import { CategoryPicker } from './new-agent/category-picker'
import {
  CANCEL, CREATE_AGENT, CREATING, NEW_AGENT_INTRO, NEW_AGENT_TITLE, OPENS_ON_GENERAL, REQUIRED_MESSAGES,
} from './new-agent/new-agent-copy'
import { NewAgentFields, RuntimeChoice } from './new-agent/new-agent-fields'
import { useNewAgent } from './new-agent/use-new-agent'

export interface NewAgentFormProps {
  /** False for a workspace viewer, who may not create an agent. */
  readonly canEdit: boolean
}

function NewAgentHeader() {
  return (
    <header className="flex gap-4 border-b border-border pb-5">
      <span className="grid h-[52px] w-[52px] shrink-0 place-items-center rounded-xl bg-muted" aria-hidden="true">
        <Plus className="h-[22px] w-[22px] text-foreground" />
      </span>
      <div className="flex flex-col gap-1.5">
        <h1 className="font-serif text-[28px] font-medium leading-tight text-foreground">{NEW_AGENT_TITLE}</h1>
        <p className="text-xs text-muted-foreground">{NEW_AGENT_INTRO}</p>
      </div>
    </header>
  )
}

function ViewerLine() {
  return (
    <div role="status" data-testid="new-agent-read-only"
      className="flex flex-wrap items-center gap-2.5 rounded-lg border border-info/40 bg-info/10 px-3.5 py-2.5 text-sm text-foreground">
      <Lock className="h-4 w-4 shrink-0 text-info" aria-hidden="true" />
      {READ_ONLY}
      <Link href={ROSTER_HREF} className="font-medium underline underline-offset-2">{BACK_TO_ROSTER}</Link>
    </div>
  )
}

function CreatingForm() {
  const form = useNewAgent()
  const { values, missing, creating, refusal, setValue } = form
  const errorOf = (field: 'category' | 'name') => (missing.includes(field) ? REQUIRED_MESSAGES[field] : null)
  return (
    <form noValidate className="flex flex-col gap-6 pt-7" data-testid="new-agent-form"
      onSubmit={(event) => { event.preventDefault(); void form.submit() }}>
      <TabColumns
        sideWidth="narrow"
        main={<NewAgentFields values={values} nameError={errorOf('name')} setValue={setValue} />}
        side={(
          <>
            <CategoryPicker value={values.category} error={errorOf('category')} onChange={(category) => setValue('category', category)} />
            {form.sessionModeOn === true && <RuntimeChoice value={values.runtime} onChange={(runtime) => setValue('runtime', runtime)} />}
          </>
        )}
      />
      {refusal && <p role="alert" data-testid="new-agent-refusal" className="text-sm text-destructive">{refusal}</p>}
      <div className="flex flex-wrap items-center gap-3">
        <Button type="submit" disabled={creating}>
          {creating && <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" />}
          {creating ? CREATING : CREATE_AGENT}
        </Button>
        <Button asChild variant="outline"><Link href={ROSTER_HREF}>{CANCEL}</Link></Button>
        <span className="text-xs text-muted-foreground">{OPENS_ON_GENERAL}</span>
      </div>
    </form>
  )
}

export function NewAgentForm({ canEdit }: NewAgentFormProps) {
  return (
    <div className="flex flex-col gap-4" data-testid="new-agent" data-can-edit={String(canEdit)}>
      <NewAgentHeader />
      {canEdit ? <CreatingForm /> : <ViewerLine />}
    </div>
  )
}
