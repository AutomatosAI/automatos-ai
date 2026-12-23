'use client'

/**
 * PRD-291 §4.3 — the Persona tab: No persona, Predefined or Custom, saved by the page's one Save (the part
 * "Persona"). Until the agent's persona has loaded, or when that read failed, the tab draws no form and
 * registers no part. A viewer reads the choice and its prompt as text.
 *
 * PRD-307 — under both, "Versions and tests" opens the persona's history, its test cases and its drafts. After a
 * version went live there, the persona is read again: the agent then has its own.
 */
import { VersionsAndTests } from '@/components/prompts/versions-and-tests'
import { useAgentPage } from '../agent-page-context'
import { LoadFailed } from '@/components/shared/page/page-parts'
import { LOADING, LOAD_FAILED } from './persona/persona-copy'
import { PersonaForm } from './persona/persona-form'
import { PersonaReadView } from './persona/persona-read-view'
import { usePersonaReads } from './persona/use-persona-load'

const TAB_BODY = 'flex flex-col gap-6'

/** Takes the tab's `AgentTabProps` and reads none of them: nothing on it polls. */
export default function PersonaTab() {
  const { agentId, canEdit, refetch } = useAgentPage()
  const { load, list, retry } = usePersonaReads(agentId)

  if (load.state === 'loading') {
    return (
      <div className={TAB_BODY} data-testid="agent-tab-persona">
        <p role="status" className="text-sm text-muted-foreground">{LOADING}</p>
      </div>
    )
  }
  if (load.state === 'failed') {
    return (
      <div className={TAB_BODY} data-testid="agent-tab-persona">
        <LoadFailed message={LOAD_FAILED} onRetry={retry} />
      </div>
    )
  }
  const readAgain = () => { retry(); refetch() }
  return (
    <div className={TAB_BODY} data-testid="agent-tab-persona">
      {canEdit
        ? <PersonaForm agentId={agentId} read={load.read} list={list} refetch={refetch} onWordsLive={readAgain} />
        : (
          <>
            <PersonaReadView read={load.read} />
            <VersionsAndTests kind="agent_persona" target={String(agentId)} readOnly />
          </>
        )}
    </div>
  )
}
