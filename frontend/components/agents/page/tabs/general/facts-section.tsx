'use client'

/**
 * PRD-290 §4.3 — Facts, read-only, moved from the Details popup's Overview: Type, Created, Last updated, and
 * the agent id with Copy (the public id when the agent has one, as Details copied it). Copy works for a viewer.
 */
import { Copy } from 'lucide-react'
import { toast } from 'sonner'

import { Button } from '@/components/ui/button'
import type { PageAgent } from '../../agent-page-types'
import { SECTION_HEADING } from '../../tab-parts'
import * as copy from './general-copy'
import { agentTypeWord, copiedAgentId, factDate, shownAgentId } from './general-model'

async function copyText(value: string): Promise<void> {
  if (typeof navigator === 'undefined' || !navigator.clipboard) throw new Error('The clipboard is not available')
  await navigator.clipboard.writeText(value)
}

function Fact({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <dt className="text-xs text-muted-foreground">{label}</dt>
      <dd className="mt-1 text-sm text-foreground">{value}</dd>
    </div>
  )
}

export function FactsSection({ agent }: { agent: PageAgent }) {
  const onCopy = async () => {
    try {
      await copyText(copiedAgentId(agent))
      toast.success(copy.ID_COPIED)
    } catch (error) {
      console.error('Copying the agent ID failed:', error)
      toast.error(copy.ID_NOT_COPIED)
    }
  }
  return (
    <section className="flex flex-col gap-4" aria-labelledby="agent-general-facts">
      <h2 id="agent-general-facts" className={SECTION_HEADING}>{copy.FACTS_HEADING}</h2>
      <dl data-testid="agent-facts" className="m-0 grid grid-cols-1 gap-4 rounded-md border border-border bg-card px-5 py-4 sm:grid-cols-3">
        <Fact label={copy.TYPE_LABEL} value={agentTypeWord(agent.agent_type)} />
        <Fact label={copy.CREATED_LABEL} value={factDate(agent.created_at)} />
        <Fact label={copy.UPDATED_LABEL} value={factDate(agent.updated_at)} />
        <div className="col-span-full flex flex-wrap items-center gap-3 border-t border-border pt-3.5">
          <dt className="text-xs text-muted-foreground">{copy.AGENT_ID_LABEL}</dt>
          <dd className="m-0 break-all font-mono text-[13px] text-foreground" data-testid="agent-id">{shownAgentId(agent)}</dd>
          <Button type="button" variant="outline" size="sm" className="h-7 px-2.5 text-xs" aria-label={copy.COPY_ID_LABEL} onClick={() => { void onCopy() }}>
            <Copy className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
            {copy.COPY}
          </Button>
        </div>
      </dl>
    </section>
  )
}
