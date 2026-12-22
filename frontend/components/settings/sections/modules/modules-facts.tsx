'use client'

/**
 * PRD-293 US-406 — the side column of the list: how many modules are on in this workspace, and who decides
 * (§4.10: an editor or viewer is told who can change it). Nothing here takes part in a save.
 */
import { SideCard } from '@/components/settings/parts/section-frame'
import { MEMBERS_SEE_ONLY } from '@/lib/modules/labels'
import type { ModuleRow } from '@/lib/modules/types'

import { IN_USE_TITLE, WHO_DECIDES_LINE, WHO_DECIDES_TITLE, inUseLine } from './copy'
import { countOn } from './module-groups'

const FACT_CLASS = 'm-0 text-[13px] leading-normal text-muted-foreground'

export interface ModulesFactsProps {
  readonly rows: readonly ModuleRow[]
  readonly readOnly: boolean
}

export function ModulesFacts({ rows, readOnly }: ModulesFactsProps) {
  return (
    <>
      {rows.length > 0 && (
        <SideCard title={IN_USE_TITLE} testId="modules-in-use">
          <p className="m-0 text-[13.5px] font-medium text-foreground">{inUseLine(countOn(rows), rows.length)}</p>
        </SideCard>
      )}
      <SideCard title={WHO_DECIDES_TITLE} testId="modules-who-decides">
        <p className={FACT_CLASS}>{WHO_DECIDES_LINE}</p>
        {readOnly && <p className="m-0 text-[13px] font-medium text-foreground">{MEMBERS_SEE_ONLY}</p>}
      </SideCard>
    </>
  )
}
