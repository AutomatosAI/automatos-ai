'use client'

/**
 * PRD-293 US-406 — the side column of an opened module: its facts (publisher, version, whether its package was
 * reviewed, its key's prefix while it has one), then, for a workspace manager and a module that keeps records,
 * its records' export and, at the foot, the owner's delete.
 */
import { RevokePreviousKey } from '@/components/settings/modules/revoke-previous-key'
import { SideCard } from '@/components/settings/parts/section-frame'
import { NOT_REVIEWED, previousKeyStatusLine } from '@/lib/modules/labels'
import type { ModuleRow } from '@/lib/modules/types'

import {
  FACTS_TITLE,
  KEY_LABEL,
  NO_KEY,
  PREVIOUS_KEY_LABEL,
  PUBLISHER_LABEL,
  REVIEWED,
  REVIEW_LABEL,
  VERSION_LABEL,
} from './copy'
import { keepsRecords } from './module-groups'
import { ModuleRecords } from './module-records'

function Fact({ label, value }: { readonly label: string; readonly value: string }) {
  return (
    <div className="flex flex-col gap-0.5">
      <dt className="text-[12px] text-muted-foreground">{label}</dt>
      <dd className="m-0 break-words text-[13.5px] font-medium text-foreground">{value}</dd>
    </div>
  )
}

export interface ModuleOpenSideProps {
  readonly row: ModuleRow
  readonly readOnly: boolean
}

export function ModuleOpenSide({ row, readOnly }: ModuleOpenSideProps) {
  return (
    <>
      <SideCard title={FACTS_TITLE} testId="module-facts">
        <dl className="m-0 flex flex-col gap-2.5">
          <Fact label={PUBLISHER_LABEL} value={row.publisher} />
          <Fact label={VERSION_LABEL} value={row.version} />
          <Fact label={REVIEW_LABEL} value={row.reviewed ? REVIEWED : NOT_REVIEWED} />
          {!readOnly && <Fact label={KEY_LABEL} value={row.key?.prefix ?? NO_KEY} />}
          {!readOnly && row.key?.previous && (
            <div className="flex flex-col gap-1.5" data-testid="module-previous-key">
              <Fact label={PREVIOUS_KEY_LABEL} value={row.key.previous.prefix} />
              <p className="m-0 text-[12px] text-muted-foreground">
                {previousKeyStatusLine(row.key.previous.expires_at)}
              </p>
              <div className="pt-0.5">
                <RevokePreviousKey row={row} />
              </div>
            </div>
          )}
        </dl>
      </SideCard>
      {!readOnly && keepsRecords(row) && <ModuleRecords row={row} />}
    </>
  )
}
