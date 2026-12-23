'use client'

/**
 * PRD-293 US-407, D17 — the side column of an opened credential: its facts and last test, what uses it where
 * the read says, the audit log link, and Delete as a `DangerAction` at the foot. Nothing here takes part in Save.
 */
import Link from 'next/link'

import { SideCard } from '@/components/settings/parts/section-frame'
import { setWhenLine } from '@/components/settings/parts/parts-copy'
import { AuditLogLink } from '@/components/settings/shell/audit-log-link'

import {
  AUDIT_TITLE, FACTS_TITLE, LAST_TEST_TITLE, NO_TEST_YET, USED_BY_TITLE, USED_BY_UNKNOWN, testedLine,
} from './copy'
import { DeleteDanger } from './credential-delete'
import { dayOfDate } from './credential-list-row'
import { CredentialStateWord } from './credential-state-word'
import { stateOf, type CredentialRow } from './credential-model'
import { CredentialTest } from './credential-test'
import { useCredentialDetail } from './use-credentials'

const SOURCE_LABELS: Record<string, string> = {
  internal_encrypted: 'Stored in Automatos (encrypted)',
  aws_secrets_manager: 'AWS Secrets Manager (IAM Role)',
  azure_key_vault: 'Azure Key Vault (Workload Identity)',
}

const TELEMETRY_TYPES = new Set(['telemetry_bearer_token', 'telemetry_basic_auth', 'telemetry_custom_header'])

function LastTest({ row }: { readonly row: CredentialRow }) {
  const isTelemetry = TELEMETRY_TYPES.has(row.credential_type_name)
  return (
    <>
      {!row.last_tested ? (
        <p className="m-0 text-[13px] text-muted-foreground">{NO_TEST_YET}</p>
      ) : (
        <>
          <p className="m-0 text-[13px] font-medium text-foreground" data-testid="credential-last-test-line">
            {testedLine(stateOf(row).word, dayOfDate(row.last_tested))}
          </p>
          {row.test_message && <p className="m-0 text-[12.5px] text-muted-foreground">{row.test_message}</p>}
        </>
      )}
      {isTelemetry && (
        <Link href="/tools#telemetry-datasources" className="text-[12.5px] underline text-muted-foreground hover:text-foreground">
          Test the datasource on Tools &amp; Integrations
        </Link>
      )}
    </>
  )
}

export function CredentialOpenSide({ row, readOnly, onDeleted }: { readonly row: CredentialRow; readonly readOnly: boolean; readonly onDeleted: () => void }) {
  const detail = useCredentialDetail(row.id)
  const resolvedUses = detail.data?.usedBy ?? row.used_by
  const uses = resolvedUses ?? []
  const sourceKind = detail.data?.sourceKind ?? row.source_kind ?? 'internal_encrypted'
  const set = setWhenLine(row.updated_at, row.created_by_name)
  return (
    <>
      <SideCard title={FACTS_TITLE} testId="credential-facts">
        <CredentialStateWord row={row} />
        <p className="m-0 text-[12.5px] text-muted-foreground" data-testid="credential-source-kind">
          {SOURCE_LABELS[sourceKind] ?? sourceKind}
        </p>
        {set && <p className="m-0 text-[12.5px] text-muted-foreground">{set}</p>}
      </SideCard>
      <SideCard title={LAST_TEST_TITLE} testId="credential-last-test">
        <LastTest row={row} />
        {!readOnly && <CredentialTest id={row.id} />}
      </SideCard>
      <SideCard title={USED_BY_TITLE} testId="credential-used-by">
        {resolvedUses === undefined
          ? <p className="m-0 text-[13px] text-muted-foreground">{USED_BY_UNKNOWN}</p>
          : uses.length === 0
            ? <p className="m-0 text-[13px] text-muted-foreground">Not referenced by any integration yet.</p>
            : (
              <ul className="m-0 list-disc pl-4 text-[13px] text-foreground">
                {uses.map((use) => (
                  <li key={`${use.kind ?? 'use'}-${use.id ?? use.name}`}>
                    {use.href ? <Link href={use.href} className="underline hover:text-foreground">{use.name}</Link> : use.name}
                  </li>
                ))}
              </ul>
            )}
      </SideCard>
      <SideCard title={AUDIT_TITLE} testId="credential-audit"><AuditLogLink /></SideCard>
      {!readOnly && <DeleteDanger row={{ ...row, used_by: resolvedUses }} onDeleted={onDeleted} />}
    </>
  )
}
