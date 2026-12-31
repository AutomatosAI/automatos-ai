'use client'

/**
 * PRD-293 US-407 (second half), D17 — Settings → Credentials on the section frame, in the list shape: the
 * workspace's stored credentials (name, type, when set, state in words, Test, Delete), one opened in place
 * (`?open=<id>`; `?open=new` is the add form; an id this workspace lacks shows the list again, with a line).
 *
 * A secret value is never read onto the screen: each secret is a `SecretField`, saved on its own. The Details of
 * an opened credential are saved with the section's Save; the leave question is asked when they are unsaved. The
 * audit log link (Command Center › Governance) is in the side column. A failed read shows the failed card with
 * Retry, never an empty list. Owners and admins have this section, so read-only draws values as text only.
 */
import { useRouter, useSearchParams } from 'next/navigation'

import { SectionFrame, SideCard } from '@/components/settings/parts/section-frame'
import type { LoadingCards } from '@/components/settings/parts/section-frame'
import { sectionReadOf } from '@/components/settings/parts/section-read'
import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import { AuditLogLink } from '@/components/settings/shell/audit-log-link'
import type { DraftArea } from '@/components/shared/page/draft/draft-registry'
import type { CredentialType } from '@/lib/api/credentials'
import { settingsSectionHref } from '@/lib/settings/sections'

import { AUDIT_TITLE, FACTS_TITLE, FAILED_DETAIL, NEW_VALUE, NOT_FOUND, OPEN_PARAM, storedCount } from './copy'
import { CredentialAdd } from './credential-add'
import { CredentialList } from './credential-list'
import { CredentialOpen } from './credential-open'
import { CredentialOpenSide } from './credential-open-side'
import type { CredentialRow } from './credential-model'
import { DETAILS_AREA_ID } from './use-credential-edits'
import { useCredentialList, useCredentialTypes } from './use-credentials'

const AREAS: readonly DraftArea[] = [{ id: DETAILS_AREA_ID, label: 'Details' }]
const LOADING_CARDS: LoadingCards = { main: 2, side: 2 }
const LIST_HREF = settingsSectionHref('credentials')

function AuditCard() {
  return <SideCard title={AUDIT_TITLE} testId="credential-audit"><AuditLogLink /></SideCard>
}

function ListSide({ count }: { readonly count: number }) {
  return (
    <>
      <SideCard title={FACTS_TITLE} testId="credentials-facts">
        <p className="m-0 text-[13.5px] font-medium text-foreground">{storedCount(count)}</p>
      </SideCard>
      <AuditCard />
    </>
  )
}

interface ColumnsProps {
  readonly rows: readonly CredentialRow[]
  readonly openId: string | null
  readonly initialTypeName: string | null
  readonly readOnly: boolean
  readonly types: readonly CredentialType[]
  readonly onDeleted: () => void
}

function columnsOf({ rows, openId, initialTypeName, readOnly, types, onDeleted }: ColumnsProps) {
  if (openId === NEW_VALUE && !readOnly) {
    return { main: <CredentialAdd initialTypeName={initialTypeName} />, side: <AuditCard />, opened: false }
  }
  const row = openId === null ? undefined : rows.find((candidate) => String(candidate.id) === openId)
  if (row) {
    return {
      main: <CredentialOpen key={row.id} row={row} readOnly={readOnly} />,
      side: <CredentialOpenSide row={row} readOnly={readOnly} onDeleted={onDeleted} />,
      opened: true,
    }
  }
  const missing = openId !== null && (
    <p role="status" className="m-0 text-[13px] text-muted-foreground" data-testid="credential-not-found">{NOT_FOUND}</p>
  )
  return {
    main: <>{missing}<CredentialList rows={rows} types={types} readOnly={readOnly} /></>,
    side: <ListSide count={rows.length} />,
    opened: false,
  }
}

export function CredentialStoreSection({ readOnly }: SectionBodyProps) {
  const list = useCredentialList()
  const types = useCredentialTypes()
  const router = useRouter()
  const params = useSearchParams()
  const openId = params?.get(OPEN_PARAM) ?? null
  const initialTypeName = params?.get('type') ?? null
  const columns = list.data
    ? columnsOf({
        rows: list.data, openId, initialTypeName, readOnly,
        types: types.data ?? [], onDeleted: () => router.replace(LIST_HREF),
      })
    : null
  return (
    <SectionFrame
      section="credentials" areas={columns?.opened ? AREAS : undefined} readOnly={readOnly}
      read={sectionReadOf([list], FAILED_DETAIL)} loadingCards={LOADING_CARDS}
      main={columns?.main ?? null} side={columns?.side ?? null}
    />
  )
}
