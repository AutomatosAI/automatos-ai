'use client'

/**
 * PRD-293 US-406 — Settings → Modules (Workspace), in the list shape: every module this install knows, in cards
 * by state, each with its one action (PRD-288 §4.5); one module opened in place (`?open=<id>`, the list again for
 * an id this install lacks); and, for the operator, the card "For the whole install" that adds a module's
 * package (PRD-288 D24).
 *
 * A list read the server refused with a sentence for the person (a 4xx) says that sentence on the failed card;
 * any other failure says what keeps working.
 *
 * Nothing here is saved with a section Save: every action is its own confirmed request (switching on asks for a
 * fresh sign-in check), so the frame draws no Save bar and never asks before leaving. An editor or viewer (D29)
 * reads the list and an opened module with no action. A module key minted by switching on is shown once, in the
 * API keys' own "created" dialog, held here so it outlives the row that minted it.
 */
import { useState } from 'react'
import { useSearchParams } from 'next/navigation'

import { CreatedKeyDialog } from '@/components/settings/api-keys/created-key-dialog'
import { SectionFrame } from '@/components/settings/parts/section-frame'
import type { LoadingCards } from '@/components/settings/parts/section-frame'
import { sectionReadOf } from '@/components/settings/parts/section-read'
import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import { refusalOf } from '@/components/shared/page/draft/draft-model'
import { useModules } from '@/hooks/use-modules'
import { KEY_CREATED_NOTE, KEY_CREATED_TITLE, KEY_ROTATED_NOTE, KEY_ROTATED_TITLE } from '@/lib/modules/labels'
import type { ModuleRow } from '@/lib/modules/types'

import { AddModuleCard } from './add-module-card'
import { FAILED_DETAIL, OPEN_PARAM } from './copy'
import { openedRow } from './module-groups'
import { ModuleOpen } from './module-open'
import { ModuleOpenSide } from './module-open-side'
import { ModulesFacts } from './modules-facts'
import { ModulesList } from './modules-list'

const LOADING_CARDS: LoadingCards = { main: 2, side: 1 }

interface MintedSecret {
  readonly secret: string
  readonly rotated: boolean
}

interface ColumnsProps extends SectionBodyProps {
  readonly rows: readonly ModuleRow[]
  readonly openId: string | null
  readonly onKeyMinted: (secret: string, rotated?: boolean) => void
}

/** The two columns: an opened module, or the list with the operator's card. */
function columnsOf({ rows, openId, isOperator, readOnly, onKeyMinted }: ColumnsProps) {
  const opened = openedRow(rows, openId)
  if (opened) {
    return {
      main: <ModuleOpen row={opened} readOnly={readOnly} onKeyMinted={onKeyMinted} />,
      side: <ModuleOpenSide row={opened} readOnly={readOnly} />,
    }
  }
  return {
    main: (
      <>
        <ModulesList rows={rows} readOnly={readOnly} onKeyMinted={onKeyMinted} />
        {isOperator && <AddModuleCard />}
      </>
    ),
    side: <ModulesFacts rows={rows} readOnly={readOnly} />,
  }
}

export function ModulesSection({ isOperator, readOnly }: SectionBodyProps) {
  const modules = useModules()
  const openId = useSearchParams()?.get(OPEN_PARAM) ?? null
  const [minted, setMinted] = useState<MintedSecret | null>(null)
  const onKeyMinted = (secret: string, rotated = false) => setMinted({ secret, rotated })
  const columns = modules.data
    ? columnsOf({ rows: modules.data, openId, isOperator, readOnly, onKeyMinted })
    : null
  const read = sectionReadOf([modules], refusalOf(modules.error) ?? FAILED_DETAIL)
  return (
    <>
      <SectionFrame
        section="modules" readOnly={readOnly} read={read}
        loadingCards={LOADING_CARDS} main={columns?.main ?? null} side={columns?.side ?? null}
      />
      <CreatedKeyDialog
        createdKey={minted?.secret ?? null}
        onClose={() => setMinted(null)}
        title={minted?.rotated ? KEY_ROTATED_TITLE : KEY_CREATED_TITLE}
        description={minted?.rotated ? KEY_ROTATED_NOTE : KEY_CREATED_NOTE}
      />
    </>
  )
}
