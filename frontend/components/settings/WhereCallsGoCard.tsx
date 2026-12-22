'use client'

/**
 * PRD-285 US-203, PRD-315 1.4 — "Where model calls go": each part of the platform that calls a model, in one line: the
 * provider and model it uses now, and a link to the card on Settings → Models that changes it. A part the server's own
 * configuration sets says so, as no card changes it. The cards are the install's, so to a person who has none the line
 * says who sets it instead of linking to a card that is not there.
 */
import { StateChip } from '@/components/settings/parts/chips'
import { SideCard } from '@/components/settings/parts/section-frame'
import { settingAnchor } from '@/components/settings/shell/settings-register'
import { ADVANCED_TITLE } from '@/components/settings/shell/advanced/advanced-copy'
import { INSTALL_AREA_LABELS, changeIn } from '@/components/settings/sections/models/copy'
import { SIDE_LINE_CLASS, SIDE_LINK_CLASS } from '@/components/settings/sections/models/side-styles'
import { LoadFailed } from '@/components/shared/page/page-parts'
import { useWhereCallsGo, type CallerRow, type CallerSetting, type CallerState, type WhereCallsGo } from './use-where-calls-go'

export const WHERE_CALLS_GO_TITLE = 'Where model calls go'
export const NO_SERVER_TEXT = 'No model server is set for this install'
export const SERVER_SET_UP_TEXT = 'Your own model server is set up'
export const OWN_SERVER_MARK = 'On your own server'
export const REFUSED_TEXT = "Refused by this install's model lock"
export const UNREADABLE_TEXT = 'Could not be read'
export const LOADING_TEXT = 'Loading…'
export const FAILED_TEXT = 'Failed to load where model calls go.'
export const SET_BY_SERVER = "Set by the server's configuration"
export const SET_FOR_THE_INSTALL = 'Set for the whole install'

/** The words for a caller that does not run on a provider now; 'on' shows its provider and model. */
const STATE_TEXT: Partial<Record<CallerState, string>> = {
  not_set: 'Not set',
  off: 'Off',
  refused: REFUSED_TEXT,
  unreadable: UNREADABLE_TEXT,
}

/** The card a setting is changed in: a tier's own, reranking's, or the Advanced card at the foot of the page. */
function cardOf({ category, key }: CallerSetting): string {
  if (category === 'embeddings' && key.startsWith('rerank_')) return INSTALL_AREA_LABELS.reranking
  return category in INSTALL_AREA_LABELS ? INSTALL_AREA_LABELS[category as keyof typeof INSTALL_AREA_LABELS] : ADVANCED_TITLE
}

export function ownServerLine(own: WhereCallsGo['own_server']): string {
  if (!own.configured) return NO_SERVER_TEXT
  return own.host ? `Your own model server: ${own.host}` : SERVER_SET_UP_TEXT
}

function usedNow(caller: CallerRow): string {
  const text = STATE_TEXT[caller.state]
  if (text) return text
  return [caller.provider_label ?? caller.provider, caller.model].filter(Boolean).join(' · ') || 'Not set'
}

/** Where the caller's model is changed: its card, the server's configuration, or the install. */
function WhereToChange({ setting, installCards }: { setting: CallerSetting | null | undefined; installCards: boolean }) {
  if (setting === undefined) return null
  if (setting === null) return <>{SET_BY_SERVER}</>
  if (!installCards) return <>{SET_FOR_THE_INSTALL}</>
  return <a href={`#${settingAnchor(setting.category, setting.key)}`} className={SIDE_LINK_CLASS}>{changeIn(cardOf(setting))}</a>
}

function CallerLine({ caller, installCards }: { caller: CallerRow; installCards: boolean }) {
  return (
    <li data-testid={`where-calls-go-${caller.key}`} className={SIDE_LINE_CLASS}>
      <span className="font-medium text-foreground">{caller.label}</span>: <span className="break-words">{usedNow(caller)}</span>.{' '}
      {caller.on_own_server && <StateChip tone="resting">{OWN_SERVER_MARK}</StateChip>}{' '}
      <WhereToChange setting={caller.setting} installCards={installCards} />
    </li>
  )
}

export interface WhereCallsGoCardProps {
  /** The install's cards are on this page, so a line can link to the one that changes it. */
  installCards: boolean
}

export function WhereCallsGoCard({ installCards }: WhereCallsGoCardProps) {
  const { data, isLoading, isError, error, refetch } = useWhereCallsGo()
  // The list is the install's own settings: someone who may not read them sees no card at all.
  if (error?.status === 403) return null
  const failed = !isLoading && (isError || !data)
  return (
    <SideCard title={WHERE_CALLS_GO_TITLE} testId="where-calls-go">
      {isLoading && <p role="status" className={SIDE_LINE_CLASS}>{LOADING_TEXT}</p>}
      {failed && <LoadFailed message={FAILED_TEXT} onRetry={() => { void refetch() }} testId="where-calls-go-failed" />}
      {!failed && data && (
        <>
          <p className={SIDE_LINE_CLASS}>{ownServerLine(data.own_server)}</p>
          <ul className="m-0 flex list-none flex-col gap-2 p-0">
            {data.callers.map((caller) => <CallerLine key={caller.key} caller={caller} installCards={installCards} />)}
          </ul>
        </>
      )}
    </SideCard>
  )
}
