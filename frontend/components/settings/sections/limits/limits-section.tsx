'use client'

/**
 * PRD-293 US-410, D27, D29 — Settings → Limits (Platform, the operator's): the daily spend limit with today's spend
 * bar, and the two request limits, each saved with the section's one Save. A limit nobody has set is "no limit",
 * in words. Each row says where its value comes from and may be reset; a row the install's lock holds is locked.
 */
import { useCallback } from 'react'

import { SectionFrame } from '@/components/settings/parts/section-frame'
import type { LoadingCards } from '@/components/settings/parts/section-frame'
import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import type { DraftArea } from '@/components/shared/page/draft/draft-registry'
import type { BulkUpdateRequest, SystemSetting } from '@/lib/api/system-settings'
import { FAILED_DETAIL, LIMITS_CARD_TITLE, LIMIT_SPECS } from './copy'
import { useInstallRows } from './install-rows'
import { LimitsCard, LIMITS_AREA_ID } from './limits-card'
import { LimitsSide } from './limits-side'
import { useDailySpend } from './use-daily-spend'

const LIMITS_AREAS: readonly DraftArea[] = [{ id: LIMITS_AREA_ID, label: LIMITS_CARD_TITLE }]
const LOADING_CARDS: LoadingCards = { main: 1, side: 1 }

export function LimitsSection({ readOnly }: SectionBodyProps) {
  const installRows = useInstallRows('limits', LIMIT_SPECS, FAILED_DETAIL)
  const daily = useDailySpend()
  const { save, reset } = installRows
  const { refetch } = daily
  const saveRows = useCallback(async (updates: readonly BulkUpdateRequest[]) => {
    await save(updates)
    await refetch()
  }, [save, refetch])
  const resetRows = useCallback(async (rows: readonly SystemSetting[]) => {
    await reset(rows)
    await refetch()
  }, [reset, refetch])
  const { rows } = installRows
  return (
    <SectionFrame
      section="limits" areas={LIMITS_AREAS} readOnly={readOnly} read={installRows.read} loadingCards={LOADING_CARDS}
      main={rows ? <LimitsCard rows={rows} spend={daily.read} readOnly={readOnly} onSave={saveRows} onReset={resetRows} /> : null}
      side={rows ? <LimitsSide rows={rows} readOnly={readOnly} onReset={resetRows} /> : null}
    />
  )
}
