'use client'

/**
 * PRD-293 D26 as the owner amended it on 18 Dec 2026 — an API agent's own thinking level, on the Model tab.
 * It is Settings → Auto's control (`ThinkingLevelChoice`), judged by the same catalogue answer about the model
 * shown, an unsaved pick included (`useThinkingSupport`, the catalogue's `takes_thinking_level`): open only
 * when the level reaches that model, otherwise locked at Off with the sentence that says why (with Retry when
 * the read failed). A pick goes to the page's settings form (`thinking_level`), and the page's Save sends it as
 * the agent's `configuration.thinking_level`. A viewer reads the level as text.
 */
import { Button } from '@/components/ui/button'
import { OUTLINE_BUTTON } from '@/components/settings/parts/chips'
import { SettingRow } from '@/components/settings/parts/setting-row'
import {
  ThinkingLevelChoice, shownThinkingLabel, thinkingLockedNote,
} from '@/components/settings/sections/auto/thinking-level-choice'
import { useThinkingSupport } from '@/components/settings/sections/auto/use-thinking-support'
import { ReadOnlyValue } from '@/components/shared/page/page-parts'
import { RETRY } from '@/components/shared/page/page-copy'
import type { AgentModelConfig } from '../../draft/settings-draft'
import { THINKING_AGENT_HELP, THINKING_LABEL } from './model-copy'

export const THINKING_FIELD_TEST_ID = 'model-thinking-level'

export interface ThinkingLevelFieldProps {
  /** The model shown: the form's model_config, an unsaved pick included. */
  readonly config: AgentModelConfig
  readonly level: string
  readonly canEdit: boolean
  readonly onChange: (level: string) => void
}

function text(value: unknown): string {
  return typeof value === 'string' ? value : ''
}

export function ThinkingLevelField({ config, level, canEdit, onChange }: ThinkingLevelFieldProps) {
  const thinking = useThinkingSupport({ provider: text(config.provider), modelId: text(config.model_id) })
  const { support } = thinking
  const shown = shownThinkingLabel(level, support)
  const note = thinkingLockedNote(support)
  if (!canEdit) return <ReadOnlyValue label={THINKING_LABEL} value={shown} testId={THINKING_FIELD_TEST_ID} />
  return (
    <SettingRow
      label={THINKING_LABEL} help={THINKING_AGENT_HELP} value={shown} lockedReason={note ?? undefined}
      testId={THINKING_FIELD_TEST_ID}
      control={(ids) => <ThinkingLevelChoice ids={ids} level={level} support={support} onChange={onChange} />}
    >
      {support === 'failed' && (
        <div className="flex">
          <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={thinking.retry}>{RETRY}</Button>
        </div>
      )}
    </SettingRow>
  )
}
