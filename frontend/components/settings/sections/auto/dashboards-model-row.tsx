'use client'

/**
 * PRD-300 — the model for dashboards, the row under Auto's model on the Model card. With none chosen it says "Same as
 * Auto" (the default): what is asked on the Dashboards page runs on Auto's model. A model is chosen with the same
 * closed field and the same list as Auto's model (`purpose="auto"`: it answers in Auto's seat, held to the same
 * rules), and waits for Save with the card's other edits; Reset on a chosen model takes it back to "Same as Auto".
 */
import { ModelField } from '@/components/models/model-field'
import { AutoRow, useAutoForm, useShown } from './auto-form-context'
import { DASHBOARDS_MODEL_PATH, DASHBOARDS_PROVIDER_PATH } from './auto-values'
import { DASHBOARDS_MODEL_LABEL, HELP, SAME_AS_AUTO } from './copy'

export const DASHBOARDS_SAME_TEST_ID = 'dashboards-model-same'

export function DashboardsModelRow() {
  const form = useAutoForm()
  const provider = String(useShown(DASHBOARDS_PROVIDER_PATH) ?? '')
  const modelId = String(useShown(DASHBOARDS_MODEL_PATH) ?? '')
  const chosen = modelId !== ''
  const model = [provider, modelId].filter(Boolean).join(' · ')
  return (
    <AutoRow
      path={DASHBOARDS_MODEL_PATH} help={HELP.dashboardsModel} value={chosen ? model : SAME_AS_AUTO}
      control={() => (
        <span className="flex flex-col items-end gap-1">
          <ModelField label={DASHBOARDS_MODEL_LABEL} purpose="auto" value={{ model_id: modelId, provider }}
            onChange={(pickedId, servedBy) => form.pickDashboardsModel(servedBy, pickedId)} />
          {!chosen && (
            <span className="text-xs text-muted-foreground" data-testid={DASHBOARDS_SAME_TEST_ID}>{SAME_AS_AUTO}</span>
          )}
        </span>
      )}
    />
  )
}
