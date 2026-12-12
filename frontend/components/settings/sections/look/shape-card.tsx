'use client'

/**
 * PRD-301 §4.1, §4.7 (US-302) — Shape: the corner radius (a slider and a number, whole pixels from RADIUS_MIN to
 * RADIUS_MAX), the border width (0 to 3 px) and the shadow.
 */
import { SettingRow } from '@/components/settings/parts/setting-row'
import type { CardOpening } from '@/components/settings/parts/use-card-state'
import { Choice } from '@/components/settings/sections/auto/controls'
import { Input } from '@/components/ui/input'
import { Slider } from '@/components/ui/slider'
import { BORDER_WIDTHS, RADIUS_MAX, RADIUS_MIN, SHADOWS } from '@/lib/studio-look/contract'
import type { BorderWidth, Shadow } from '@/lib/studio-look/contract'
import { setShape } from '@/lib/studio-look/draft'
import { RADIUS_SLIDER_LABEL, SHADOW_LABELS, SHAPE_LABELS, pixels } from './copy'
import { GroupCard } from './group-card'
import { isGroupReadOnly, useLookEditor } from './look-editor'

const WIDTH_OPTIONS = BORDER_WIDTHS.map((width) => ({ value: String(width), label: pixels(width) }))
const SHADOW_OPTIONS = SHADOWS.map((shadow) => ({ value: shadow, label: SHADOW_LABELS[shadow] }))

/** A whole radius within the limits, or null for what is not a number. */
export function radiusOf(typed: string): number | null {
  const value = Number.parseInt(typed, 10)
  if (Number.isNaN(value)) return null
  return Math.min(RADIUS_MAX, Math.max(RADIUS_MIN, value))
}

function RadiusRow({ readOnly }: { readonly readOnly: boolean }) {
  const editor = useLookEditor()
  const { radius } = editor.draft.look.shape
  const set = (next: number | null) => {
    if (next !== null) editor.update((now) => setShape(now, { radius: next }))
  }
  return (
    <SettingRow
      label={SHAPE_LABELS.radius} readOnly={readOnly} value={pixels(radius)} testId="look-shape-radius"
      control={(ids) => (
        <>
          <Slider
            className="w-40" min={RADIUS_MIN} max={RADIUS_MAX} step={1} value={[radius]} aria-label={RADIUS_SLIDER_LABEL}
            onValueChange={([next]) => set(next ?? null)}
          />
          <Input
            id={ids.controlId} type="number" inputMode="numeric" min={RADIUS_MIN} max={RADIUS_MAX} step={1}
            className="h-9 w-20 rounded-lg text-[13px]" value={radius} onChange={(event) => set(radiusOf(event.target.value))}
          />
        </>
      )}
    />
  )
}

export function ShapeCard({ opening }: { readonly opening: CardOpening }) {
  const editor = useLookEditor()
  const readOnly = isGroupReadOnly(editor, 'shape')
  const { shape } = editor.draft.look
  return (
    <GroupCard group="shape" opening={opening} summary={`${pixels(shape.radius)}, ${SHADOW_LABELS[shape.shadow]}`}>
      <RadiusRow readOnly={readOnly} />
      <SettingRow
        label={SHAPE_LABELS.borderWidth} readOnly={readOnly} value={pixels(shape.borderWidth)} testId="look-shape-border"
        control={(ids) => (
          <Choice ids={ids} options={WIDTH_OPTIONS} value={String(shape.borderWidth)}
            onChange={(next) => editor.update((now) => setShape(now, { borderWidth: Number(next) as BorderWidth }))} />
        )}
      />
      <SettingRow
        label={SHAPE_LABELS.shadow} readOnly={readOnly} value={SHADOW_LABELS[shape.shadow]} testId="look-shape-shadow"
        control={(ids) => (
          <Choice ids={ids} options={SHADOW_OPTIONS} value={shape.shadow}
            onChange={(next) => editor.update((now) => setShape(now, { shadow: next as Shadow }))} />
        )}
      />
    </GroupCard>
  )
}
