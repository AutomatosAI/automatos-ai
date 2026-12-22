import { STUDIO_LOOK_STYLE_ID } from '@/lib/studio-look/apply'
import type { StudioLookFirstPaint } from '@/lib/studio-look/first-paint-server'

/** The one character a <style> element's body must never hold: every way to end the element starts with it. */
const TAG_OPEN = '<'

interface StudioLookStyleProps {
  readonly paint: StudioLookFirstPaint
}

/**
 * PRD-301 §4.4 (US-204) — a server component: Studio's look for the first paint, both tones' properties
 * under `html.studio` and `html.studio.dark` (lib/studio-look/paint.ts studioLookStyleText, every name and
 * value already checked by lib/studio-look/safe.ts, whose value gate admits no '<'). Checked once more here
 * for anything that could end the element, in which case nothing is rendered. The browser's painter
 * switches this sheet off once it has its own answer (lib/studio-look/apply.ts retireFirstPaintStyle).
 */
export function StudioLookStyle({ paint }: StudioLookStyleProps) {
  if (paint.css.length === 0 || paint.css.includes(TAG_OPEN)) return null
  return <style id={STUDIO_LOOK_STYLE_ID} dangerouslySetInnerHTML={{ __html: paint.css }} />
}
