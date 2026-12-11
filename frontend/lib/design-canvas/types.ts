export interface CanvasElementRect {
  x: number
  y: number
  width: number
  height: number
}

export interface CanvasPinnedAnchor {
  selector: string
  path: string[]
  text: string
  rect?: CanvasElementRect
  computedStyles?: Record<string, string>
}

export type CanvasViewport = 'desktop' | 'tablet' | 'mobile'
export type CanvasInteractionMode = 'interact' | 'comment'

export interface CanvasPreset {
  id: string
  label: string
  description: string
  filePath: string
  defaultViewport: CanvasViewport
  code: string
}

export interface CanvasChatMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  timestamp: string
  pinnedSelector?: string
  appliedUpdate?: boolean
  usedLlm?: boolean
  model?: string | null
  snapshotIndex?: number
}

export interface CanvasSnapshot {
  id: string
  label: string
  code: string
  filePath: string
  createdAt: string
}

export interface DesignCanvasChatRequest {
  message: string
  current_code: string
  file_path: string
  pinned_anchor?: CanvasPinnedAnchor | null
  tweaks?: Record<string, string | number | boolean> | null
  brand_md?: string | null
  history?: Array<{ role: 'user' | 'assistant'; content: string }>
}

export interface DesignCanvasChatResponse {
  reply: string
  code: string
  file_path: string
  changed: boolean
  used_llm: boolean
  model?: string | null
  note?: string | null
}

export interface DesignCanvasBrandMdResponse {
  brand_md: string
  workspace_name: string
  has_brand_kit: boolean
}

export function formatAnchorSummary(anchor: CanvasPinnedAnchor): string {
  const pathStr = anchor.path.length > 0 ? anchor.path.slice(-4).join(' > ') : anchor.selector
  const snippet = anchor.text.trim().slice(0, 48)
  return snippet ? `${pathStr} — "${snippet}"` : pathStr
}
