export interface PreviewDocumentOptions {
  filePath?: string
  enableOverlay?: boolean
  enableTweaks?: boolean
  baseHref?: string
  injectTailwind?: boolean
}

export interface IframeErrorMessage {
  __codesign?: boolean
  type: 'IFRAME_ERROR'
  message: string
  stack?: string
  source?: string
  line?: number
  column?: number
}

export interface ElementSelectedMessage {
  __codesign?: boolean
  type: 'ELEMENT_SELECTED'
  selector?: string
  path?: string[]
  tagName?: string
  text?: string
  textContent?: string
  innerText?: string
  rect?: { x: number; y: number; width: number; height: number }
  computedStyles?: Record<string, string>
}

export function buildPreviewDocument(source: string, options?: PreviewDocumentOptions): string
export function buildSrcdoc(source: string, options?: PreviewDocumentOptions): string
export function isIframeErrorMessage(data: unknown): data is IframeErrorMessage
