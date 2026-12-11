export type TweakPrimitive = string | number | boolean
export type TweakMap = Record<string, TweakPrimitive>

export interface ParsedTweaks {
  tokens: TweakMap
  hasBlock: boolean
}

const EDITMODE_RE = /(\/\*EDITMODE-BEGIN\*\/)([\s\S]*?)(\/\*EDITMODE-END\*\/)/

export function parseTweaksFromSource(source: string): ParsedTweaks {
  const match = source.match(EDITMODE_RE)
  if (!match) {
    return { tokens: {}, hasBlock: false }
  }
  try {
    const raw = JSON.parse(match[2].trim()) as unknown
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
      return { tokens: {}, hasBlock: true }
    }
    const tokens: TweakMap = {}
    for (const [key, val] of Object.entries(raw as Record<string, unknown>)) {
      if (typeof val === 'string' || typeof val === 'number' || typeof val === 'boolean') {
        tokens[key] = val
      }
    }
    return { tokens, hasBlock: true }
  } catch {
    return { tokens: {}, hasBlock: true }
  }
}

export function patchTweaksInSource(source: string, updates: TweakMap): string {
  const match = source.match(EDITMODE_RE)
  if (!match) return source
  const { tokens } = parseTweaksFromSource(source)
  const merged: TweakMap = { ...tokens, ...updates }
  const formatted = JSON.stringify(merged, null, 2)
  return source.replace(EDITMODE_RE, `$1${formatted}$3`)
}

export function isHexColor(value: TweakPrimitive): value is string {
  return typeof value === 'string' && /^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$/.test(value.trim())
}
