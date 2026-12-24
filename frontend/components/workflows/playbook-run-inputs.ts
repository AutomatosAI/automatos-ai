/**
 * A Playbook's declared inputs as its Run form reads them (PRD-319 US-109): the way the server reads them
 * (`declared_inputs`, orchestrator/core/services/playbook_inputs.py).
 */

export type RunInputKind = 'text' | 'number' | 'boolean'
export type RunInputValues = Readonly<Record<string, string | boolean>>

export interface RunInput {
  name: string
  kind: RunInputKind
  required: boolean
  description: string
  /** What the field starts with: the declared default. Null for a yes/no with none: nothing is chosen yet. */
  initial: string | boolean | null
}

const YES = /^(true|yes|1)$/i

/** The column as an object: it may be stored as JSON text. */
function asObject(inputs: unknown): Record<string, unknown> {
  let value = inputs
  if (typeof value === 'string') {
    try {
      value = JSON.parse(value)
    } catch {
      return {}
    }
  }
  return value && typeof value === 'object' && !Array.isArray(value) ? (value as Record<string, unknown>) : {}
}

/** A name may carry a full spec, only whether it is required, or only its description. */
function specOf(spec: unknown): Record<string, unknown> {
  if (spec && typeof spec === 'object') return spec as Record<string, unknown>
  if (typeof spec === 'boolean') return { required: spec }
  return spec ? { description: String(spec) } : {}
}

function initialOf(kind: RunInputKind, value: unknown): string | boolean | null {
  const none = value === undefined || value === null || value === ''
  if (kind === 'boolean') return none ? null : value === true || YES.test(String(value))
  if (none) return ''
  return typeof value === 'object' ? JSON.stringify(value) : String(value)
}

export function declaredRunInputs(inputs: unknown): RunInput[] {
  return Object.entries(asObject(inputs))
    .filter(([name]) => name.trim())
    .map(([name, raw]) => {
      const spec = specOf(raw)
      const kind: RunInputKind = spec.type === 'number' || spec.type === 'boolean' ? spec.type : 'text'
      return {
        name: name.trim(),
        kind,
        required: !!spec.required,
        description: String(spec.description ?? ''),
        initial: initialOf(kind, spec.default),
      }
    })
}

const isBlank = (value: string | boolean | null) => value === null || (typeof value === 'string' && !value.trim())

/** The required inputs still empty. */
export function missingRunInputs(fields: readonly RunInput[], values: RunInputValues): string[] {
  return fields.filter((f) => f.required && isBlank(values[f.name] ?? f.initial)).map((f) => f.name)
}

/** The `input_data` to send: a blank field is left out, so the run treats it as not given. */
export function runInputData(fields: readonly RunInput[], values: RunInputValues): Record<string, unknown> {
  return Object.fromEntries(
    fields
      .map((f) => [f, values[f.name] ?? f.initial] as const)
      .filter(([, value]) => !isBlank(value))
      .map(([f, value]) => [f.name, f.kind === 'number' ? Number(value) : value]),
  )
}
