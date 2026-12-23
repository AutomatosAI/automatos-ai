/**
 * PRD-316 §4 step 1 — asking for a change: a template of the Executor's and its values, never the change itself.
 *
 * The form keeps text; `askOf` turns it into what the server takes, or names the first thing that is missing. The
 * server and the Executor check every limit again.
 */
import type { AskForChange, ChangeOptions, ChangeTemplate, TemplateParam } from '@/lib/api/changes'

export type AskExecutor = ChangeOptions['executors'][number]

export interface AskForm {
  readonly executor: string
  readonly template: string
  readonly resource: string
  readonly params: Readonly<Record<string, string>>
  /** One path on each line. */
  readonly paths: string
  readonly op: string
  readonly threshold: string
  readonly windowSeconds: string
  readonly blastRadius: string
}

const WHOLE_NUMBER = /^-?\d+$/
const isPlain = (glob: string) => !/[*?[\]]/.test(glob)
const firstValue = (param: TemplateParam) => (param.type === 'enum' ? param.values?.[0] ?? '' : '')

/** The form for one template, with what has only one answer filled in. */
export function formFor(executor: AskExecutor, template: ChangeTemplate): AskForm {
  return {
    executor: executor.id, template: template.name, resource: template.resources[0] ?? '',
    params: Object.fromEntries(template.params.map((param) => [param.name, firstValue(param)])),
    paths: template.path_globs.filter(isPlain).join('\n'), op: template.pass_if.ops[0] ?? '', threshold: '',
    windowSeconds: String(template.window_seconds.min), blastRadius: '',
  }
}

const linesOf = (text: string): readonly string[] => text.split('\n').map((line) => line.trim()).filter(Boolean)

/** The first field that has no usable value, by the name the form shows; null when all have one. */
export function missingIn(form: AskForm, template: ChangeTemplate): string | null {
  const empty = template.params.find((param) => !form.params[param.name]?.trim())
  if (empty) return empty.name
  const wrong = template.params.find((param) => param.type === 'int' && !WHOLE_NUMBER.test(form.params[param.name].trim()))
  if (wrong) return wrong.name
  if (linesOf(form.paths).length === 0) return 'Files'
  if (!form.threshold.trim()) return 'Limit'
  if (!WHOLE_NUMBER.test(form.windowSeconds.trim())) return 'Check for'
  return form.blastRadius.trim() ? null : 'What it could affect'
}

export function askOf(taskId: number, form: AskForm, template: ChangeTemplate): AskForChange {
  const valueOf = ({ name, type }: TemplateParam) => (type === 'int' ? Number(form.params[name].trim()) : form.params[name].trim())
  return {
    task_id: taskId, executor_id: form.executor, template: template.name, resource: form.resource, paths: linesOf(form.paths),
    params: Object.fromEntries(template.params.map((param) => [param.name, valueOf(param)])),
    pass_if: `${form.op} ${form.threshold.trim()}`, window_seconds: Number(form.windowSeconds.trim()),
    blast_radius: form.blastRadius.trim(),
  }
}
