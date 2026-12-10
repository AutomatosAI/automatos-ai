/**
 * PRD-288 §11.1, §11.3 and §11.4 — a record's values, as a described page shows them and as its forms
 * read and send them. Pure functions: nothing here keeps state.
 *
 * - A value is shown as plain text: a choice as its own string, a boolean as Yes or No, nothing as a dash,
 *   who made a record (a `maker` field) as "Kube for Ana Silva", "Ana Silva" or "the module".
 * - A form has no input for a field the person may not write: a `maker` field (core fills it) and a
 *   field `written_by` the module (PRD-290 US-204).
 * - A form keeps each input as a string (or a boolean for a switch) and turns it into the field's value
 *   only when it sends: an empty input is no value, a `datetime` is sent as ISO 8601 with the browser's
 *   offset, and a number that is not one is sent as typed, so the server's 422 names the field.
 */
import {
  A_ROOM,
  MADE_BY_MODULE,
  NO,
  NO_VALUE,
  UNNAMED_AGENT,
  UNNAMED_PERSON,
  UNNAMED_ROOM,
  YES,
  agentForPerson,
} from './labels'
import type {
  FieldValue,
  MakerValue,
  ModuleRecord,
  RecordActionView,
  RecordField,
  RecordTypeView,
  RecordsAnswer,
  RoomValue,
  Where,
} from './types'

/** What one input of a form holds. */
export type FormValue = string | boolean
export type FormValues = Readonly<Record<string, FormValue>>

const MINUTES_PER_HOUR = 60
const LOCAL_MINUTES_LENGTH = 16 // YYYY-MM-DDTHH:mm
const TRUE = 'true'
const FALSE = 'false'

export function typeOf(records: RecordsAnswer, name: string): RecordTypeView | undefined {
  return records.types.find((type) => type.name === name)
}

export function fieldOf(type: RecordTypeView, name: string): RecordField | undefined {
  return type.fields.find((field) => field.name === name)
}

export function actionOf(records: RecordsAnswer, name: string): RecordActionView | undefined {
  return records.actions.find((action) => action.name === name)
}

/**
 * True when every field/value in `action.set` already matches `record.data` (treating an unset field as
 * null, and never assuming a match on a withheld sensitive field).
 */
export function isActionAlreadyApplied(
  action: RecordActionView,
  record: ModuleRecord | undefined,
): boolean {
  if (record === undefined || action.set === undefined) return false
  const entries = Object.entries(action.set)
  if (entries.length === 0) return false
  return entries.every(([field, target]) => {
    if (isWithheld(record, field)) return false
    const current = record.data[field] ?? null
    return current === target
  })
}

/** The fields `names` picks from the type, in that order; a name the type lacks is skipped. */
export function fieldsOf(type: RecordTypeView, names: readonly string[]): readonly RecordField[] {
  return names.map((name) => fieldOf(type, name)).filter((field): field is RecordField => field !== undefined)
}

/** The sensitive fields left out for this caller (§11.3). */
export function isWithheld(record: ModuleRecord, name: string): boolean {
  return record.withheld.includes(name)
}

/** What a list or a link shows for one record: its title field, else its id. */
export function recordTitle(type: RecordTypeView, record: ModuleRecord): string {
  const title = record.data[type.title]
  return typeof title === 'string' && title !== '' ? title : record.id
}

function shownDatetime(value: string): string {
  const moment = new Date(value)
  return Number.isNaN(moment.getTime()) ? value : moment.toLocaleString()
}

/** Who made a record, as plain text: the names the server gave, else words that name nobody. */
export function makerText(maker: MakerValue): string {
  if (maker.by === 'module') return MADE_BY_MODULE
  const person = maker.names?.person ?? UNNAMED_PERSON
  if (maker.by === 'person') return person
  return agentForPerson(maker.names?.agent ?? UNNAMED_AGENT, person)
}

/** A room field as plain text (PRD-297 US-103): the room's title for a member, else "A room". */
export function roomText(room: RoomValue): string {
  if (!room.member) return A_ROOM
  const title = room.title?.trim() ?? ''
  return title !== '' ? title : UNNAMED_ROOM
}

function isRoomObject(value: MakerValue | RoomValue): value is RoomValue {
  return 'member' in value
}

/** A value as plain text. */
export function shownValue(field: RecordField | undefined, value: FieldValue | undefined): string {
  if (value === null || value === undefined || value === '') return NO_VALUE
  if (typeof value === 'object') return isRoomObject(value) ? roomText(value) : makerText(value)
  if (typeof value === 'boolean') return value ? YES : NO
  if (field?.type === 'datetime' && typeof value === 'string') return shownDatetime(value)
  return String(value)
}

/** Whether a person may give the field a value in a form: never `maker`, never `room`, nor one the module writes. */
export function isFormField(field: RecordField): boolean {
  return field.type !== 'maker' && field.type !== 'room' && field.written_by !== 'module'
}

function pad(value: number): string {
  return String(value).padStart(2, '0')
}

/** An ISO 8601 moment as a `datetime-local` input's value, in the browser's own time; '' when unreadable. */
export function toDatetimeLocal(iso: string): string {
  const moment = new Date(iso)
  if (Number.isNaN(moment.getTime())) return ''
  const day = `${moment.getFullYear()}-${pad(moment.getMonth() + 1)}-${pad(moment.getDate())}`
  return `${day}T${pad(moment.getHours())}:${pad(moment.getMinutes())}`
}

/** The browser's offset from UTC at that local moment, as `+HH:MM` or `-HH:MM`. */
function offsetAt(local: string): string {
  const minutesBehind = new Date(local).getTimezoneOffset()
  const sign = minutesBehind <= 0 ? '+' : '-'
  const minutes = Math.abs(minutesBehind)
  return `${sign}${pad(Math.floor(minutes / MINUTES_PER_HOUR))}:${pad(minutes % MINUTES_PER_HOUR)}`
}

/** A `datetime-local` input's value as ISO 8601 with the browser's offset; null for an empty input. */
export function fromDatetimeLocal(local: string): string | null {
  if (local === '') return null
  if (Number.isNaN(new Date(local).getTime())) return local
  const withSeconds = local.length === LOCAL_MINUTES_LENGTH ? `${local}:00` : local
  return `${withSeconds}${offsetAt(local)}`
}

/** What an input starts with: the record's value, or for a new record nothing (a required choice: its first). */
export function initialFormValue(field: RecordField, value: FieldValue | undefined): FormValue {
  if (field.type === 'boolean') return value === true
  if (value === null || value === undefined || typeof value === 'object') {
    return field.type === 'choice' && field.required ? field.choices[0] ?? '' : ''
  }
  if (field.type === 'datetime' && typeof value === 'string') return toDatetimeLocal(value)
  return String(value)
}

/** Every input of a form, from the record it changes or empty for a new one. */
export function initialFormValues(fields: readonly RecordField[], record: ModuleRecord | null): FormValues {
  return Object.fromEntries(fields.map((field) => [field.name, initialFormValue(field, record?.data[field.name])]))
}

/** An input as the field's value; an empty input is no value. */
export function fieldValueOf(field: RecordField, input: FormValue): FieldValue {
  if (typeof input === 'boolean') return input
  if (input === '') return null
  if (field.type === 'number') return Number.isFinite(Number(input)) ? Number(input) : input
  if (field.type === 'datetime') return fromDatetimeLocal(input)
  return input
}

/** What a new record is made with: every input that holds a value. */
export function createData(fields: readonly RecordField[], values: FormValues): Record<string, FieldValue> {
  const entries = fields.map((field) => [field.name, fieldValueOf(field, values[field.name] ?? '')] as const)
  return Object.fromEntries(entries.filter(([, value]) => value !== null))
}

/** What a change sends: only the inputs that differ from where they started; a cleared one as null. */
export function changedData(
  fields: readonly RecordField[],
  initial: FormValues,
  values: FormValues,
): Record<string, FieldValue> {
  const changed = fields.filter((field) => values[field.name] !== initial[field.name])
  return Object.fromEntries(changed.map((field) => [field.name, fieldValueOf(field, values[field.name] ?? '')]))
}

/** A list filter's choice as the value it filters by: '' (any) is no filter. */
export function filterValueOf(field: RecordField | undefined, choice: string): string | boolean | null {
  if (choice === '') return null
  if (field?.type === 'boolean') return choice === TRUE ? true : choice === FALSE ? false : null
  return choice
}

/** The options of a boolean filter, by value. */
export const BOOLEAN_FILTER_VALUES = { yes: TRUE, no: FALSE } as const

/** `base`, plus each entry of `extra` that holds a value. */
export function mergedWhere(base: Where | undefined, extra: Readonly<Record<string, string | number | boolean | null>>): Where {
  const set = Object.entries(extra).filter((entry): entry is [string, string | number | boolean] => entry[1] !== null)
  return { ...(base ?? {}), ...Object.fromEntries(set) }
}
