/**
 * PRD-290 US-204 — who made a record (a `maker` field) and the fields only the module writes, as a
 * described page reads, shows and leaves out of its forms.
 */
import { describe, expect, it } from 'vitest'

import { parseRecord, parseRecordsAnswer } from '../parse'
import type { MakerValue, RecordField } from '../types'
import { isFormField, makerText, shownValue } from '../values'
import { RECORD_ONE, RECORDS, moduleRecord } from './page-fixtures'

type Json = Record<string, unknown>

const MAKER_FIELD: RecordField = {
  name: 'made_by', label: 'Made by', type: 'maker', required: false, sensitive: false, choices: [], of: null,
}
const BY_PERSON: MakerValue = { by: 'person', person: 7, agent: null, module: null, names: { person: 'Ana Silva', agent: null } }
const BY_AGENT: MakerValue = { by: 'agent', person: 7, agent: 3, module: null, names: { person: 'Ana Silva', agent: 'Kube' } }
const BY_MODULE: MakerValue = { by: 'module', person: null, agent: null, module: 'acme.ops' }

describe('who made a record, as plain text', () => {
  it('names the agent and the person it acted for, the person, or the module', () => {
    expect(shownValue(MAKER_FIELD, BY_AGENT)).toBe('Kube for Ana Silva')
    expect(shownValue(MAKER_FIELD, BY_PERSON)).toBe('Ana Silva')
    expect(shownValue(MAKER_FIELD, BY_MODULE)).toBe('the module')
  })

  it('names nobody when the server gave no names, and shows a dash for a record made before the field', () => {
    expect(makerText({ ...BY_AGENT, names: { person: null, agent: null } })).toBe('An agent for Someone')
    expect(makerText({ by: 'person', person: 7, agent: null, module: null })).toBe('Someone')
    expect(shownValue(MAKER_FIELD, null)).toBe('—')
  })
})

describe('reading a maker value and a field the module writes', () => {
  it('reads a record whose maker value carries names, and refuses one off its shape', () => {
    const record = moduleRecord(RECORD_ONE, { summary: 'Disk full', made_by: BY_AGENT })
    expect(parseRecord(JSON.parse(JSON.stringify(record)) as Json)).toEqual(record)
    const offShape = { ...record, data: { made_by: { by: 'robot', person: null, agent: null, module: null } } }
    expect(parseRecord(offShape as unknown as Json)).toBeNull()
    const extraKey = { ...record, data: { made_by: { ...BY_MODULE, note: 'x' } } }
    expect(parseRecord(extraKey as unknown as Json)).toBeNull()
  })

  it('reads a maker field and a field written by the module, and refuses another written_by', () => {
    const served = JSON.parse(JSON.stringify(RECORDS)) as Json
    const types = served.types as Json[]
    const fields = [
      { name: 'made_by', label: 'Made by', type: 'maker', required: false, sensitive: false, choices: [], of: null, written_by: null },
      { name: 'result', label: 'Result', type: 'text', required: false, sensitive: false, choices: [], of: null, written_by: 'module' },
    ]
    const read = parseRecordsAnswer({ ...served, types: [{ ...types[0], fields }] })
    expect(read?.types[0].fields[0].type).toBe('maker')
    expect(read?.types[0].fields[0].written_by).toBeUndefined()
    expect(read?.types[0].fields[1].written_by).toBe('module')
    const other = [{ ...fields[1], written_by: 'person' }]
    expect(parseRecordsAnswer({ ...served, types: [{ ...types[0], fields: other }] })).toBeNull()
  })
})

describe('a form', () => {
  it('has no input for a maker field or a field the module writes', () => {
    expect(isFormField(MAKER_FIELD)).toBe(false)
    expect(isFormField({ ...MAKER_FIELD, type: 'text', written_by: 'module' })).toBe(false)
    expect(isFormField({ ...MAKER_FIELD, type: 'text' })).toBe(true)
  })
})
