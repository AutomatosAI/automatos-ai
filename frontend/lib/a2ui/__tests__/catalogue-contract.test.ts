/**
 * PRD-300 §5.14 (US-208, US-221) — the TypeScript catalogue held to the contract file the server's catalogue is held
 * to.
 *
 * orchestrator/contracts/a2ui-pages-catalogue.json lists each component of core's catalogue with its properties in
 * order, which are required and which bind; a backend test holds it to `describe_catalogue()`. Here all thirteen
 * are held to ./apis.ts: the same names in the same order, the same properties in the same order, the same required
 * ones, and a property binds in the file exactly when its schema here lets a `DataBinding` in (at any depth: a
 * Chart's series hold their points). The seven a dashboard may hold are the file's `on: "any"` ones, and the six a
 * module's page adds are its `on: "module"` ones.
 */
import { readFileSync } from 'fs'
import path from 'path'
import { describe, expect, it } from 'vitest'
import { z } from 'zod'
import { CommonSchemas } from '@a2ui/web_core/v1_0'

import { DASHBOARD_APIS, PAGE_APIS, RECORD_APIS } from '../apis'
import { PAGES_CATALOG_ID } from '../catalog-id'

const CONTRACT = path.resolve(__dirname, '..', '..', '..', '..', 'orchestrator', 'contracts', 'a2ui-pages-catalogue.json')
const ON_ANY = 'any'
const ON_MODULE = 'module'

interface ContractProperty {
  readonly name: string
  readonly required: boolean
  readonly binds: boolean
}

interface ContractComponent {
  readonly name: string
  readonly on: string
  readonly properties: readonly ContractProperty[]
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function propertyOf(value: unknown): ContractProperty {
  if (!isRecord(value) || typeof value.name !== 'string') throw new Error('a property without a name')
  if (typeof value.required !== 'boolean' || typeof value.binds !== 'boolean') throw new Error('a property without flags')
  return { name: value.name, required: value.required, binds: value.binds }
}

function componentOf(value: unknown): ContractComponent {
  if (!isRecord(value) || typeof value.name !== 'string' || typeof value.on !== 'string') {
    throw new Error('a component without a name or an "on"')
  }
  if (!Array.isArray(value.properties)) throw new Error(`${value.name} has no list of properties`)
  return { name: value.name, on: value.on, properties: value.properties.map(propertyOf) }
}

function readContract(): { readonly catalogId: unknown; readonly components: readonly ContractComponent[] } {
  const parsed: unknown = JSON.parse(readFileSync(CONTRACT, 'utf8'))
  if (!isRecord(parsed) || !Array.isArray(parsed.components)) throw new Error('the contract file has no components')
  return { catalogId: parsed.catalog_id, components: parsed.components.map(componentOf) }
}

/** Whether a value of `schema`, or a value inside it, may be a binding to the page's data. */
function mayBind(schema: z.ZodTypeAny): boolean {
  if (schema === CommonSchemas.DataBinding) return true
  if (schema instanceof z.ZodOptional) return mayBind(schema.unwrap())
  if (schema instanceof z.ZodEffects) return mayBind(schema.innerType())
  if (schema instanceof z.ZodUnion) return schema.options.some(mayBind)
  if (schema instanceof z.ZodArray) return mayBind(schema.element)
  if (schema instanceof z.ZodRecord) return mayBind(schema.valueSchema)
  if (schema instanceof z.ZodObject) return shapeOf(schema).some(mayBind)
  return false
}

function shapeOf(schema: z.AnyZodObject): z.ZodTypeAny[] {
  const shape: z.ZodRawShape = schema.shape
  return Object.values(shape)
}

const contract = readContract()
const namesOn = (on: string) => contract.components.filter((component) => component.on === on).map((component) => component.name)
const entryOf = (name: string) => contract.components.find((component) => component.name === name)
const EVERY_API = PAGE_APIS.map((api) => [api.name, api] as const)

describe('the TypeScript catalogue and the contract file (PRD-300 US-208, US-221)', () => {
  it('name the same catalogue', () => {
    expect(contract.catalogId).toBe(PAGES_CATALOG_ID)
  })

  it('hold the same thirteen components, in the same order', () => {
    expect(PAGE_APIS).toHaveLength(13)
    expect(PAGE_APIS.map((api) => api.name)).toEqual(contract.components.map((component) => component.name))
  })

  it('hold the same components a dashboard may use, and the same six only a module page uses', () => {
    expect(DASHBOARD_APIS.map((api) => api.name)).toEqual(namesOn(ON_ANY))
    expect(RECORD_APIS.map((api) => api.name)).toEqual(namesOn(ON_MODULE))
  })

  it.each(EVERY_API)('%s has the same properties, in order', (name, api) => {
    expect(Object.keys(api.schema.shape)).toEqual(entryOf(name)?.properties.map((property) => property.name))
  })

  it.each(EVERY_API)('%s requires what the file requires', (name, api) => {
    const entry = entryOf(name)
    const shape: Record<string, z.ZodTypeAny> = api.schema.shape
    const required = Object.entries(shape).filter(([, schema]) => !schema.isOptional()).map(([key]) => key)
    expect(required).toEqual(entry?.properties.filter((property) => property.required).map((property) => property.name))
  })

  it.each(EVERY_API)('%s binds what the file says binds', (name, api) => {
    const entry = entryOf(name)
    const shape: Record<string, z.ZodTypeAny> = api.schema.shape
    const binding = Object.entries(shape).filter(([, schema]) => mayBind(schema)).map(([key]) => key)
    expect(binding).toEqual(entry?.properties.filter((property) => property.binds).map((property) => property.name))
  })
})
