/**
 * PRD-288 D24 — a module package file, read in the browser before anything is sent.
 *
 * The file is JSON: `{ manifest, files, signature }`, the body `PUT /api/modules/{id}/package` takes
 * (orchestrator/api/module_packages.py `PackageBody`) without `services_confirmed`, which the person ticks.
 * Only the shape is checked here: the manifest an object, the files an object of path to text (none is
 * allowed: the module is then known and not installed), the signature an object or left out. The module
 * id is the manifest's `module.id` (services/module_host/manifest.py `parse_manifest`); the server checks
 * everything else and answers with what to change.
 *
 * A manifest needs the "Services installed" tick box when one of its parts has the form `service`
 * (services/module_host/presence.py `has_service_part`).
 */
import { readText } from '@/lib/theme-host/looks/transfer'

import {
  PACKAGE_BAD_FILES,
  PACKAGE_BAD_SIGNATURE,
  PACKAGE_NOT_JSON,
  PACKAGE_NOT_OBJECT,
  PACKAGE_NO_MANIFEST,
  PACKAGE_NO_MODULE_ID,
  PACKAGE_UNREADABLE,
} from './labels'
import type { ModulePackageBody } from './types'

/** The manifest's key for the module's own body (marketplace_bundles/schema.py `MODULE_TYPE`). */
const MODULE_KEY = 'module'
/** A part's form that is a program of its own (services/module_host/manifest.py `FORM_SERVICE`). */
const SERVICE_FORM = 'service'

type JsonObject = Readonly<Record<string, unknown>>

/** A package file that passed the shape check, with what the dialog shows of it. */
export interface ModulePackageFile {
  readonly moduleId: string
  readonly name: string | null
  readonly version: string | null
  readonly hasServices: boolean
  readonly manifest: JsonObject
  readonly files: Readonly<Record<string, string>>
  readonly signature: JsonObject | null
}

export type PackageFileRead =
  | { readonly ok: true; readonly pkg: ModulePackageFile }
  | { readonly ok: false; readonly reason: string }

function isObject(value: unknown): value is JsonObject {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function textOrNull(value: unknown): string | null {
  return typeof value === 'string' && value !== '' ? value : null
}

function refused(reason: string): PackageFileRead {
  return { ok: false, reason }
}

function parseJson(text: string): { readonly ok: boolean; readonly value?: unknown } {
  try {
    return { ok: true, value: JSON.parse(text) as unknown }
  } catch {
    return { ok: false } // the caller refuses it with a sentence: the file is not JSON
  }
}

function moduleBodyOf(manifest: JsonObject): JsonObject | null {
  const body = manifest[MODULE_KEY]
  return isObject(body) ? body : null
}

function hasServicePart(moduleBody: JsonObject): boolean {
  const parts = moduleBody.parts
  return Array.isArray(parts) && parts.some((part) => isObject(part) && part.form === SERVICE_FORM)
}

function filesOf(value: unknown): Readonly<Record<string, string>> | null {
  if (value === undefined || value === null) return {}
  if (!isObject(value)) return null
  return Object.values(value).every((text) => typeof text === 'string') ? (value as Record<string, string>) : null
}

function signatureOf(value: unknown): { readonly ok: boolean; readonly signature: JsonObject | null } {
  if (value === undefined || value === null) return { ok: true, signature: null }
  return isObject(value) ? { ok: true, signature: value } : { ok: false, signature: null }
}

/** A package file's text, checked for its shape: the package, or the sentence that refuses it. */
export function readPackageText(text: string): PackageFileRead {
  const parsed = parseJson(text)
  if (!parsed.ok) return refused(PACKAGE_NOT_JSON)
  const data = parsed.value
  if (!isObject(data)) return refused(PACKAGE_NOT_OBJECT)
  const manifest = data.manifest
  if (!isObject(manifest)) return refused(PACKAGE_NO_MANIFEST)
  const moduleBody = moduleBodyOf(manifest)
  const moduleId = textOrNull(moduleBody?.id)
  if (moduleBody === null || moduleId === null) return refused(PACKAGE_NO_MODULE_ID)
  const files = filesOf(data.files)
  if (files === null) return refused(PACKAGE_BAD_FILES)
  const signature = signatureOf(data.signature)
  if (!signature.ok) return refused(PACKAGE_BAD_SIGNATURE)
  return {
    ok: true,
    pkg: {
      moduleId,
      name: textOrNull(manifest.name),
      version: textOrNull(manifest.version),
      hasServices: hasServicePart(moduleBody),
      manifest,
      files,
      signature: signature.signature,
    },
  }
}

/** A chosen file, read and checked; a file the browser cannot read is refused with a sentence. */
export async function readPackageFile(file: Blob): Promise<PackageFileRead> {
  try {
    return readPackageText(await readText(file))
  } catch (error) {
    console.warn("[modules] add a module: the package file couldn't be read", error)
    return refused(PACKAGE_UNREADABLE)
  }
}

/** The body `PUT /api/modules/{id}/package` takes; services are confirmed only for a module that has them. */
export function packageBody(pkg: ModulePackageFile, servicesConfirmed: boolean): ModulePackageBody {
  return {
    manifest: pkg.manifest,
    files: pkg.files,
    signature: pkg.signature,
    services_confirmed: pkg.hasServices && servicesConfirmed,
  }
}
