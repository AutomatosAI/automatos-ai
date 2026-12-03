/**
 * PRD-288 D24 — a module package file for the "Add a module" tests: the manifest's shape is the backend
 * tests' (orchestrator/tests/helpers_prd288_w1_modules.py `manifest`), trimmed to what the browser reads.
 * The signature is plainly not a real one.
 */
import { MODULE_ID } from './module-row-fixture'

export const PACKAGE_FILES: Readonly<Record<string, string>> = { 'records.json': '{"types": []}' }
export const PACKAGE_SIGNATURE = { key_id: 'key-in-the-test', signature: 'signature-in-the-test' }

const DATA_PART = { socket: 'records', form: 'data', files: [{ path: 'records.json', sha256: 'digest-in-the-test' }] }
const SERVICE_PART = { socket: 'service', form: 'service', chart: 'charts/worker', images: ['worker'] }

export function packageManifest({ services = false }: { services?: boolean } = {}) {
  return {
    bundle: 1,
    type: 'module',
    version: '0.1.0',
    name: 'Example',
    module: {
      schema: 'automatos-module/v1',
      id: MODULE_ID,
      parts: services ? [DATA_PART, SERVICE_PART] : [DATA_PART],
    },
  }
}

/** The file's text: `{manifest, files, signature}`. */
export function packageText({ services = false }: { services?: boolean } = {}): string {
  return JSON.stringify({ manifest: packageManifest({ services }), files: PACKAGE_FILES, signature: PACKAGE_SIGNATURE })
}
