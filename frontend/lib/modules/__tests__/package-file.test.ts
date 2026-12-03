/**
 * PRD-288 D24 — a module package file, read in the browser: the shape `PUT /api/modules/{id}/package` takes is
 * accepted with the manifest's own `module.id`; a file off that shape is refused with one plain sentence; the
 * body sent carries `services_confirmed` only for a module that has a service part.
 */
import { describe, expect, it } from 'vitest'

import {
  PACKAGE_BAD_FILES,
  PACKAGE_BAD_SIGNATURE,
  PACKAGE_EMPTY,
  PACKAGE_NOT_JSON,
  PACKAGE_NOT_OBJECT,
  PACKAGE_NO_MANIFEST,
  PACKAGE_NO_MODULE_ID,
  PACKAGE_TOO_BIG,
} from '../labels'
import { PACKAGE_FILE_MAX_BYTES, packageBody, readPackageFile, readPackageText } from '../package-file'
import { PACKAGE_FILES, PACKAGE_SIGNATURE, packageManifest, packageText } from './package-fixture'

describe('a package file that has the shape', () => {
  it('gives the manifest’s module id, name and version, its files and its signature', () => {
    const read = readPackageText(packageText())
    expect(read).toEqual({
      ok: true,
      pkg: {
        moduleId: 'automatos.example',
        name: 'Example',
        version: '0.1.0',
        hasServices: false,
        manifest: packageManifest(),
        files: PACKAGE_FILES,
        signature: PACKAGE_SIGNATURE,
      },
    })
  })

  it('takes a package with no files and no signature: the module is then known, unsigned', () => {
    const read = readPackageText(JSON.stringify({ manifest: packageManifest() }))
    expect(read.ok && read.pkg.files).toEqual({})
    expect(read.ok && read.pkg.signature).toBeNull()
  })

  it('says when a part is a service, so the "Services installed" box shows', () => {
    const read = readPackageText(packageText({ services: true }))
    expect(read.ok && read.pkg.hasServices).toBe(true)
  })
})

describe('a file off the shape is refused with a sentence', () => {
  it.each([
    ['empty', '', PACKAGE_EMPTY],
    ['only white space', '  \n ', PACKAGE_EMPTY],
    ['not JSON', 'not json {', PACKAGE_NOT_JSON],
    ['a list', '[]', PACKAGE_NOT_OBJECT],
    ['no manifest', JSON.stringify({ files: {} }), PACKAGE_NO_MANIFEST],
    ['a manifest that is a list', JSON.stringify({ manifest: [] }), PACKAGE_NO_MANIFEST],
    ['no module id', JSON.stringify({ manifest: { ...packageManifest(), module: { parts: [] } } }), PACKAGE_NO_MODULE_ID],
    ['files as a list', JSON.stringify({ manifest: packageManifest(), files: ['a'] }), PACKAGE_BAD_FILES],
    ['a file that is not text', JSON.stringify({ manifest: packageManifest(), files: { 'a.json': 1 } }), PACKAGE_BAD_FILES],
    ['a signature that is text', JSON.stringify({ manifest: packageManifest(), signature: 'sig' }), PACKAGE_BAD_SIGNATURE],
  ])('%s', (_name, text, reason) => {
    expect(readPackageText(text)).toEqual({ ok: false, reason })
  })
})

describe('reading a chosen file', () => {
  it('reads its text and checks it', async () => {
    const read = await readPackageFile(new Blob([packageText()], { type: 'application/json' }))
    expect(read.ok && read.pkg.moduleId).toBe('automatos.example')
  })

  it('refuses an empty file with its own sentence', async () => {
    await expect(readPackageFile(new Blob([]))).resolves.toEqual({ ok: false, reason: PACKAGE_EMPTY })
  })

  it('refuses a file at the size cap before reading it', async () => {
    // Not a Blob: reading it would fail, so this answer proves nothing was read.
    const huge = { size: PACKAGE_FILE_MAX_BYTES } as Blob
    await expect(readPackageFile(huge)).resolves.toEqual({ ok: false, reason: PACKAGE_TOO_BIG })
  })

  it('reads a file just under the cap', async () => {
    const text = packageText()
    const padded = new Blob([text, ' '.repeat(PACKAGE_FILE_MAX_BYTES - text.length - 1)])
    const read = await readPackageFile(padded)
    expect(read.ok).toBe(true)
  })
})

describe('the body sent', () => {
  it('confirms services only for a module that has a service part', () => {
    const plain = readPackageText(packageText())
    const service = readPackageText(packageText({ services: true }))
    if (!plain.ok || !service.ok) throw new Error('the fixture should read')

    expect(packageBody(plain.pkg, true)).toEqual({
      manifest: packageManifest(),
      files: PACKAGE_FILES,
      signature: PACKAGE_SIGNATURE,
      services_confirmed: false,
    })
    expect(packageBody(service.pkg, true).services_confirmed).toBe(true)
    expect(packageBody(service.pkg, false).services_confirmed).toBe(false)
  })
})
