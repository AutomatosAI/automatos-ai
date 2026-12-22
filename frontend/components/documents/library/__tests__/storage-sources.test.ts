/** PRD-315 4.11 — a drive by its own name, what was synced from it, and how it stands in one line. */
import { describe, expect, it } from 'vitest'

import { dateValue } from '@/lib/dashboards/format'

import { driveBrand, driveState, driveStorage, syncedFrom, type DriveConnection } from '../storage-sources'

const DRIVE: DriveConnection = { id: 7, app_name: 'GOOGLEDRIVE', status: 'active', sync_enabled: true, total_documents_synced: 0 }

describe('a drive', () => {
  it('has its own name, whatever the case of its code, and a code not listed is written as a word', () => {
    expect(['GOOGLEDRIVE', 'dropbox', 'SHAREPOINT', 'MEGA'].map((code) => driveBrand(code).name)).toEqual(['Google Drive', 'Dropbox', 'SharePoint', 'Mega'])
  })

  it('is told apart from another of the same kind by its connection', () => {
    expect(driveStorage(DRIVE)).not.toBe(driveStorage({ id: 8 }))
  })

  it('says how much is synced, from which folder and when', () => {
    expect(driveState(DRIVE, undefined)).toBe('0 documents synced · Not synced yet')
    const synced = { ...DRIVE, total_documents_synced: 1204, last_successful_sync: '2020-10-01T09:00:00Z' }
    expect(driveState(synced, '/Contracts')).toBe(
      `1,204 documents synced · From /Contracts · Last synced ${dateValue('2020-10-01T09:00:00Z', true)}`,
    )
  })
})

describe('where a document came from', () => {
  it('is the drive whose sync made it, and nothing for one a person or an agent made', () => {
    expect(syncedFrom('cloud_sync_ONEDRIVE')).toBe('OneDrive')
    expect(['user_1', '', null, undefined].map(syncedFrom)).toEqual([null, null, null, null])
  })
})
