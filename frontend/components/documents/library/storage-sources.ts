/**
 * PRD-315 4.11: where the Library's documents are stored. "All documents" is every document the workspace holds,
 * those a drive's sync brought included; "Automatos storage" is what people uploaded and agents wrote; a drive is its
 * own folders, as the drive holds them, with what is synced marked.
 */
import type { useCloudConnections } from '@/hooks/use-cloud-storage'
import { dateValue } from '@/lib/dashboards/format'

/** A cloud drive the workspace has connected. */
export type DriveConnection = NonNullable<ReturnType<typeof useCloudConnections>['data']>[number]

export const ALL_STORAGE = 'all'
export const AUTOMATOS_STORAGE = 'automatos'
const DRIVE_PREFIX = 'drive-'

/** What the filter holds: one of the two above, or a drive's (`driveStorage`). */
export type StorageChoice = string

export function driveStorage(drive: Pick<DriveConnection, 'id'>): StorageChoice {
  return `${DRIVE_PREFIX}${drive.id}`
}

export interface DriveBrand {
  readonly name: string
  readonly logo?: string
}

/** The drives whose names are not their code with a capital letter, or that have a logo here. */
const DRIVE_BRANDS: Readonly<Record<string, DriveBrand>> = {
  GOOGLEDRIVE: { name: 'Google Drive', logo: '/logos/GoogleDrive.png' },
  DROPBOX: { name: 'Dropbox', logo: '/logos/Dropbox.png' },
  ONEDRIVE: { name: 'OneDrive', logo: '/logos/OneDrive.png' },
  BOX: { name: 'Box', logo: '/logos/Box.png' },
  NEXTCLOUD: { name: 'Nextcloud', logo: '/logos/Nextcloud.png' },
  SHAREPOINT: { name: 'SharePoint' },
  ICLOUD: { name: 'iCloud' },
  PCLOUD: { name: 'pCloud' },
  OWNCLOUD: { name: 'ownCloud' },
}

/** A drive's name and logo from its code ("GOOGLEDRIVE"); a code not listed is written with a capital letter. */
export function driveBrand(code: string): DriveBrand {
  const known = DRIVE_BRANDS[code.toUpperCase()]
  return known ?? { name: `${code.charAt(0).toUpperCase()}${code.slice(1).toLowerCase()}` }
}

/** The server writes a synced document as made by this, then the drive's code (api/document_counts.py). */
const SYNCED_BY_PREFIX = 'cloud_sync_'

/** The drive a document was synced from, or null for one that was uploaded or written by an agent. */
export function syncedFrom(createdBy: string | null | undefined): string | null {
  return createdBy?.startsWith(SYNCED_BY_PREFIX) ? driveBrand(createdBy.slice(SYNCED_BY_PREFIX.length)).name : null
}

function syncedCount(count: number): string {
  return count === 1 ? '1 document synced' : `${count.toLocaleString()} documents synced`
}

/** What a drive's box said, as one line: how much of it is synced, from which folder, and when it last was. */
export function driveState(drive: DriveConnection, rootFolder: string | undefined): string {
  const lastSync = drive.last_successful_sync ? `Last synced ${dateValue(drive.last_successful_sync, true)}` : 'Not synced yet'
  return [syncedCount(drive.total_documents_synced), rootFolder ? `From ${rootFolder}` : null, lastSync]
    .filter((part) => part !== null)
    .join(' · ')
}
