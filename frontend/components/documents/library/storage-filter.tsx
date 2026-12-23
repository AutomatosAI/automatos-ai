'use client'

import { useMemo } from 'react'
import Link from 'next/link'
import { Cloud, HardDrive, Settings2 } from 'lucide-react'

import { FOCUS_RING, TOUCH_TARGET } from '@/components/shared/fold/chips'
import { Button } from '@/components/ui/button'
import { ToolLogo } from '@/components/ui/tool-logo'
import { cn } from '@/lib/utils'

import { FilterChips, type FilterChip } from '../filter-chips'

import {
  ALL_DOCUMENTS, AUTOMATOS_STORAGE_NAME, CONNECT_DRIVE, DRIVES_UNREAD, MANAGE_DRIVES, READING_DRIVES, STORAGE_GROUP, TRY_AGAIN,
} from './library-copy'
import { ALL_STORAGE, AUTOMATOS_STORAGE, driveBrand, driveStorage, type DriveConnection, type StorageChoice } from './storage-sources'

/** Where a drive is connected and disconnected. */
const TOOLS_PAGE = '/tools'
const LOGO_SIZE = 18

interface StorageFilterProps {
  readonly storage: StorageChoice
  readonly drives: readonly DriveConnection[]
  readonly reading: boolean
  /** Why the drives could not be read, or null. */
  readonly error: unknown
  readonly onRetry: () => void
  readonly onChange: (storage: StorageChoice) => void
}

function driveChip(drive: DriveConnection): FilterChip {
  const { name, logo } = driveBrand(drive.app_name)
  const icon = logo
    ? <span aria-hidden="true"><ToolLogo logo={logo} name={name} size={LOGO_SIZE} showBackground={false} /></span>
    : <Cloud className="w-3.5 h-3.5" aria-hidden="true" />
  return { value: driveStorage(drive), label: name, icon }
}

/** PRD-315 4.11: where the documents are stored, as a filter over the list; and the way to connect or remove a drive. */
export function StorageFilter({ storage, drives, reading, error, onRetry, onChange }: StorageFilterProps) {
  const chips = useMemo<FilterChip[]>(() => [
    { value: ALL_STORAGE, label: ALL_DOCUMENTS },
    { value: AUTOMATOS_STORAGE, label: AUTOMATOS_STORAGE_NAME, icon: <HardDrive className="w-3.5 h-3.5" aria-hidden="true" /> },
    ...drives.map(driveChip),
  ], [drives])
  // "Connect" only where it is known that there is none.
  const noDrive = drives.length === 0 && !reading && !error
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <FilterChips label={STORAGE_GROUP} chips={chips} value={storage} onChange={onChange} />
        <Link href={TOOLS_PAGE} className={cn('inline-flex items-center gap-1.5 rounded-sm text-sm underline underline-offset-4 hover:text-muted-foreground', FOCUS_RING, TOUCH_TARGET)}>
          {noDrive ? <Cloud className="w-4 h-4" aria-hidden="true" /> : <Settings2 className="w-4 h-4" aria-hidden="true" />}
          {noDrive ? CONNECT_DRIVE : MANAGE_DRIVES}
        </Link>
        {reading && <span role="status" className="text-sm text-muted-foreground">{READING_DRIVES}</span>}
      </div>
      {error ? (
        <div role="alert" className="flex flex-wrap items-center gap-3 text-sm text-destructive">
          <span>{error instanceof Error ? `${DRIVES_UNREAD}: ${error.message}` : DRIVES_UNREAD}</span>
          <Button type="button" variant="outline" size="sm" className={TOUCH_TARGET} onClick={onRetry}>{TRY_AGAIN}</Button>
        </div>
      ) : null}
    </div>
  )
}
