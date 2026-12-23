"use client";

/**
 * PRD-293 US-409 (D22) — the address the Webhooks section shows: the workspace read's (`webhookUrl`), except after
 * a replace, when it is the address the replace answered until the workspace read gives that same address.
 *
 * Why it outlives the section: reading the workspace again (on Done) marks it as loading, and the Settings page
 * then draws its loading shape in place of every section, so the section is drawn anew. Should that read fail, the
 * workspace provider keeps its old value: the old address, which stopped working at the replace. So the answered
 * address is held here, in this module (the tab's memory, never browser storage), for one workspace, and is
 * forgotten as soon as the workspace read gives it back.
 */
import { useCallback, useEffect, useState } from "react";

interface Kept {
  readonly workspaceId: string;
  readonly address: string;
}

let held: Kept | null = null;

/** Forgets a held address (the read gave it back). */
export function forgetReplacedAddress(): void {
  held = null;
}

export interface ShownAddress {
  /** The address to show; undefined when the server left it out for this person's role. */
  readonly shown: string | undefined;
  /** Holds the address a replace answered for this workspace. */
  readonly keep: (address: string | null) => void;
}

export function useShownAddress(workspaceId: string | undefined, fromRead: string | undefined): ShownAddress {
  const [kept, setKept] = useState<Kept | null>(held);
  const mine = kept !== null && kept.workspaceId === workspaceId ? kept : null;

  useEffect(() => {
    if (mine === null || mine.address !== fromRead) return;
    forgetReplacedAddress();
    setKept(null);
  }, [mine, fromRead]);

  const keep = useCallback((address: string | null) => {
    if (!workspaceId) return;
    const next = address ? { workspaceId, address } : null;
    held = next;
    setKept(next);
  }, [workspaceId]);

  return { shown: mine?.address ?? fromRead, keep };
}
