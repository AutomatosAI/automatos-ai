"use client";

/**
 * PRD-293 US-409, §4.5 — revoking one key from its row: the row's Revoke button opens the dangerous action's
 * confirm (`ConfirmWithTick`, the box `DangerAction` opens), which lists what stops and has a box to tick before
 * its button works. A refusal stays in the box with the server's sentence; on success the list is read again.
 * It takes no part in the section's Save.
 */
import { useState } from "react";
import { toast } from "sonner";

import type { SdkApiKey } from "@/components/settings/api-keys/api-key-types";
import { DESTRUCTIVE_OUTLINE_BUTTON } from "@/components/settings/parts/chips";
import { ConfirmWithTick } from "@/components/settings/parts/confirm-with-tick";
import { useInstantSave } from "@/components/settings/parts/use-instant-save";
import { Button } from "@/components/ui/button";
import { KEY_REVOKED_TOAST, REVOKE, revokeLabel, revokeWords } from "./copy";
import { revokeKey } from "./use-api-keys-read";

interface RevokeKeyButtonProps {
  readonly apiKey: Pick<SdkApiKey, "id" | "name">;
  /** Reads the list again once the key is revoked. */
  readonly onRevoked: () => Promise<void>;
}

export function RevokeKeyButton({ apiKey, onRevoked }: RevokeKeyButtonProps) {
  const [open, setOpen] = useState(false);
  const action = useInstantSave();
  const confirmed = async () => {
    if (!(await action.run(() => revokeKey(apiKey.id)))) return;
    setOpen(false);
    toast.success(KEY_REVOKED_TOAST);
    await onRevoked();
  };
  return (
    <>
      <Button
        type="button"
        variant="outline"
        className={DESTRUCTIVE_OUTLINE_BUTTON}
        aria-label={revokeLabel(apiKey.name)}
        onClick={() => { action.reset(); setOpen(true); }}
      >
        {REVOKE}
      </Button>
      <ConfirmWithTick
        open={open}
        words={revokeWords(apiKey.name)}
        busy={action.phase === "saving"}
        refused={action.refused}
        onConfirm={() => { void confirmed(); }}
        onCancel={() => setOpen(false)}
      />
    </>
  );
}
