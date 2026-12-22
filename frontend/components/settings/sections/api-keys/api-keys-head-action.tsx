"use client";

/**
 * PRD-293 US-409 — the one action in the head of Settings → API keys: "Create API key". It opens the create form
 * (the key is made under step-up, PRD-261 A-07f), then shows the new key's value once, with copy; Done forgets
 * it. The value is held only while that box is open, is never put in the list's cache and never logged. After a
 * key is made the section's list is read again. A reader has no such action. PRD-299 US-204: for a key with
 * mcp:connect the same box shows the address and the lines its AI client is given, with the key in them.
 */
import { useState } from "react";
import { Plus } from "lucide-react";

import { CreatedKeyDialog } from "@/components/settings/api-keys/created-key-dialog";
import { PART_BUTTON } from "@/components/settings/parts/chips";
import type { SectionBodyProps } from "@/components/settings/shell/section-bodies";
import { Button } from "@/components/ui/button";
import { ConnectClientLines } from "./connect-client-lines";
import { CREATE_KEY } from "./copy";
import { CreateKeyDialog } from "./create-key-dialog";
import { useReloadKeys } from "./use-api-keys-read";
import type { CreatedKey } from "./use-create-key";

function CreateKeyAction() {
  const [createOpen, setCreateOpen] = useState(false);
  const [createdKey, setCreatedKey] = useState<CreatedKey | null>(null);
  const reload = useReloadKeys();
  return (
    <>
      <Button type="button" className={PART_BUTTON} onClick={() => setCreateOpen(true)}>
        <Plus className="h-4 w-4" aria-hidden="true" />
        {CREATE_KEY}
      </Button>
      <CreateKeyDialog open={createOpen} setOpen={setCreateOpen} onCreated={setCreatedKey} refresh={reload} />
      <CreatedKeyDialog createdKey={createdKey?.secret ?? null} onClose={() => setCreatedKey(null)}>
        {createdKey?.connect && <ConnectClientLines {...createdKey.connect} secret={createdKey.secret} />}
      </CreatedKeyDialog>
    </>
  );
}

export function ApiKeysHeadAction({ readOnly }: SectionBodyProps) {
  return readOnly ? null : <CreateKeyAction />;
}
