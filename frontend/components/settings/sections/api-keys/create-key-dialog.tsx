"use client";

/**
 * The "Create API key" dialog, opened from the head of Settings → API keys. It owns the form; closing it from the dialog itself (Escape, the
 * overlay, the close button) clears the form, while Cancel only closes it. PRD-299 US-204: it reads what a server
 * key may be given (`GET /api/api-keys/scopes`) while it is open, for the server-key scopes and "Connect an AI client or CLI".
 */
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogDescription,
  DialogFooter,
} from "@/components/ui/dialog";
import { Loader2 } from "lucide-react";
import { ConnectClientField } from "./connect-client-field";
import {
  AllowedDomainsField,
  ExpiryField,
  KeyNameField,
  KeyPermissionsField,
  KeyTypeField,
  ModelAllowListField,
  RateLimitField,
} from "./create-key-fields";
import { useCreateKey, useCreateKeyForm, type CreatedKey } from "./use-create-key";
import { useKeyScopesRead } from "./use-key-scopes-read";

interface CreateKeyDialogProps {
  open: boolean;
  setOpen: (open: boolean) => void;
  /** Shows the new key's secret, once, with what its AI client is given for a key with mcp:connect. */
  onCreated: (created: CreatedKey) => void;
  /** Reloads the key list after a key is created. */
  refresh: () => Promise<void>;
}

/** The create-key form in a dialog; Create Key mints the key under step-up. */
export function CreateKeyDialog({ open, setOpen, onCreated, refresh }: CreateKeyDialogProps) {
  const form = useCreateKeyForm();
  const scopes = useKeyScopesRead(open);
  const { createLoading, handleCreate } = useCreateKey({
    form,
    onCreated,
    mcp: scopes.data?.mcp,
    close: () => setOpen(false),
    refresh,
  });

  return (
    <Dialog
      open={open}
      onOpenChange={(open) => {
        setOpen(open);
        if (!open) form.resetForm();
      }}
    >
      <DialogContent className="sm:max-w-lg max-h-[85vh] overflow-y-auto">
        <DialogHeader>
          <DialogTitle>Create API key</DialogTitle>
          <DialogDescription>
            A new key for calling this workspace&apos;s API. Its value is shown once, when it is made.
          </DialogDescription>
        </DialogHeader>

        <div className="space-y-5 py-4">
          {/* Name */}
          <KeyNameField form={form} />

          {/* Key Type */}
          <KeyTypeField form={form} />

          {/* Permissions */}
          <KeyPermissionsField form={form} scopes={scopes} />

          {/* Connect an AI client or CLI (server keys only; PRD-299 US-204 / PRD-302 US-302-12) */}
          {form.formKeyType === "server" && <ConnectClientField form={form} scopes={scopes} />}

          {/* Allowed Domains (public keys only) */}
          {form.formKeyType === "public" && <AllowedDomainsField form={form} />}

          {/* Allowed models (server keys only; PRD-287 US-408) */}
          {form.formKeyType === "server" && <ModelAllowListField form={form} />}

          {/* Rate Limit */}
          <RateLimitField form={form} />

          {/* Expiry */}
          <ExpiryField form={form} />
        </div>

        <DialogFooter>
          <Button
            variant="outline"
            onClick={() => setOpen(false)}
            disabled={createLoading}
          >
            Cancel
          </Button>
          <Button onClick={handleCreate} disabled={createLoading}>
            {createLoading && (
              <Loader2 className="h-4 w-4 mr-2 animate-spin" />
            )}
            Create Key
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
