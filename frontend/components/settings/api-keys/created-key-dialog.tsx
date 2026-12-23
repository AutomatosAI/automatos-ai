"use client";

/**
 * The one-time "API Key Created" dialog: the new secret with a copy button and the warning that
 * it will not be shown again. PRD-288: Settings › Modules shows a module's new key through it, with
 * its own title and sentence. PRD-299 US-204: Settings › API keys puts what an AI client is given under
 * the key (its `children`) when the key holds mcp:connect.
 */
import type { ReactNode } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogDescription,
  DialogFooter,
} from "@/components/ui/dialog";
import { AlertTriangle, Check } from "lucide-react";
import { CopyButton } from "./copy-button";

const KEY_COPY_LABEL = "Copy the key";
const DEFAULT_TITLE = "API Key Created";
const DEFAULT_DESCRIPTION = "Copy your API key now. It will not be shown again.";

interface CreatedKeyDialogProps {
  /** The new key's secret; the dialog is open while it is set. */
  createdKey: string | null;
  /** Forgets the secret (closes the dialog). */
  onClose: () => void;
  /** The dialog's title; "API Key Created" when not given. */
  title?: string;
  /** The sentence under the title; the API keys one when not given. */
  description?: string;
  /** Shown under the key, inside the same box (what a client is given for a key with mcp:connect). */
  children?: ReactNode;
}

/** Shows a just-created key's secret once, with copy-to-clipboard; Done forgets it. */
export function CreatedKeyDialog({
  createdKey,
  onClose,
  title = DEFAULT_TITLE,
  description = DEFAULT_DESCRIPTION,
  children,
}: CreatedKeyDialogProps) {
  return (
    <Dialog
      open={!!createdKey}
      onOpenChange={(open) => {
        if (!open) onClose();
      }}
    >
      <DialogContent className={children ? "sm:max-w-lg max-h-[85vh] overflow-y-auto" : "sm:max-w-md"}>
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2">
            <Check className="h-5 w-5 text-success" />
            {title}
          </DialogTitle>
          <DialogDescription>{description}</DialogDescription>
        </DialogHeader>

        <div className="space-y-4 py-4">
          {/* Warning */}
          <div className="rounded-lg border border-warning/30 bg-warning/5 p-3 flex items-start gap-2">
            <AlertTriangle className="h-4 w-4 text-warning mt-0.5 shrink-0" />
            <p className="text-xs text-warning/80">
              This key will only be shown once. Copy it now and store it
              securely. You will not be able to retrieve it later.
            </p>
          </div>

          {/* Key display */}
          <div className="flex items-center gap-2">
            <Input
              readOnly
              value={createdKey ?? ""}
              className="font-mono text-xs"
            />
            <CopyButton text={createdKey ?? ""} label={KEY_COPY_LABEL} />
          </div>

          {children}
        </div>

        <DialogFooter>
          <Button onClick={onClose}>
            Done
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
