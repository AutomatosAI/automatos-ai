'use client'

import { useState, useEffect, useRef } from 'react'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Database, AlertCircle, CheckCircle, Loader2, Plus } from 'lucide-react'
import { toast } from 'sonner'
import type { Credential } from '@/lib/api/credentials'

import {
  credentialTypeLabel,
  dialectForCredential,
  errorReason,
  filterDatabaseCredentials,
  type DatabaseDialect,
} from './database-credential-helpers'
import { InlineCreateDbCredential } from './inline-create-db-credential'

interface AddDatabaseModalProps {
  isOpen: boolean
  onClose: () => void
  onSuccess: () => void
}

export function AddDatabaseModal({ isOpen, onClose, onSuccess }: AddDatabaseModalProps) {
  const [step, setStep] = useState(1)
  const [isLoading, setIsLoading] = useState(false)
  const [credentials, setCredentials] = useState<Credential[]>([])
  const [creatingCredential, setCreatingCredential] = useState(false)
  const [createError, setCreateError] = useState<string | null>(null)
  const [formData, setFormData] = useState({
    name: '',
    description: '',
    credential_id: '',
    dialect: 'postgresql' as DatabaseDialect,
    options: {
      include_samples: true,
      include_stats: true,
      timezone: 'UTC'
    }
  })
  const [testResult, setTestResult] = useState<{ success: boolean; message: string } | null>(null)
  const listEpochRef = useRef(0)

  useEffect(() => {
    if (isOpen) {
      fetchCredentials()
    }
  }, [isOpen])

  const fetchCredentials = async () => {
    const epoch = ++listEpochRef.current
    try {
      // Use apiClient instead of fetch to handle authentication
      const { listAllCredentials } = await import('@/lib/api/list-all-credentials')
      const raw = await listAllCredentials({ active_only: true })
      if (epoch !== listEpochRef.current) return
      setCredentials(filterDatabaseCredentials(raw))
    } catch {
      if (epoch !== listEpochRef.current) return
      setCredentials([])
    }
  }

  const handleSelectCredential = (credentialId: string) => {
    const selected = credentials.find((c) => String(c.id) === credentialId)
    const inferred = selected ? dialectForCredential(selected) : null
    setTestResult(null)
    setCreateError(null)
    setFormData((prev) => ({
      ...prev,
      credential_id: credentialId,
      dialect: inferred ?? prev.dialect,
    }))
  }

  const handleCredentialCreated = (created: Credential) => {
    listEpochRef.current += 1
    const inferred = dialectForCredential(created)
    setCredentials((prev) => {
      const rest = prev.filter((c) => c.id !== created.id)
      return [created, ...rest]
    })
    setCreatingCredential(false)
    setTestResult(null)
    setCreateError(null)
    setFormData((prev) => ({
      ...prev,
      credential_id: String(created.id),
      dialect: inferred ?? prev.dialect,
    }))
  }

  const handleTest = async () => {
    setIsLoading(true)
    setTestResult(null)
    setCreateError(null)
    
    try {
      const apiClient = (await import('@/lib/api-client')).default
      
      const result = await apiClient.request<{ success?: boolean; message?: string }>(`/api/credentials/${formData.credential_id}/test`, {
        method: 'POST'
      })
      
      if (result.success) {
        setTestResult({ success: true, message: result.message || 'Connection successful!' })
        toast.success('Database connection successful!')
      } else {
        setTestResult({ 
          success: false, 
          message: result.message || 'Connection failed'
        })
        toast.error(result.message || 'Connection failed')
      }
    } catch (error: unknown) {
      const message = errorReason(error, 'Failed to test connection')
      setTestResult({
        success: false,
        message
      })
      toast.error(message)
    } finally {
      setIsLoading(false)
    }
  }

  const handleCreate = async () => {
    const selected = credentials.find((c) => String(c.id) === formData.credential_id)
    const expectedDialect = selected ? dialectForCredential(selected) : null
    if (expectedDialect && expectedDialect !== formData.dialect) {
      const msg = `Selected credential is for ${credentialTypeLabel(selected!)}, which does not match database type ${formData.dialect}.`
      setCreateError(msg)
      toast.error(msg)
      return
    }
    setIsLoading(true)
    setCreateError(null)
    
    try {
      // Use apiClient for authenticated requests
      const apiClient = (await import('@/lib/api-client')).default
      
      const source = await apiClient.request<{ source_id?: number; id?: number }>('/api/knowledge/sources/database/', {
        method: 'POST',
        body: JSON.stringify({
          name: formData.name,
          description: formData.description,
          credential_id: parseInt(formData.credential_id, 10),
          dialect: formData.dialect,
          ...formData.options
        })
      })
      
      toast.success('Database source created successfully!')
      
      // Introspect the schema - API returns source_id, not id
      const sourceId = source.source_id || source.id
      if (sourceId) {
        setStep(3)
        await introspectSchema(sourceId)
      } else {
        toast.error('Source created but introspection failed - no ID returned')
      }
      
      onSuccess()
      handleClose()
    } catch (error: unknown) {
      const reason = errorReason(error, 'Failed to create database source')
      setCreateError(reason)
      toast.error(reason)
    } finally {
      setIsLoading(false)
    }
  }

  const introspectSchema = async (sourceId: number) => {
    try {
      const apiClient = (await import('@/lib/api-client')).default
      await apiClient.request(`/api/knowledge/sources/database/${sourceId}/introspect`, {
        method: 'POST'
      })
      toast.success('Schema introspection complete!')
    } catch (error: unknown) {
      toast.error(errorReason(error, 'Failed to introspect schema'))
    }
  }

  const handleClose = () => {
    listEpochRef.current += 1
    setStep(1)
    setCreatingCredential(false)
    setCreateError(null)
    setFormData({
      name: '',
      description: '',
      credential_id: '',
      dialect: 'postgresql',
      options: {
        include_samples: true,
        include_stats: true,
        timezone: 'UTC'
      }
    })
    setTestResult(null)
    onClose()
  }

  return (
    <Dialog open={isOpen} onOpenChange={(open) => { if (!open) handleClose() }}>
      <DialogContent className="sm:max-w-[600px]">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2">
            <Database className="w-5 h-5" />
            Add Database Source
          </DialogTitle>
          <DialogDescription>
            Connect a database to query it with natural language
          </DialogDescription>
        </DialogHeader>

        <div className="py-6">
          {/* Progress Steps */}
          <div className="flex items-center justify-between mb-6">
            <div className="flex items-center">
              <div className={`w-8 h-8 rounded-full flex items-center justify-center ${
                step >= 1 ? 'bg-primary text-primary-foreground' : 'bg-muted'
              }`}>
                1
              </div>
              <span className="ml-2 text-sm">Configure</span>
            </div>
            <div className="flex-1 h-[2px] bg-muted mx-4" />
            <div className="flex items-center">
              <div className={`w-8 h-8 rounded-full flex items-center justify-center ${
                step >= 2 ? 'bg-primary text-primary-foreground' : 'bg-muted'
              }`}>
                2
              </div>
              <span className="ml-2 text-sm">Test</span>
            </div>
            <div className="flex-1 h-[2px] bg-muted mx-4" />
            <div className="flex items-center">
              <div className={`w-8 h-8 rounded-full flex items-center justify-center ${
                step >= 3 ? 'bg-primary text-primary-foreground' : 'bg-muted'
              }`}>
                3
              </div>
              <span className="ml-2 text-sm">Introspect</span>
            </div>
          </div>

          {/* Step 1: Configure */}
          {step === 1 && (
            <div className="space-y-4">
              <div>
                <Label htmlFor="name">Source Name</Label>
                <Input
                  id="name"
                  placeholder="Production Database"
                  value={formData.name}
                  onChange={(e) => setFormData({ ...formData, name: e.target.value })}
                />
              </div>
              
              <div>
                <Label htmlFor="description">Description (Optional)</Label>
                <Input
                  id="description"
                  placeholder="Main application database"
                  value={formData.description}
                  onChange={(e) => setFormData({ ...formData, description: e.target.value })}
                />
              </div>

              <div className="space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <Label htmlFor="credential">Database Credential</Label>
                  {!creatingCredential && (
                    <Button
                      type="button"
                      variant="ghost"
                      size="sm"
                      className="h-7 px-2 text-xs"
                      onClick={() => setCreatingCredential(true)}
                    >
                      <Plus className="mr-1 h-3.5 w-3.5" aria-hidden />
                      New sign-in
                    </Button>
                  )}
                </div>
                <Select 
                  value={formData.credential_id}
                  onValueChange={handleSelectCredential}
                >
                  <SelectTrigger aria-label="Database credential">
                    <SelectValue placeholder="Select a credential" />
                  </SelectTrigger>
                  <SelectContent>
                    {credentials.length === 0 ? (
                      <SelectItem value="none" disabled>
                        No database credentials found
                      </SelectItem>
                    ) : (
                      credentials.map((cred) => (
                        <SelectItem key={cred.id} value={String(cred.id)}>
                          {cred.name} ({credentialTypeLabel(cred)})
                        </SelectItem>
                      ))
                    )}
                  </SelectContent>
                </Select>
                {credentials.length === 0 && !creatingCredential && (
                  <p className="text-xs text-muted-foreground">
                    No PostgreSQL or MySQL sign-ins yet. Press{' '}
                    <button
                      type="button"
                      onClick={() => setCreatingCredential(true)}
                      className="underline hover:text-foreground"
                    >
                      New sign-in
                    </button>{' '}
                    to create one here.
                  </p>
                )}
                {creatingCredential && (
                  <InlineCreateDbCredential
                    defaultDialect={formData.dialect}
                    defaultName={formData.name.trim() || undefined}
                    onCreated={handleCredentialCreated}
                    onCancel={() => setCreatingCredential(false)}
                  />
                )}
              </div>

              <div>
                <Label htmlFor="dialect">Database Type</Label>
                <Select 
                  value={formData.dialect}
                  onValueChange={(value) => {
                    setTestResult(null)
                    setCreateError(null)
                    setFormData((prev) => ({ ...prev, dialect: value as DatabaseDialect }))
                  }}
                >
                  <SelectTrigger aria-label="Database dialect">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="postgresql">PostgreSQL</SelectItem>
                    <SelectItem value="mysql">MySQL</SelectItem>
                    <SelectItem value="sqlite" disabled>SQLite (Coming Soon)</SelectItem>
                    <SelectItem value="mssql" disabled>SQL Server (Coming Soon)</SelectItem>
                    <SelectItem value="snowflake" disabled>Snowflake (Coming Soon)</SelectItem>
                  </SelectContent>
                </Select>
              </div>

              <div className="space-y-2">
                <Label>Options</Label>
                <div className="space-y-2">
                  <label className="flex items-center gap-2">
                    <input 
                      type="checkbox" 
                      checked={formData.options.include_samples}
                      onChange={(e) => setFormData({
                        ...formData,
                        options: { ...formData.options, include_samples: e.target.checked }
                      })}
                    />
                    <span className="text-sm">Include sample data in schema</span>
                  </label>
                  <label className="flex items-center gap-2">
                    <input 
                      type="checkbox" 
                      checked={formData.options.include_stats}
                      onChange={(e) => setFormData({
                        ...formData,
                        options: { ...formData.options, include_stats: e.target.checked }
                      })}
                    />
                    <span className="text-sm">Include table statistics</span>
                  </label>
                </div>
              </div>
            </div>
          )}

          {/* Step 2: Test */}
          {step === 2 && (
            <div className="space-y-4">
              <div className="bg-muted/50 rounded-lg p-4">
                <h4 className="font-medium mb-2">Connection Details</h4>
                <dl className="space-y-1 text-sm">
                  <div className="flex justify-between">
                    <dt className="text-muted-foreground">Name:</dt>
                    <dd>{formData.name}</dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-muted-foreground">Type:</dt>
                    <dd className="capitalize">{formData.dialect}</dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-muted-foreground">Credential:</dt>
                    <dd>{credentials.find(c => String(c.id) === formData.credential_id)?.name || 'None'}</dd>
                  </div>
                </dl>
              </div>

              {testResult && (
                <Alert variant={testResult.success ? 'default' : 'destructive'}>
                  {testResult.success ? (
                    <CheckCircle className="h-4 w-4" />
                  ) : (
                    <AlertCircle className="h-4 w-4" />
                  )}
                  <AlertDescription>{testResult.message}</AlertDescription>
                </Alert>
              )}

              {createError && (
                <Alert variant="destructive">
                  <AlertCircle className="h-4 w-4" />
                  <AlertDescription>{createError}</AlertDescription>
                </Alert>
              )}

              <div className="flex justify-center">
                <Button 
                  onClick={handleTest}
                  disabled={isLoading || !formData.credential_id}
                  className="w-32"
                >
                  {isLoading ? (
                    <>
                      <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                      Testing...
                    </>
                  ) : (
                    'Test Connection'
                  )}
                </Button>
              </div>
            </div>
          )}

          {/* Step 3: Introspect */}
          {step === 3 && (
            <div className="space-y-4">
              <div className="flex flex-col items-center justify-center py-8">
                <Loader2 className="w-12 h-12 animate-spin text-primary mb-4" />
                <h4 className="font-medium text-lg">Introspecting Schema...</h4>
                <p className="text-sm text-muted-foreground mt-2">
                  Discovering tables, columns, and relationships
                </p>
              </div>
            </div>
          )}
        </div>

        <DialogFooter>
          <Button variant="outline" onClick={handleClose} disabled={isLoading}>
            Cancel
          </Button>
          {step === 1 && (
            <Button 
              onClick={() => setStep(2)}
              disabled={!formData.name || !formData.credential_id}
            >
              Next: Test Connection
            </Button>
          )}
          {step === 2 && (
            <>
              <Button 
                variant="outline" 
                onClick={() => setStep(1)}
                disabled={isLoading}
              >
                Back
              </Button>
              <Button 
                onClick={handleCreate}
                disabled={isLoading || !testResult?.success}
              >
                Create & Introspect
              </Button>
            </>
          )}
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}

