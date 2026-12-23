<#
.SYNOPSIS
  Durable HITL demo, step 2 of 2: resume the paused review in a NEW process and decide.

.DESCRIPTION
  Restores the saved review from the demo SQLite database and runs the production
  `customer-support resume-review` command, which shows the customer message, the draft, the
  verifier findings and the evidence, then asks YOU to type approve or reject.

  - No LLM call is made and no agent is rerun (the resume graph cannot create a model).
  - The decision is always interactive: nothing is piped in and nothing is decided for you.
  - CHECKPOINT_DB_PATH is set for this process only and restored afterwards, so the production
    checkpoint database is never opened.

.PARAMETER ThreadId
  Thread to resume. Default: the id written by run_demo.py next to the database.

.PARAMETER Database
  Demo database. Default: .demo_data\hitl_demo.sqlite3 beside this script.
#>
[CmdletBinding()]
param(
    [string]$ThreadId,
    [string]$Database = (Join-Path $PSScriptRoot '.demo_data\hitl_demo.sqlite3')
)

$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Database = [IO.Path]::GetFullPath($Database)

if (-not (Test-Path -LiteralPath $Database)) {
    Write-Error "Demo database not found: $Database. Run run_demo.py --confirm-api-call first."
    exit 2
}
if (-not $ThreadId) {
    $marker = Join-Path (Split-Path -Parent $Database) 'last_thread_id.txt'
    if (-not (Test-Path -LiteralPath $marker)) {
        Write-Error "No -ThreadId given and $marker does not exist."
        exit 2
    }
    $ThreadId = (Get-Content -LiteralPath $marker -TotalCount 1).Trim()
}

$previous = $env:CHECKPOINT_DB_PATH
$env:CHECKPOINT_DB_PATH = $Database
Push-Location $projectRoot
try {
    Write-Host "=== Durable HITL demo: process 2 of 2 ==="
    Write-Host "database=$Database"
    Write-Host "thread_id=$ThreadId"
    Write-Host ""
    uv run customer-support resume-review --thread-id $ThreadId
    $code = $LASTEXITCODE
    Write-Host ""
    Write-Host "--- stored state after this step ---"
    uv run customer-support review-status --thread-id $ThreadId
    exit $code
}
finally {
    Pop-Location
    if ($null -eq $previous) {
        Remove-Item Env:\CHECKPOINT_DB_PATH -ErrorAction SilentlyContinue
    }
    else {
        $env:CHECKPOINT_DB_PATH = $previous
    }
}
