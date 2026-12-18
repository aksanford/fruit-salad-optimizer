<#
.SYNOPSIS
  Copy the local Docker database into a hosted Postgres (Neon or Supabase), then check the copy.

.DESCRIPTION
  Step 2 of docs/deploy.md in one command. Run it from the repo folder in PowerShell, with Docker Desktop running:

    .\scripts\move-to-hosted-db.ps1 -Url "postgresql://user:password@host/dbname?sslmode=require"

  The URL can be in either form (postgresql:// or postgresql+psycopg://). The script:
    1. stops the local worker, so nothing writes while the copy is made,
    2. dumps the local database to fso.dump and restores it into the hosted one, replacing any of the app's
       tables already there (so the script is safe to run twice),
    3. deletes fso.dump,
    4. runs `fso db-info` against the hosted database, so you can compare its row counts with the local ones,
    5. prints the DATABASE_URL value to paste into the GitHub secret.

  The local database is only read, never changed. Restarting the worker afterwards is up to you
  (`docker compose start worker`); once GitHub Actions runs the daily job, leave it stopped.
  If PowerShell refuses to run scripts, run this first in the same window:
    Set-ExecutionPolicy -Scope Process Bypass
#>
param(
    [Parameter(Mandatory = $true)][string]$Url
)
$ErrorActionPreference = "Stop"

$rest = $Url -replace '^(postgresql\+psycopg|postgresql|postgres)://', ''
if ($rest -eq $Url) { throw "The URL should start with postgresql:// (copy it from Neon or Supabase)." }
$plainUrl = "postgresql://$rest"
$appUrl = "postgresql+psycopg://$rest"
if ($rest -match '-pooler\.') { Write-Warning "This is a Neon pooled URL. If the restore fails, use the direct one (the same host without '-pooler')." }
if ($rest -notmatch 'sslmode=') { Write-Warning "The URL has no sslmode=require. Neon and Supabase need SSL; add ?sslmode=require if the restore fails." }

Write-Host "== Local database before the copy"
docker compose build api
if ($LASTEXITCODE -ne 0) { throw "docker compose build failed. Is Docker Desktop running?" }
docker compose up -d db | Out-Null
docker compose run --rm api fso db-info
if ($LASTEXITCODE -ne 0) { throw "Couldn't read the local database. Is Docker Desktop running?" }

Write-Host "`n== Stopping the local worker"
docker compose stop worker

Write-Host "`n== Dumping the local database"
docker compose exec -T db pg_dump -U fso -Fc -f /tmp/fso.dump fso
if ($LASTEXITCODE -ne 0) { throw "pg_dump failed." }
docker compose cp db:/tmp/fso.dump fso.dump
if ($LASTEXITCODE -ne 0) { throw "Couldn't copy the dump out of the container." }

try {
    Write-Host "`n== Restoring into the hosted database (a few minutes for ~300 MB)"
    docker run --rm -v "${PWD}:/work" postgres:16 pg_restore --clean --if-exists --no-owner --no-privileges -d "$plainUrl" /work/fso.dump
    if ($LASTEXITCODE -ne 0) {
        Write-Warning ("pg_restore reported errors. Errors about the 'public' schema or extensions are normal on " +
                       "hosted Postgres; check that the row counts below match the local ones.")
    }
}
finally {
    Remove-Item fso.dump -ErrorAction SilentlyContinue
    docker compose exec -T db rm -f /tmp/fso.dump | Out-Null
}

Write-Host "`n== Hosted database after the copy (row counts should match the local ones above)"
docker compose run --rm -e "DATABASE_URL=$appUrl" api sh -c "fso init-db && fso db-info"
if ($LASTEXITCODE -ne 0) { throw "Couldn't connect to the hosted database with that URL." }

Write-Host "`nDone. Put this value in the DATABASE_URL repository secret (docs/deploy.md, step 3):"
Write-Host $appUrl
