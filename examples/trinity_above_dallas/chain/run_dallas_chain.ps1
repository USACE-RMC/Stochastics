<#
Trinity above-Dallas preprocessing chain for the stochastics gridded pipeline (pure Python, no .NET).

Every step is resumable: the geometry probe and fetch read the warm Trinity-domain cache
(expect zero downloaded objects), the scan reuses finished year checkpoints, and scan
products are identity-gated. Rerunning the script after a failure continues where it
stopped. There is NO catalog step: the run binds the existing Trinity catalog blob.

Machine discipline: nothing else may touch the chunk cache while the scan runs, and no
full-catalog bind (48.9 GiB) may overlap the scan (about 29 GB peak at 8 workers).

    powershell -NoProfile -ExecutionPolicy Bypass -File run_dallas_chain.ps1 [-DryRun]
        [-StartAt <geometry|fetch|sampling-map|stats|rank|scan|products>]
        [-StopAfter <same step names>]

-StartAt resumes a partially finished chain without re-running completed steps;
-StopAfter runs only the light prefix (for example -StopAfter sampling-map) so the
memory-heavy stats and scan steps can wait for a free machine.
#>
param(
    [switch]$DryRun,
    [ValidateSet('geometry', 'fetch', 'sampling-map', 'stats', 'rank', 'scan', 'products')]
    [string]$StartAt = 'geometry',
    [ValidateSet('geometry', 'fetch', 'sampling-map', 'stats', 'rank', 'scan', 'products')]
    [string]$StopAfter = 'products',
    [int]$FetchWorkers = 32,
    [int]$ScanWorkers = 8,
    [int]$BatchSize = 8,
    [int]$StatsWorkers = 7
)

$StepOrder = @('geometry', 'fetch', 'sampling-map', 'stats', 'rank', 'scan', 'products')
$StartIndex = $StepOrder.IndexOf($StartAt)
$StopIndex = $StepOrder.IndexOf($StopAfter)
if ($StartIndex -gt $StopIndex) { throw "StartAt $StartAt is after StopAfter $StopAfter" }

function Test-StepInRange([string]$Name) {
    $index = $StepOrder.IndexOf($Name)
    return ($index -ge $StartIndex) -and ($index -le $StopIndex)
}

$ErrorActionPreference = 'Stop'
# The repository root is three levels above this script (examples/trinity_above_dallas/chain).
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
# The machine data root: STOCHASTICS_TRINITY_DIR when set, else ~/stochastics-data (read as an earlier version set
# it up when only that exists: stochastics._earlier_identifiers.data_directory).
$Root = & (Join-Path $RepoRoot '.venv\Scripts\python.exe') -c ("import os; from stochastics._earlier_identifiers " +
    "import data_directory; print(data_directory(os.environ, 'STOCHASTICS_TRINITY_DIR', '~/stochastics-data'))")
if ($LASTEXITCODE -ne 0 -or -not $Root) { throw 'Could not resolve the machine data root' }
$Dir = Join-Path $Root 'trinity-dallas'
$Cache = Join-Path $Root 'cache'
# The staged geometry (the HEC-HMS model's basin and domain, copied byte for byte).
$Gis = Join-Path $RepoRoot 'examples\trinity_above_dallas\gis'
$Domain = Join-Path $Gis 'transposition-domain.geojson'
$Watershed = Join-Path $Gis 'watershed-boundary.geojson'
$Geometry = Join-Path $Dir 'trinity-dallas.geometry'
$Generator = 'stochastics-forcing 0.1.0 (workspace cp314, source 29017ac)'
$Workspace = Join-Path $RepoRoot '.venv\Scripts\python.exe'
$WorkRoot = Join-Path $Cache 'work'
$Range = @('--first-start', '1979-02-01T00', '--last-start', '2024-12-31T23', '--duration', '72')
$ChainLog = Join-Path $Dir 'chain.log'
$script:Failed = @()

if (-not (Test-Path $Dir)) { New-Item -ItemType Directory -Path $Dir | Out-Null }

function Write-ChainLog([string]$Message) {
    $line = '{0} {1}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Message
    for ($attempt = 0; $attempt -lt 5; $attempt++) {
        try {
            Add-Content -Path $ChainLog -Value $line -Encoding ascii -ErrorAction Stop
            break
        } catch {
            Start-Sleep -Milliseconds 250
        }
    }
    Write-Output $line
}

function Invoke-Step([string]$Name, [string]$Python, [string[]]$Arguments, [switch]$Continue) {
    if (-not (Test-StepInRange $Name)) {
        Write-ChainLog "SKIP $Name (outside -StartAt/-StopAfter range)"
        return
    }
    $out = Join-Path $Dir "$Name.out.log"
    $err = Join-Path $Dir "$Name.err.log"
    $line = ($Arguments | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join ' '
    Write-ChainLog "START $Name : $Python $line"
    if ($DryRun) { return }
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:PYTHONUNBUFFERED = '1'
    Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
    $process = Start-Process -FilePath $Python -ArgumentList $line -RedirectStandardOutput $out `
        -RedirectStandardError $err -NoNewWindow -PassThru
    $null = $process.Handle
    $process.WaitForExit()
    if ($process.ExitCode -ne 0) {
        if ($Continue) {
            Write-ChainLog "FAILED $Name (exit $($process.ExitCode)); see $err; continuing"
            $script:Failed += $Name
            return
        }
        Write-ChainLog "FAILED $Name (exit $($process.ExitCode)); see $err"
        exit 1
    }
    Write-ChainLog "DONE $Name"
}

foreach ($path in @($Domain, $Watershed, $Workspace, $Cache)) {
    if (-not (Test-Path $path)) { Write-ChainLog "MISSING $path"; exit 1 }
}
$free = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1)
Write-ChainLog "chain start (dry run: $DryRun; free memory $free GB)"

Invoke-Step 'geometry' $Workspace @('-m', 'stochastics.gridded', 'geometry', '--domain', $Domain,
    '--watershed', $Watershed, '--out', $Geometry, '--cache-dir', $Cache,
    '--report', (Join-Path $Dir 'geometry.json'), '--yes')

Invoke-Step 'fetch' $Workspace (@('-m', 'stochastics.gridded', 'fetch', '--geometry', $Geometry) + $Range + @(
    '--cache-dir', $Cache, '--workers', "$FetchWorkers", '--report', (Join-Path $Dir 'fetch.json'), '--yes'))

Invoke-Step 'sampling-map' $Workspace @('-m', 'stochastics.gridded', 'sampling-map', '--geometry', $Geometry,
    '--domain', $Domain, '--cache-dir', $Cache, '--report', (Join-Path $Dir 'sampling-map.json'))

$StormStats = Join-Path $Dir 'storm-stats.csv'
$RankedStorms = Join-Path $Dir 'ranked-storms.csv'
Invoke-Step 'stats' $Workspace @('-m', 'stochastics.gridded', 'stats', '--geometry', $Geometry,
    '--first-start', '1979-02-01T00', '--last-start', '2024-12-31T00', '--duration', '72', '--check-every', '24',
    '--cache-dir', $Cache, '--workers', "$StatsWorkers", '--out', $StormStats,
    '--report', (Join-Path $Dir 'stats.json'))

Invoke-Step 'rank' $Workspace @('-m', 'stochastics.gridded', 'rank', '--stats', $StormStats, '--out', $RankedStorms,
    '--duration', '72', '--report', (Join-Path $Dir 'rank.json'))

Invoke-Step 'scan' $Workspace (@('-m', 'stochastics.gridded', 'scan', '--geometry', $Geometry) + $Range + @(
    '--cache-dir', $Cache, '--work-root', $WorkRoot, '--year-workers', "$ScanWorkers", '--batch-size', "$BatchSize",
    '--report', (Join-Path $Dir 'scan.json')))

if ($DryRun -or -not (Test-StepInRange 'products')) {
    $candidates = '<scan candidates parquet>'
    $workDir = '<scan work directory>'
    $rankedTop = 1378
} else {
    $scanReport = Get-Content (Join-Path $Dir 'scan.json') -Raw | ConvertFrom-Json
    $candidates = $scanReport.result.candidates_parquet
    $workDir = $scanReport.result.work_dir
    $rankReport = Get-Content (Join-Path $Dir 'rank.json') -Raw | ConvertFrom-Json
    $rankedTop = [math]::Min(1378, [int]$rankReport.result.rows_ranked)
}
Write-ChainLog "ranked storms for the cross-check: $rankedTop"
Invoke-Step 'products' $Workspace @('-m', 'stochastics.gridded', 'products', '--geometry', $Geometry,
    '--candidates', $candidates, '--work-dir', $workDir, '--slug', 'trinity-dallas', '--generator', $Generator,
    '--out', (Join-Path $Dir 'products'), '--cache-dir', $Cache, '--storm-stats', $StormStats,
    '--ranked-storms', $RankedStorms, '--ranked-top', "$rankedTop", '--report', (Join-Path $Dir 'products.json'))

if ($script:Failed.Count -gt 0) {
    Write-ChainLog "chain finished with failed steps: $($script:Failed -join ', ')"
    exit 1
}
Write-ChainLog 'chain complete'
