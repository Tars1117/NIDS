# Copies bundle files into the project WITHOUT overwriting anything that already exists.
param([Parameter(Mandatory=$true)][string]$Project, [string]$Bundle = $PSScriptRoot)
$root = (Resolve-Path $Bundle).Path.TrimEnd('\')
$copied = @(); $skipped = @()
Get-ChildItem -Path $root -Recurse -File |
  Where-Object { $_.Name -ne 'install_bundle.ps1' -and $_.FullName -notmatch '__pycache__|\.pytest_cache' } |
  ForEach-Object {
    $rel = $_.FullName.Substring($root.Length + 1)
    $dest = Join-Path $Project $rel
    if (Test-Path $dest) { $skipped += $rel }
    else { New-Item -ItemType Directory -Force (Split-Path $dest) | Out-Null; Copy-Item $_.FullName $dest; $copied += $rel }
  }
"Copied: $($copied.Count)"; $copied
"Skipped (already exist, NOT overwritten): $($skipped.Count)"; $skipped
