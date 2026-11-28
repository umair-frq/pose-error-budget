# Regenerates the six REAL275 tables and the two figures. Usage: scripts\run_all.ps1 [--config configs\paths.json] [--out-dir tables]
$ErrorActionPreference = "Stop"
$py = if ($env:PYTHON) { $env:PYTHON } else { "python" }
Push-Location (Split-Path $PSScriptRoot)
try {
    $scripts = "table1_per_category_ap", "table2_error_budget", "table3_camera_failures", "table4_mug_oracles", "table4_matched_baseline", "table4_handle_shift", "fig2_error_budget", "fig3_qualitative_examples"
    foreach ($s in $scripts) {
        & $py -m "scripts.$s" @args
        if ($LASTEXITCODE) { throw "$s failed" }
    }
} finally { Pop-Location }
