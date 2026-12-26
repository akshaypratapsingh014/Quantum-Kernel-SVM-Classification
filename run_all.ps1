# Reproduce every result in this project.
# Run from the project root (the folder that contains README.md):
#     powershell -ExecutionPolicy Bypass -File .\run_all.ps1
# Total time: roughly 5-20 minutes depending on the laptop.

$ErrorActionPreference = "Continue"   # failures are caught via $LASTEXITCODE below

function Run-Step($module, $extra = @()) {
    Write-Host ""
    Write-Host ">> python -m $module $extra" -ForegroundColor Cyan
    python -m $module @extra
    if ($LASTEXITCODE -ne 0) { throw "Step failed: $module" }
}

Run-Step "data.check_data"                    # Phase 1: data pipeline checks
Run-Step "data.plot_datasets"                 # Phase 1: dataset figure
Run-Step "classical.svm_baseline"             # Phase 2: classical SVM baseline
Run-Step "quantum.feature_maps"               # Phase 3: feature maps, circuit diagrams
Run-Step "quantum.kernels"                    # Phase 4: kernel matrices and checks
Run-Step "quantum.qsvc" @("--verify", "none") # Phase 5: QSVC (drop "--verify none" to also cross-check Qiskit QSVC; slower)
Run-Step "experiments.compare"                # Phase 6: fair comparison, 10 seeds
Run-Step "experiments.kernel_analysis"        # Phase 7: kernel analysis
Run-Step "experiments.noise_study"            # Phase 8: noise study (slowest step)
Run-Step "experiments.scaling"                # Phase 9: scaling study

Write-Host ""
Write-Host "All steps finished. See results/ and figures/." -ForegroundColor Green
