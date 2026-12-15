param(
    [string]$Release = "data/jsons/v2",
    [string]$Output = ".tmp/v2-lex-rerun"
)
$ErrorActionPreference = 'Stop'
$revision = '8828a9335b459976b0bc105b70f3d920fb895dd5'
$baseline = 'dfbb7cbde06b3d43cf35233b0660d0ce8f858c7f'
$releasePath = (Resolve-Path -LiteralPath $Release).Path
New-Item -ItemType Directory -Force $Output | Out-Null
$out = (Resolve-Path -LiteralPath $Output).Path
$worktree = '.tmp/lexical-v2'
if (-not (Test-Path -LiteralPath $worktree)) {
    foreach ($commit in $revision, $baseline) {
        git cat-file -e "$commit^{commit}" 2>$null
        if ($LASTEXITCODE -ne 0) {
            git fetch --no-tags origin $commit
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        }
    }
    git worktree add --detach $worktree $revision
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
if ((git -C $worktree rev-parse HEAD) -ne $revision) {
    throw "Expected evaluation commit $revision in $worktree"
}
uv sync --locked --project $worktree
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$python = (Resolve-Path "$worktree/.venv/Scripts/python.exe").Path
$saveInputs = @"
import subprocess
import sys
from pathlib import Path
out, baseline, revision = sys.argv[1:]
sources = {
    'v1_manifest.json': baseline + ':data/jsons/corpus_manifest.json',
    'v1_pages.jsonl': baseline + ':data/jsons/corpus_pages.jsonl',
    'extended.csv': revision + ':data/meta/lexical_pilot/extended.csv',
    'primary.csv': revision + ':data/meta/lexical_pilot/primary.csv',
}
for name, source in sources.items():
    (Path(out) / name).write_bytes(subprocess.check_output(['git', 'show', source]))
"@
& $python -c $saveInputs $out $baseline $revision
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
foreach ($name in 'OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS') {
    Set-Item "env:$name" 1
}
$argsBoth = @(
    '--benchmark', "$out/extended.csv",
    '--primary-benchmark', "$out/primary.csv",
    '--top-k', '10', '--score-confirmed', '--code-revision', $revision,
    '--manifest-sha256', '892cc1a2048b1366c47ec7bae88f0c1913fecaf065f8026c443ee68f980e0d15',
    '--benchmark-sha256', 'f5c6162f787cd9ab21fa3fc491b55853098bf2bc389001fa03049ed5e289720b',
    '--primary-sha256', '71b8d144aa8afa0c24c0e8fab5321ec582cc1fd1d9bad05f861019cde8bb8e0c'
)
& $python -I -B -m yearproj.retrieval_evaluation @argsBoth --manifest "$out/v1_manifest.json" --pages "$out/v1_pages.jsonl" --pages-sha256 '4b8a81a6bad0a93d8df4f19a2f798bca24b35739f57f8f670183f8bd2c9812d1' --corpus-revision $baseline --output "$out/lexical_v1.json"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$hash = (Get-FileHash "$releasePath/corpus_pages.jsonl").Hash.ToLowerInvariant()
& $python -I -B -m yearproj.retrieval_evaluation @argsBoth --manifest "$releasePath/corpus_manifest.json" --pages "$releasePath/corpus_pages.jsonl" --pages-sha256 $hash --corpus-revision '2.0.0' --output "$out/lexical_v2.json"
exit $LASTEXITCODE
