$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  GitHub / Gitee Push Helper (CV Course Project)" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "Working Dir: $Root"
Write-Host ""
Write-Host "Local Git commits ready to push:" -ForegroundColor Yellow
git log --oneline
Write-Host ""

$gh = Get-Command gh -ErrorAction SilentlyContinue
if ($gh) {
    Write-Host "[1] Checking GitHub CLI login status..." -ForegroundColor Green
    gh auth status
    if ($LASTEXITCODE -ne 0) {
        Write-Host ""
        Write-Host "Not logged into GitHub yet. Starting interactive login (gh auth login)..." -ForegroundColor Yellow
        gh auth login
    }
    Write-Host ""
    $repoName = Read-Host "Enter new GitHub repo name (Press Enter for default: cv-classic-content-classification)"
    if ([string]::IsNullOrWhiteSpace($repoName)) {
        $repoName = "cv-classic-content-classification"
    }
    Write-Host ""
    Write-Host "[2] Creating public repo '$repoName' and pushing branch 'main'..." -ForegroundColor Green
    gh repo create $repoName --public --source=. --remote=origin --push
    if ($LASTEXITCODE -ne 0) {
        Write-Host ""
        Write-Host "[Fallback] Repo or remote may already exist. Trying direct git push..." -ForegroundColor Yellow
        git push -u origin main
    }
} else {
    Write-Host "[Info] GitHub CLI (gh) not found. You can paste your GitHub/Gitee empty repo URL below." -ForegroundColor Yellow
    $url = Read-Host "Paste your repo URL (e.g. https://gitee.com/yourname/cv-project.git)"
    if (-not [string]::IsNullOrWhiteSpace($url)) {
        git remote remove origin 2>$null
        git remote add origin $url
        git push -u origin main
    }
}

Write-Host ""
Write-Host "Done. Check the URL above (window stays open so you can read all output)." -ForegroundColor Cyan
