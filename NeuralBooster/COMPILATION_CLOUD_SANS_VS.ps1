#Requires -Version 5.1
$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

Write-Host "============================================================================" -ForegroundColor Cyan
Write-Host " NeuralBooster - Compilation Cloud Windows (ZERO installation sur votre PC)" -ForegroundColor Cyan
Write-Host "============================================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host " Rien n'est installe : NI Visual Studio, NI Git, NI GitHub CLI, NI CUDA."
Write-Host " Ce script utilise uniquement PowerShell (deja integre a Windows) et l'API"
Write-Host " HTTPS de GitHub pour compiler le vrai .exe/.dll dans le cloud."
Write-Host ""
Write-Host " Pour autoriser l'envoi, un jeton GitHub temporaire (scopes: repo + workflow)"
Write-Host " est demande une seule fois et n'est JAMAIS sauvegarde sur votre disque."
Write-Host ""

$openPage = Read-Host "Ouvrir la page GitHub pour creer le jeton en 1 clic ? (O/N)"
if ($openPage -match '^[oOyY]') {
    Start-Process "https://github.com/settings/tokens/new?scopes=repo,workflow&description=NeuralBooster-CloudBuild"
    Write-Host ""
    Write-Host "Sur la page ouverte : cliquez sur 'Generate token' en bas, puis copiez le jeton (ghp_...)." -ForegroundColor Yellow
    Write-Host ""
}

$secureToken = Read-Host "Collez votre jeton GitHub (la saisie est masquee)" -AsSecureString
$bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secureToken)
$token = [Runtime.InteropServices.Marshal]::PtrToStringAuto($bstr)
[Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)

if ([string]::IsNullOrWhiteSpace($token)) {
    Write-Host "[ERREUR] Aucun jeton fourni. Arret." -ForegroundColor Red
    exit 1
}

$headers = @{
    Authorization          = "Bearer $token"
    Accept                 = "application/vnd.github+json"
    "X-GitHub-Api-Version" = "2022-11-28"
    "User-Agent"           = "NeuralBooster-CloudBuilder"
}

try {
    $user = Invoke-RestMethod -Method Get -Uri "https://api.github.com/user" -Headers $headers
    $owner = $user.login
    Write-Host "[OK] Connecte au compte GitHub : $owner" -ForegroundColor Green

    $repoName = "neuralbooster-build-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
    Write-Host "[ETAPE] Creation du depot public '$owner/$repoName' (Actions gratuites)..."
    $repoBody = @{
        name      = $repoName
        private   = $false
        auto_init = $true
    } | ConvertTo-Json
    $null = Invoke-RestMethod -Method Post -Uri "https://api.github.com/user/repos" -Headers $headers -ContentType "application/json" -Body $repoBody

    # Attente courte que la branche main soit initialisee par GitHub
    $ref = $null
    for ($i = 0; $i -lt 15; $i++) {
        try {
            $ref = Invoke-RestMethod -Method Get -Uri "https://api.github.com/repos/$owner/$repoName/git/ref/heads/main" -Headers $headers
            break
        } catch {
            Start-Sleep -Seconds 2
        }
    }
    if (-not $ref) {
        throw "La branche main n'a pas pu etre initialisee sur GitHub."
    }

    $parentCommitSha = $ref.object.sha

    # Collecte des fichiers du dossier (exclut Pret_a_Lancer, build, .git)
    $excludeDirs = @('Pret_a_Lancer', 'build', '.git', 'logs')
    $files = Get-ChildItem -Path $ScriptDir -Recurse -File | Where-Object {
        $rel = $_.FullName.Substring($ScriptDir.Length).TrimStart('\', '/')
        $parts = $rel -split '[\\/]'
        $skip = $false
        foreach ($d in $excludeDirs) {
            if ($parts -contains $d) { $skip = $true; break }
        }
        -not $skip
    }

    Write-Host "[ETAPE] Envoi de $($files.Count) fichiers en un seul commit..."
    $treeEntries = @()
    $idx = 0
    foreach ($file in $files) {
        $idx++
        $rel = $file.FullName.Substring($ScriptDir.Length).TrimStart('\', '/').Replace('\', '/')
        $bytes = [IO.File]::ReadAllBytes($file.FullName)
        $b64 = [Convert]::ToBase64String($bytes)
        $blobBody = @{
            content  = $b64
            encoding = "base64"
        } | ConvertTo-Json
        $blob = Invoke-RestMethod -Method Post -Uri "https://api.github.com/repos/$owner/$repoName/git/blobs" -Headers $headers -ContentType "application/json" -Body $blobBody
        $treeEntries += @{
            path = $rel
            mode = "100644"
            type = "blob"
            sha  = $blob.sha
        }
        Write-Progress -Activity "Envoi vers GitHub" -Status $rel -PercentComplete (($idx / $files.Count) * 100)
    }
    Write-Progress -Activity "Envoi vers GitHub" -Completed

    $treeBody = @{
        tree = $treeEntries
    } | ConvertTo-Json -Depth 5
    $newTree = Invoke-RestMethod -Method Post -Uri "https://api.github.com/repos/$owner/$repoName/git/trees" -Headers $headers -ContentType "application/json" -Body $treeBody

    $commitBody = @{
        message = "NeuralBooster build cloud Windows x64"
        tree    = $newTree.sha
        parents = @($parentCommitSha)
    } | ConvertTo-Json
    $newCommit = Invoke-RestMethod -Method Post -Uri "https://api.github.com/repos/$owner/$repoName/git/commits" -Headers $headers -ContentType "application/json" -Body $commitBody

    $updateRefBody = @{
        sha   = $newCommit.sha
        force = $false
    } | ConvertTo-Json
    $null = Invoke-RestMethod -Method Patch -Uri "https://api.github.com/repos/$owner/$repoName/git/refs/heads/main" -Headers $headers -ContentType "application/json" -Body $updateRefBody

    Write-Host "[OK] Projet envoye. Compilation cloud Windows 2022 + CUDA lancee !" -ForegroundColor Green
    Write-Host "[ETAPE] Attente de la compilation (generalement 4 a 8 minutes)..."

    $run = $null
    for ($attempt = 0; $attempt -lt 90; $attempt++) {
        Start-Sleep -Seconds 15
        $runsResp = Invoke-RestMethod -Method Get -Uri "https://api.github.com/repos/$owner/$repoName/actions/runs?per_page=5" -Headers $headers
        $candidate = $runsResp.workflow_runs | Where-Object { $_.head_sha -eq $newCommit.sha } | Select-Object -First 1
        if ($candidate) {
            $run = $candidate
            Write-Host "  Statut : $($run.status) $(if ($run.conclusion) { "($($run.conclusion))" })"
            if ($run.status -eq 'completed') { break }
        } else {
            Write-Host "  Demarrage du runner Windows 2022..."
        }
    }

    if (-not $run -or $run.status -ne 'completed') {
        Write-Host "[INFO] La compilation prend plus de temps que prevu. Suivez-la dans votre navigateur." -ForegroundColor Yellow
        Start-Process "https://github.com/$owner/$repoName/actions"
        exit 0
    }

    if ($run.conclusion -ne 'success') {
        Write-Host "[ERREUR] La compilation cloud a echoue ($($run.conclusion)). Ouverture des logs..." -ForegroundColor Red
        Start-Process $run.html_url
        exit 1
    }

    Write-Host "[ETAPE] Telechargement de l'executable compile..." -ForegroundColor Cyan
    $arts = Invoke-RestMethod -Method Get -Uri "https://api.github.com/repos/$owner/$repoName/actions/runs/$($run.id)/artifacts" -Headers $headers
    $artifact = $arts.artifacts | Where-Object { $_.name -eq 'NeuralBooster-Windows-x64' } | Select-Object -First 1
    if (-not $artifact) {
        Start-Process $run.html_url
        throw "Artifact NeuralBooster-Windows-x64 introuvable."
    }

    $readyDir = Join-Path $ScriptDir "Pret_a_Lancer"
    New-Item -ItemType Directory -Force -Path $readyDir | Out-Null
    $outerZip = Join-Path $env:TEMP "nb_artifact_$([guid]::NewGuid().ToString('N')).zip"
    $tempExtract = Join-Path $env:TEMP "nb_extract_$([guid]::NewGuid().ToString('N'))"

    # Capture la redirection 302 signee vers le CDN GitHub sans lui transmettre le header Authorization
    $redirectUrl = $null
    try {
        $req = [System.Net.HttpWebRequest]::Create($artifact.archive_download_url)
        $req.Method = "GET"
        $req.UserAgent = "NeuralBooster-CloudBuilder"
        $req.Headers.Add("Authorization", "Bearer $token")
        $req.Headers.Add("Accept", "application/vnd.github+json")
        $req.Headers.Add("X-GitHub-Api-Version", "2022-11-28")
        $req.AllowAutoRedirect = $false
        $resp = $req.GetResponse()
        $redirectUrl = $resp.Headers["Location"]
        $resp.Close()
    } catch [System.Net.WebException] {
        if ($_.Exception.Response) {
            $redirectUrl = $_.Exception.Response.Headers["Location"]
            $_.Exception.Response.Close()
        } else {
            throw
        }
    }

    if ($redirectUrl) {
        Invoke-WebRequest -Method Get -Uri $redirectUrl -OutFile $outerZip -UseBasicParsing
    } else {
        Invoke-WebRequest -Method Get -Uri $artifact.archive_download_url -Headers $headers -OutFile $outerZip -UseBasicParsing
    }
    Expand-Archive -Path $outerZip -DestinationPath $tempExtract -Force

    $innerZip = Join-Path $tempExtract "NeuralBooster-Windows-x64.zip"
    if (Test-Path $innerZip) {
        Expand-Archive -Path $innerZip -DestinationPath $readyDir -Force
    } else {
        Copy-Item "$tempExtract\*" $readyDir -Recurse -Force
    }

    Remove-Item $outerZip -Force -ErrorAction SilentlyContinue
    Remove-Item $tempExtract -Recurse -Force -ErrorAction SilentlyContinue

    Write-Host ""
    Write-Host "============================================================================" -ForegroundColor Green
    Write-Host " [OK] TERMINE ! Vos fichiers prets a lancer sont dans :" -ForegroundColor Green
    Write-Host "   $readyDir\NeuralBoosterLauncher.exe" -ForegroundColor White
    Write-Host "   $readyDir\NeuralBoosterHook.dll" -ForegroundColor White
    Write-Host " En jeu : appuyez sur INSERT ou F8 pour ouvrir le menu overlay." -ForegroundColor White
    Write-Host "============================================================================" -ForegroundColor Green
    Start-Process "explorer.exe" $readyDir
} catch {
    Write-Host ""
    Write-Host "[ERREUR] $($_.Exception.Message)" -ForegroundColor Red
    exit 1
} finally {
    $token = $null
    $headers = $null
}
