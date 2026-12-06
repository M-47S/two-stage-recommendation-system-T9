# setup-dvc.ps1
# Fully configures DVC environment for Yandex Object Storage:
# 1) reads .env, 2) sets AWS_* env vars, 3) adds remote if missing,
# 4) sets endpoint, 5) verifies with 'dvc remote list'

$envFile = Join-Path $PSScriptRoot ".env"

if (-not (Test-Path $envFile)) {
    Write-Error ".env file not found: $envFile"
    exit 1
}

# Mapping: name in .env -> environment variable used by DVC
$map = @{
    "DVC_ID"           = "AWS_ACCESS_KEY_ID"
    "DVC_KEY"          = "AWS_SECRET_ACCESS_KEY"
    "DVC_ENDPOINT_URL" = "AWS_ENDPOINT_URL"
    "DVC_REGION"       = "AWS_DEFAULT_REGION"
}

# --- 1. Parse .env and set env vars ---
$b    = $null   # bucket name
$eurl = $null   # endpoint url

Get-Content $envFile | ForEach-Object {
    $line = $_.Trim()
    if ($line -eq "" -or $line.StartsWith("#")) { return }

    $name, $value = $line -split "=", 2
    $name  = $name.Trim()
    $value = $value.Trim().Trim('"').Trim("'")
    if ($value -eq "") { return }

    if ($map.ContainsKey($name)) {
        Set-Item -Path "Env:\$($map[$name])" -Value $value
        Write-Host "Set: $($map[$name])"
    }
    elseif ($name -eq "DVC_S3_NAME") {
        $b = $value
        Write-Host "Set: DVC_S3_NAME = $b"
    }
    elseif ($name -eq "DVC_ENDPOINT_URL") {
        $eurl = $value
    }
}

if (-not $b) {
    Write-Error "DVC_S3_NAME is empty in .env - bucket name is required."
    exit 1
}

# --- 2. Add remote if it does not exist yet ---
$remotes = (dvc remote list) 2>$null
$hasDefault = $false
foreach ($r in $remotes) {
    if ($r -match "^(\S+)\s") {
        $line2 = ($r -split "`t")[0]
        if ($remotes -match "myremote") { $hasDefault = $true }
    }
}
# simpler check: look for the name anywhere in output
if (-not ($remotes | Select-String -SimpleMatch "myremote")) {
    Write-Host "Remote 'myremote' not found - adding it..."
    dvc remote add -d myremote "s3://$b"
} else {
    Write-Host "Remote 'myremote' already exists."
}

# --- 3. Point remote to Yandex endpoint ---
if ($eurl) {
    dvc remote modify myremote endpointurl $eurl
    Write-Host "Endpoint set: $eurl"
} else {
    dvc remote modify myremote endpointurl https://storage.yandexcloud.net
    Write-Host "Endpoint set (default): https://storage.yandexcloud.net"
}

# --- 4. Verify ---
Write-Host ""
Write-Host "=== dvc remote list ==="
dvc remote list
