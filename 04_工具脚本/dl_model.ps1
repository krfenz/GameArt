param(
    [Parameter(Mandatory = $true)][string]$Repo,
    [Parameter(Mandatory = $true)][string]$FilePath,
    [Parameter(Mandatory = $true)][string]$OutName
)

$ErrorActionPreference = 'Continue'
$enc = [System.Uri]::EscapeDataString($FilePath)
$api = "https://www.modelscope.cn/api/v1/models/$Repo/repo?Revision=master&FilePath=$enc"
$out = "G:\AIApp\comfyui\ComfyUI\models\checkpoints\$OutName"

# 先取总大小
$loc = (& curl.exe -sIL --max-time 30 $api 2>&1 | Select-String -Pattern '^location:' | Select-Object -First 1)
if ($loc) {
    $loc = $loc.ToString() -replace '^location:\s*', '' -replace "`r", ''
    $hd = & curl.exe -sIL --max-time 30 $loc 2>&1
    $cl = ($hd | Select-String -Pattern '^content-length:' | Select-Object -Last 1).ToString() -replace '[^0-9]', ''
    $TOTAL = [long]$cl
    Write-Output ("目标: {0}  大小 {1:N2} GB  已存在 {2:N2} GB" -f $OutName, ($TOTAL/1GB), $(if(Test-Path $out){ (Get-Item $out).Length/1GB } else { 0 }))
} else {
    Write-Output '取直链失败'; exit 1
}

for ($try = 1; $try -le 20; $try++) {
    $cur = if (Test-Path $out) { (Get-Item $out).Length } else { 0 }
    if ($cur -eq $TOTAL) { Write-Output 'DOWNLOAD_OK'; break }
    Write-Output ("[第 $try 轮] {0:N2} GB / {1:N2} GB" -f ($cur/1GB), ($TOTAL/1GB))

    $l = (& curl.exe -sIL --max-time 30 $api 2>&1 | Select-String -Pattern '^location:' | Select-Object -First 1)
    if (-not $l) { Start-Sleep -Seconds 10; continue }
    $l = $l.ToString() -replace '^location:\s*', '' -replace "`r", ''

    & curl.exe -L -C - --retry 5 --retry-all-errors --retry-delay 3 `
        --speed-limit 51200 --speed-time 90 --max-time 2400 -o $out $l
    Start-Sleep -Seconds 3
}

$final = if (Test-Path $out) { (Get-Item $out).Length } else { 0 }
Write-Output ("最终 {0:N0} / {1:N0} 字节" -f $final, $TOTAL)
if ($final -eq $TOTAL) { Write-Output 'SIZE_OK' } else { Write-Output 'SIZE_BAD' }
