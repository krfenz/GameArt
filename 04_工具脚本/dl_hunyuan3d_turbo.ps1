$ErrorActionPreference = 'Continue'
$u = 'https://www.modelscope.cn/api/v1/models/Tencent-Hunyuan/Hunyuan3D-2/repo?Revision=master&FilePath=hunyuan3d-dit-v2-0-turbo%2Fmodel.fp16.safetensors'
$T = 4930777530
$N = 8
$tmpd = 'G:\AIApp\comfyui\_dl_tmp'
New-Item -ItemType Directory -Force -Path $tmpd | Out-Null
Remove-Item (Join-Path $tmpd 'part*') -Force -ErrorAction SilentlyContinue

$sizes = @{}
$procs = @()
for ($i = 0; $i -lt $N; $i++) {
    $s = [long][math]::Floor($T * $i / $N)
    $e = [long][math]::Floor($T * ($i + 1) / $N) - 1
    if ($i -eq $N - 1) { $e = $T - 1 }
    $sizes[$i] = @($s, $e)
    $p = Join-Path $tmpd ("part{0:D2}" -f $i)
    $args = @('-sL', '--retry', '30', '--retry-all-errors', '--retry-delay', '3',
        '--speed-limit', '10240', '--speed-time', '60',
        '-r', "$s-$e", '-o', $p, $u)
    $procs += Start-Process -FilePath 'curl.exe' -ArgumentList $args -PassThru -NoNewWindow
}
Write-Output "已启动 $($procs.Count) 个下载线程，等待完成..."

$deadline = (Get-Date).AddMinutes(55)
while ((Get-Date) -lt $deadline) {
    $all = $true
    for ($i = 0; $i -lt $N; $i++) {
        $p = Join-Path $tmpd ("part{0:D2}" -f $i)
        $exp = $sizes[$i][1] - $sizes[$i][0] + 1
        $act = if (Test-Path $p) { (Get-Item $p).Length } else { 0 }
        if ($act -lt $exp) { $all = $false }
    }
    if ($all) { break }
    Start-Sleep -Seconds 20
}

$ok = $true
$total = 0
for ($i = 0; $i -lt $N; $i++) {
    $p = Join-Path $tmpd ("part{0:D2}" -f $i)
    $exp = $sizes[$i][1] - $sizes[$i][0] + 1
    $act = if (Test-Path $p) { (Get-Item $p).Length } else { 0 }
    $total += $act
    Write-Output ("part{0}: {1:N2} GB / {2:N2} GB" -f $i, ($act / 1GB), ($exp / 1GB))
    if ($act -ne $exp) { $ok = $false }
}

if ($ok) {
    $out = 'G:\AIApp\comfyui\ComfyUI\models\checkpoints\hunyuan3d-dit-v2-turbo.safetensors'
    $fs = [System.IO.File]::Create($out)
    for ($i = 0; $i -lt $N; $i++) {
        $p = Join-Path $tmpd ("part{0:D2}" -f $i)
        $in = [System.IO.File]::OpenRead($p)
        $in.CopyTo($fs)
        $in.Dispose()
    }
    $fs.Dispose()
    $final = (Get-Item $out).Length
    Write-Output ("合并完成: {0:N2} GB, 期望 {1:N2} GB" -f ($final / 1GB), ($T / 1GB))
    if ($final -eq $T) { Write-Output 'SIZE_OK'; Remove-Item (Join-Path $tmpd 'part*') -Force -ErrorAction SilentlyContinue }
    else { Write-Output 'SIZE_BAD' }
}
else { Write-Output ("未完成，累计 {0:N2} GB" -f ($total / 1GB)) }
