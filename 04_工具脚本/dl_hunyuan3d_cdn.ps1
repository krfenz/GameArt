$ErrorActionPreference = 'Continue'
$api = 'https://www.modelscope.cn/api/v1/models/Tencent-Hunyuan/Hunyuan3D-2/repo?Revision=master&FilePath=hunyuan3d-dit-v2-0-turbo%2Fmodel.fp16.safetensors'
$out = 'G:\AIApp\comfyui\ComfyUI\models\checkpoints\hunyuan3d-dit-v2-turbo.safetensors'
$T = 4930777530

for ($try = 1; $try -le 15; $try++) {
    $cur = if (Test-Path $out) { (Get-Item $out).Length } else { 0 }
    if ($cur -eq $T) { Write-Output "DONE 已完成 $([math]::Round($cur/1GB,2)) GB"; break }
    Write-Output ("[第 $try 轮] 当前 {0:N2} GB / 4.59 GB" -f ($cur / 1GB))

    $loc = (& curl.exe -sIL --max-time 30 $api 2>&1 |
        Select-String -Pattern '^location:' | Select-Object -First 1)
    if (-not $loc) { Write-Output '取直链失败，等 10 秒重试'; Start-Sleep -Seconds 10; continue }
    $loc = $loc.ToString() -replace '^location:\s*', '' -replace "`r", ''

    $args = @('-L', '-C', '-', '--retry', '5', '--retry-all-errors', '--retry-delay', '3',
        '--speed-limit', '51200', '--speed-time', '90', '--max-time', '1800', '-o', $out, $loc)
    & curl.exe @args
    Start-Sleep -Seconds 3
}

$final = if (Test-Path $out) { (Get-Item $out).Length } else { 0 }
Write-Output ("最终大小 {0:N0} 字节 / 期望 {1:N0} 字节" -f $final, $T)
if ($final -eq $T) { Write-Output 'SIZE_OK' } else { Write-Output 'SIZE_BAD' }
