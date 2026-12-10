param(
    [Parameter(Mandatory = $true)][string]$Image,
    [Parameter(Mandatory = $true)][string]$Prefix,
    [int]$Octree = 256,
    [int]$Steps = 8
)

$root = 'G:\AIApp\comfyui'
$py = Join-Path $root 'python_embeded\python.exe'
$job = 'C:\Users\33130\DoubaoWork\chats\2026-12-10\new-chat\comfy_tools\jobs_3d_turbo.json'
$run = 'C:\Users\33130\DoubaoWork\chats\2026-12-10\new-chat\comfy_tools\comfy_run_3d.py'

$alive = $false
try { Invoke-RestMethod 'http://127.0.0.1:8188/system_stats' -TimeoutSec 3 | Out-Null; $alive = $true } catch { }
if (-not $alive) {
    Write-Output 'ComfyUI 离线，重新启动...'
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -match 'main\.py' } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    Start-Sleep -Seconds 3
    Start-Process -FilePath $py `
        -ArgumentList '-s', 'ComfyUI\main.py', '--listen', '127.0.0.1', '--port', '8188', '--preview-method', 'none', '--disable-auto-launch' `
        -WorkingDirectory $root -WindowStyle Hidden | Out-Null
    $ready = $false
    for ($i = 0; $i -lt 150; $i++) {
        Start-Sleep -Seconds 2
        try { Invoke-RestMethod 'http://127.0.0.1:8188/system_stats' -TimeoutSec 3 | Out-Null; $ready = $true; break } catch { }
    }
    if (-not $ready) { Write-Output '启动失败'; exit 1 }
    Write-Output 'ComfyUI 就绪'
}

& $py $run $job "image=$Image" "prefix=$Prefix" "octree=$Octree" "steps=$Steps" timeout=1500 2>&1 | ForEach-Object { Write-Output $_ }
Write-Output 'RUN_DONE'
