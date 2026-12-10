$ErrorActionPreference = 'Continue'
$root = 'G:\AIApp\comfyui'
$py = Join-Path $root 'python_embeded\python.exe'
$job = 'C:\Users\33130\DoubaoWork\chats\2026-12-10\new-chat\comfy_tools\jobs_3d_21.json'
$run = 'C:\Users\33130\DoubaoWork\chats\2026-12-10\new-chat\comfy_tools\comfy_run_3d.py'

Write-Output '=== 停止 ComfyUI ==='
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match 'main\.py' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep -Seconds 4

Write-Output '=== 启动（normalvram，便于 6.86GB 模型分层加载）==='
Start-Process -FilePath $py `
    -ArgumentList '-s', 'ComfyUI\main.py', '--listen', '127.0.0.1', '--port', '8188', '--preview-method', 'none', '--disable-auto-launch', '--normalvram' `
    -WorkingDirectory $root -WindowStyle Hidden | Out-Null

$ready = $false
for ($i = 0; $i -lt 150; $i++) {
    Start-Sleep -Seconds 2
    try { Invoke-RestMethod 'http://127.0.0.1:8188/system_stats' -TimeoutSec 3 | Out-Null; $ready = $true; break } catch { }
}
if (-not $ready) { Write-Output '启动失败'; exit 1 }
Write-Output '就绪'

$r = Invoke-RestMethod 'http://127.0.0.1:8188/object_info/ImageOnlyCheckpointLoader' -TimeoutSec 30
$names = $r.ImageOnlyCheckpointLoader.input.required.ckpt_name[0]
Write-Output ('模型列表: ' + ($names -join ', '))

Write-Output '=== 跑 2.1 ==='
& $py $run $job 'octree=256' 'steps=30' 'cfg=5.0' timeout=2400 2>&1 | ForEach-Object { Write-Output $_ }
Write-Output 'PIPELINE_DONE'
