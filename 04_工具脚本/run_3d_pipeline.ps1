$ErrorActionPreference = 'Continue'
$root = 'G:\AIApp\comfyui'
$py = Join-Path $root 'python_embeded\python.exe'
$job = 'C:\Users\33130\DoubaoWork\chats\2026-12-10\new-chat\comfy_tools\jobs_3d_turbo.json'
$run = 'C:\Users\33130\DoubaoWork\chats\2026-12-10\new-chat\comfy_tools\comfy_run_3d.py'

Write-Output '=== 1. 校验模型文件 ==='
$ckpt = Join-Path $root 'ComfyUI\models\checkpoints\hunyuan3d-dit-v2-turbo.safetensors'
$fs = [System.IO.File]::OpenRead($ckpt)
$lenb = New-Object byte[] 8
$fs.Read($lenb, 0, 8) | Out-Null
$hlen = [System.BitConverter]::ToInt64($lenb, 0)
$hb = New-Object byte[] $hlen
$fs.Read($hb, 0, $hlen) | Out-Null
$fs.Dispose()
$hdr = [System.Text.Encoding]::UTF8.GetString($hb) | ConvertFrom-Json
$tensorCount = ($hdr.PSObject.Properties | Measure-Object).Count
Write-Output "safetensors header OK, tensor 条目 $tensorCount"

Write-Output '=== 2. 停止旧 ComfyUI ==='
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match 'main\.py' } |
    ForEach-Object { Write-Output "  kill $($_.ProcessId)"; Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep -Seconds 4

Write-Output '=== 3. 启动 ComfyUI ==='
$proc = Start-Process -FilePath $py `
    -ArgumentList '-s', 'ComfyUI\main.py', '--listen', '127.0.0.1', '--port', '8188', '--preview-method', 'none', '--disable-auto-launch' `
    -WorkingDirectory $root -PassThru -WindowStyle Hidden
Write-Output "  pid=$($proc.Id)"

$ready = $false
for ($i = 0; $i -lt 150; $i++) {
    Start-Sleep -Seconds 2
    try {
        $st = Invoke-RestMethod 'http://127.0.0.1:8188/system_stats' -TimeoutSec 3
        $ready = $true
        break
    } catch { }
}
if (-not $ready) { Write-Output 'ComfyUI 未能就绪'; exit 1 }
Write-Output "  就绪，v$($st.system.comfyui_version)，显存 $([math]::Round($st.devices[0].vram_total/1GB,1)) GB"

Write-Output '=== 4. 确认模型已识别 ==='
$r = Invoke-RestMethod 'http://127.0.0.1:8188/object_info/ImageOnlyCheckpointLoader' -TimeoutSec 30
$names = $r.ImageOnlyCheckpointLoader.input.required.ckpt_name[0]
Write-Output ('  可选模型: ' + ($names -join ', '))
if (-not ($names -contains 'hunyuan3d-dit-v2-turbo.safetensors')) {
    Write-Output '!! 模型未被识别'; exit 2
}

Write-Output '=== 5. 跑图转 3D ==='
& $py $run $job octree=256 steps=8 timeout=1500 2>&1 | ForEach-Object { Write-Output $_ }

Write-Output '=== 6. 输出目录 ==='
Get-ChildItem (Join-Path $root 'ComfyUI\output\3d') -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTime -Descending | Select-Object -First 5 |
    ForEach-Object { Write-Output ("  {0}  {1:N1} MB" -f $_.Name, ($_.Length / 1MB)) }
Write-Output 'PIPELINE_DONE'
