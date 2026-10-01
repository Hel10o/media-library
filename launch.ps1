param([string]$InputPath, [string]$Code)
$ErrorActionPreference = 'Stop'

function Get-VideoCode {
    param([string]$Value)
    while ($true) {
        if (-not $Value) { $Value = Read-Host '请输入番号（例如 skmj-447；输入 Q 退出）' }
        $compact = $Value.Trim().ToLowerInvariant() -replace '\s+', '' -replace '_', '-'
        if ($compact -eq 'q') { return $null }
        if ($compact -match '^([a-z]+)-?([0-9]+)$') {
            return ($Matches[1] + '-' + $Matches[2])
        }
        Write-Host '番号格式为英文字母加数字，例如 SKMJ447、SKMJ_447 或 skmj-447。' -ForegroundColor Yellow
        $Value = ''
    }
}

function Select-InputCandidate {
    param($Group)
    $candidates = @($Group.inputs)
    if ($candidates.Count -eq 1) { return $candidates[0] }
    Write-Host ('找到多个视频，请选择 ' + $Group.code + ' 对应的视频：')
    for ($candidateIndex = 0; $candidateIndex -lt $candidates.Count; $candidateIndex++) {
        $candidate = $candidates[$candidateIndex]
        $sizeLabel = '{0:N1} MB' -f ([double]$candidate.size_bytes / 1MB)
        Write-Host ('  {0}. {1} [{2}, {3}]' -f ($candidateIndex + 1), $candidate.name, $candidate.format, $sizeLabel)
    }
    while ($true) {
        $choice = Read-Host '请输入文件序号，或输入 Q 退出'
        if ($choice.Trim() -eq 'q') { return $null }
        $chosenIndex = 0
        if ([int]::TryParse($choice.Trim(), [ref]$chosenIndex) -and $chosenIndex -ge 1 -and $chosenIndex -le $candidates.Count) {
            return $candidates[$chosenIndex - 1]
        }
        Write-Host '序号无效，请重新选择。' -ForegroundColor Yellow
    }
}

$toolRoot = $PSScriptRoot
$previousOutputEncoding = $OutputEncoding
$previousConsoleEncoding = [Console]::OutputEncoding
$selectionFile = $null
try {
    $utf8Encoding = [System.Text.UTF8Encoding]::new($false)
    $OutputEncoding = $utf8Encoding
    [Console]::OutputEncoding = $utf8Encoding
    $Code = Get-VideoCode -Value $Code
    if (-not $Code) {
        Write-Host '已取消。'
        exit 0
    }
    $defaultVideoRoot = 'D:\Videos\cat-catch'
    $localConfig = Join-Path $toolRoot 'config.local.json'
    if (Test-Path -LiteralPath $localConfig) {
        $configData = Get-Content -LiteralPath $localConfig -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($configData.video_root) { $defaultVideoRoot = [string]$configData.video_root }
    }
    $outputFolder = Join-Path $defaultVideoRoot $Code
    $pythonPath = Join-Path $toolRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $pythonPath)) { $pythonPath = (Get-Command python).Source }
    $inspectionArguments = @((Join-Path $toolRoot 'pipeline.py'), '--preflight', '--code', $Code)
    if ($InputPath) {
        $InputPath = $InputPath.Trim().Trim('"')
        if ($InputPath.ToLowerInvariant() -eq 'q') {
            Write-Host '已取消。'
            exit 0
        }
        $inspectionArguments += @('--input', $InputPath)
    }
    $inspectionText = & $pythonPath @inspectionArguments
    $inspectionStatus = $LASTEXITCODE
    $inspection = ($inspectionText -join [Environment]::NewLine) | ConvertFrom-Json
    if ($inspectionStatus -ne 0) {
        $failureMessage = if ($inspection.error) { [string]$inspection.error } else { '视频检查失败。' }
        throw $failureMessage
    }
    $groups = @($inspection.groups)
    if ($groups.Count -eq 0) { throw '没有找到可处理的视频，请先将下载的视频放入 cat-catch 文件夹。' }
    if ($groups.Count -ne 1) { throw '视频检查返回了多个番号，请重新运行并指定一个番号。' }
    $selected = Select-InputCandidate -Group $groups[0]
    if ($null -eq $selected) {
        Write-Host '已取消。'
        exit 0
    }
    if ($selected.kind -ne 'media' -or -not $selected.path) { throw '没有选中可处理的视频。' }
    $videoFormat = ([string]$selected.format).TrimStart('.').ToLowerInvariant()
    if ($videoFormat -notmatch '^[a-z0-9]+$') { throw '无法确定视频格式。' }
    $destination = Join-Path $outputFolder ($Code + '.' + $videoFormat)
    Write-Host ('番号：' + $Code)
    Write-Host ('已选择视频：' + $selected.path)
    Write-Host ('移动视频到：' + $destination)
    $selectionFolder = Join-Path $toolRoot '.work\launcher'
    New-Item -ItemType Directory -Path $selectionFolder -Force | Out-Null
    $selectionFile = Join-Path $selectionFolder (([guid]::NewGuid().ToString()) + '.json')
    $selectedTasks = @(@{ path = [string]$selected.path; code = $Code })
    $selectionText = ConvertTo-Json -InputObject $selectedTasks -Depth 4
    [IO.File]::WriteAllText($selectionFile, $selectionText, $utf8Encoding)
    $taskArguments = @((Join-Path $toolRoot 'pipeline.py'), '--selection-file', $selectionFile)
    & $pythonPath @taskArguments
    if ($LASTEXITCODE -ne 0) {
        Write-Host '任务已停止。请查看上面的具体原因；已有结果保留在番号目录。' -ForegroundColor Red
        exit 1
    }
    Write-Host '处理完成。原始字幕在对应番号目录的 original.srt，中文字幕在 zh-CN.srt。' -ForegroundColor Green
} catch {
    Write-Host ('启动器已停止：' + $_.Exception.Message) -ForegroundColor Red
    exit 1
} finally {
    $OutputEncoding = $previousOutputEncoding
    [Console]::OutputEncoding = $previousConsoleEncoding
    if ($selectionFile -and (Test-Path -LiteralPath $selectionFile)) { Remove-Item -LiteralPath $selectionFile }
}