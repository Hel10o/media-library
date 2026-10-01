$ErrorActionPreference = 'Stop'
$guiPath = Join-Path $PSScriptRoot 'gui.py'
$pythonCandidates = @(
    (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python313\pythonw.exe'),
    (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\pythonw.exe')
)
$pythonCommand = Get-Command pythonw.exe -ErrorAction SilentlyContinue
if ($pythonCommand) {
    $pythonCandidates += $pythonCommand.Source
}
$pythonPath = $pythonCandidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if (-not $pythonPath) {
    throw 'pythonw.exe was not found. Install Python with Tkinter first.'
}
if (-not (Test-Path -LiteralPath $guiPath -PathType Leaf)) {
    throw 'gui.py was not found next to this launcher.'
}
$quotedGuiPath = '"{0}"' -f $guiPath
# This is the user-facing interactive window. pythonw.exe creates no console.
Start-Process -FilePath $pythonPath -ArgumentList $quotedGuiPath -WorkingDirectory $PSScriptRoot -WindowStyle Normal
