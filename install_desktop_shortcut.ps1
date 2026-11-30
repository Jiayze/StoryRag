$ErrorActionPreference = "Stop"

# This script is intentionally self-contained so it can be run from any shell.
$projectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "."))
$pythonPath = Join-Path $projectRoot ".venv\Scripts\python.exe"
$entryPoint = Join-Path $projectRoot "run_desktop.py"
$desktopPath = [Environment]::GetFolderPath("Desktop")
$shortcutPath = Join-Path $desktopPath "StoryRAG - Launch.lnk"

if (-not (Test-Path -LiteralPath $pythonPath -PathType Leaf)) {
    throw "Project virtual environment not found: $pythonPath`nCreate .venv and run python -m pip install -e . first."
}
if (-not (Test-Path -LiteralPath $entryPoint -PathType Leaf)) {
    throw "Desktop entry point not found: $entryPoint"
}
if (-not (Test-Path -LiteralPath $desktopPath -PathType Container)) {
    throw "Current user's Desktop folder not found: $desktopPath"
}

$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($shortcutPath)
$shortcut.TargetPath = $pythonPath
$shortcut.Arguments = '"' + $entryPoint + '"'
$shortcut.WorkingDirectory = $projectRoot
$shortcut.Description = "Launch the StoryRAG desktop application"
$shortcut.IconLocation = "$pythonPath,0"
$shortcut.WindowStyle = 1
$shortcut.Save()

Write-Output "Shortcut created: $shortcutPath"
Write-Output "Target: $pythonPath"
Write-Output "Arguments: $entryPoint"
