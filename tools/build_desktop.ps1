param(
    [string]$Python = 'D:\develop\ana\envs\mamba0\python.exe',
    [switch]$DesktopShortcut
)
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$out = Join-Path $project 'runtime/desktop'
$source = Join-Path $project 'src/desktop/Wot.cs'
$icon = Join-Path $project 'src/frontend/wot.ico'
$exe = Join-Path $out 'Wot.exe'
$compiler = Join-Path $env:WINDIR 'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
$pythonPath = (Resolve-Path -LiteralPath $Python).Path
New-Item -ItemType Directory -Force -Path $out | Out-Null
& $compiler /nologo /target:winexe /codepage:65001 "/out:$exe" "/win32icon:$icon" /reference:System.Windows.Forms.dll $source
if ($LASTEXITCODE -ne 0) { throw 'Wot.exe 编译失败' }
Set-Content -LiteralPath (Join-Path $out 'python.path') -Value $pythonPath -Encoding utf8
if ($DesktopShortcut) {
    $desktop = [Environment]::GetFolderPath('DesktopDirectory')
    $shell = New-Object -ComObject WScript.Shell
    try {
        $shortcut = $shell.CreateShortcut((Join-Path $desktop 'Wot.lnk'))
        try {
            if ($shortcut.TargetPath -and $shortcut.TargetPath -ne $exe) {
                throw '桌面已有另一个 Wot 快捷方式，未覆盖。'
            }
            $shortcut.TargetPath = $exe
            $shortcut.WorkingDirectory = $out
            $shortcut.Save()
        } finally { [void][Runtime.InteropServices.Marshal]::ReleaseComObject($shortcut) }
    } finally { [void][Runtime.InteropServices.Marshal]::ReleaseComObject($shell) }
}
Write-Output $exe
