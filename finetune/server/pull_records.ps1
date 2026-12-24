<#
서버의 학습 기록을 PC로 가져온다. 숫자만 든 파일을 골라 가져오고, 문제나 상품의 글이 든 파일은 가져오지 않는다.

    powershell -ExecutionPolicy Bypass -File pull_records.ps1 -SshHost 접속이름 -Destination 기록을둘폴더

접속이름은 PC의 .ssh\config에 적어 둔 것이다. 저장소에는 주소나 계정을 적지 않는다.
묶음 하나로 받아 끝까지 온전할 때만 파일을 바꾼다. 접속이 안 되거나 도중에 끊기면 가져와 둔 것을 그대로 두고 종료 코드 1로 끝난다.
#>
param(
    [Parameter(Mandatory = $true)][string]$SshHost,
    [Parameter(Mandatory = $true)][string]$Destination,
    [string]$Folder = '~/work/finsafe',
    [string]$Ssh = "$env:SystemRoot\System32\OpenSSH\ssh.exe"
)
$ErrorActionPreference = 'Stop'
$files = 'logs/auto/*.jsonl logs/auto/*.json logs/auto/*.md logs/auto/*.log logs/score_*_ft-*.json ' +
         'out/*/log.jsonl out/*/eval.jsonl out/*/preflight.json out/*/final/summary.json'
$work = Join-Path ([IO.Path]::GetTempPath()) "pull-records-$PID"
New-Item -ItemType Directory -Force "$work\new" | Out-Null
try {
    # tar의 종료 코드 1은 읽는 사이에 파일이 길어졌다는 뜻이라 괜찮다
    $remote = "cd $Folder && { tar -czf - `$(ls -d $files 2>/dev/null); [ `$? -le 1 ]; }"
    # PowerShell의 > 와 | 는 받은 바이트를 글자로 바꿔 묶음을 망가뜨린다. 그래서 파일로 바로 받는다
    $process = Start-Process $Ssh "-o BatchMode=yes -o ConnectTimeout=10 $SshHost `"$remote`"" -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput "$work\records.tgz" -RedirectStandardError "$work\error.txt"
    if ($process.ExitCode -ne 0) { Write-Output "기록을 가져오지 못함: 접속 종료 코드 $($process.ExitCode)"; exit 1 }
    & "$env:SystemRoot\System32\tar.exe" -xzf "$work\records.tgz" -C "$work\new"
    if ($LASTEXITCODE -ne 0) { Write-Output '기록을 가져오지 못함: 도중에 끊겨 묶음이 온전하지 않음'; exit 1 }

    $count = 0
    foreach ($new in Get-ChildItem "$work\new" -Recurse -File) {
        $target = Join-Path $Destination $new.FullName.Substring("$work\new\".Length)
        New-Item -ItemType Directory -Force (Split-Path $target) | Out-Null
        # 덧붙이기만 하는 기록이 짧아졌으면 서버의 것이 지워진 것이다. 가지고 있던 것을 이름을 바꿔 남긴다
        if ($new.Extension -eq '.jsonl' -and (Test-Path $target) -and (Get-Item $target).Length -gt $new.Length) {
            Move-Item $target "$target.$(Get-Date -Format 'yyyyMMdd-HHmmss')"
        }
        Copy-Item $new.FullName "$target.new"
        Move-Item -Force "$target.new" $target
        $count++
    }
    Write-Output "기록 ${count}개를 가져옴"
} finally {
    Remove-Item -Recurse -Force $work
}
