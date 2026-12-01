param(
    [Parameter(Mandatory,ParameterSetName='Smoke')] [string] $R4,
    [Parameter(Mandatory,ParameterSetName='Replay')] [string] $ReplaySuite,
    [Parameter(ParameterSetName='Replay')] [switch] $ExpectOldFailure,
    [Parameter(Mandatory)] [string] $Suite,
    [string] $Tag='abc-teammate:devkit-v4r4-submit-20261130',
    [ValidateSet('model_decision','verified_metric_fallback')] [string] $Policy='model_decision',
    [string] $Tasks='ABC',
    [string] $Mode='default',
    [string[]] $Extra=@(),
    [string] $LinuxCLI,
    [Parameter(ParameterSetName='Smoke')] [ValidateSet('three-scripts','archive-init')] [string] $StarterDescriptor='three-scripts',
    [Parameter(ParameterSetName='Smoke')] [switch] $ExpectDescriptorRejection
)
$ErrorActionPreference='Stop'
$base=(Resolve-Path -LiteralPath $PSScriptRoot).Path
$project=(Get-Item -LiteralPath $base).Parent
$old=Join-Path $project.FullName 'abc-devkit-v4-submission-20261129'
if (-not $LinuxCLI) { $LinuxCLI=Join-Path $old 'evidence/docker-linux-cli' }
$letter=$base.Substring(0,1).ToLowerInvariant()
$posix=$base.Substring(2).Replace('\','/')
$mounted="/fixture-d$posix"
$tagHost='docker.m.daocloud.io/library/python:3.12-slim'
if ($Suite -notmatch '^[a-zA-Z0-9][a-zA-Z0-9_-]*$') { throw 'Invalid local suite name' }
if (Test-Path -LiteralPath (Join-Path $base "evidence/$Suite")) { throw 'Use a fresh suite name' }
$protocol=@('run','--rm','--pull=never','--network','none','--read-only','--tmpfs','/tmp',
    '--env',"SMOKE_DOCKER_HOST_D=/run/desktop/mnt/host/$letter",
    '--mount',"type=bind,src=$base,dst=$mounted",'--workdir',$mounted,
    '--mount',"type=bind,src=$((Resolve-Path -LiteralPath $LinuxCLI).Path),dst=/usr/local/bin/docker,readonly",
    '--mount','type=bind,src=/var/run/docker.sock,dst=/var/run/docker.sock')
if ($PSCmdlet.ParameterSetName -eq 'Replay') {
    $protocol+=@('--mount',"type=bind,src=$((Resolve-Path -LiteralPath $ReplaySuite).Path),dst=/replay-src,readonly")
    $command=@($tagHost,'python','-B','digest_replay.py','--suite','/replay-src','--out',"evidence/$Suite.json",'--image',$Tag)
    if ($ExpectOldFailure) { $command+='--old' }
} else {
    $protocol+=@('--mount',"type=bind,src=$((Resolve-Path -LiteralPath $R4).Path),dst=/r4.zip,readonly")
    $command=@($tagHost,'python','-B','smoke.py','--mode',$Mode,'--tasks',$Tasks,'--r4','/r4.zip','--out',"evidence/$Suite",'--image',$Tag,'--policy',$Policy)
    $command+=@('--starter-descriptor',$StarterDescriptor)
    if ($ExpectDescriptorRejection) { $command+='--expect-descriptor-rejection' }
}
$command+=$Extra
& docker @protocol @command
exit $LASTEXITCODE
