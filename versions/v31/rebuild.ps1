param([Parameter(Mandatory)][string]$V4Tar,[Parameter(Mandatory)][string]$V16Tar,[string]$Tag='abc-local:formal21-final2b-c09-rebuild')
$ErrorActionPreference='Stop'
function Import-VerifiedImage($Path,$Hash,$Name,$ImageId){
    if((Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -ine $Hash){throw "Wrong input archive: $Name"}
    docker load -i $Path
    if($LASTEXITCODE -ne 0){throw "Docker load failed: $Name"}
    $actual=docker image inspect --format '{{.Id}}' $Name
    if($actual -ne "sha256:$ImageId"){throw "Wrong base image: $Name"}
}
Import-VerifiedImage $V4Tar '428438c40674f6753e457c45025a99e079e1c0039f0e4ff012e60614acccf883' 'abc-teammate:devkit-v4-submit-20261129' 'cafbb4a0e74b0afcaca8b771e36e513d71fddb4081c4c4c6a9491895ace7e702'
Import-VerifiedImage $V16Tar '999a28e32814e7d9452ef107d2fde0bc242208f3b7ac4c0f3d0257435f52158c' 'driftpilot:sdk-final2b' '2f4014bb51450c3a9bebd5e072ad61907909df99db86b4cb20c1236a8b0bbb3e'
docker build --pull=false --network=none --tag $Tag (Join-Path $PSScriptRoot 'context')
if($LASTEXITCODE -ne 0){throw 'Build failed'}
docker run --rm --network none --read-only $Tag describe
if($LASTEXITCODE -ne 0){throw 'SDK describe failed'}
