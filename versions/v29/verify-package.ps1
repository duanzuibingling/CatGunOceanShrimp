param([ValidateSet('unit')][string]$Mode='unit')
$ErrorActionPreference='Stop'
${base}=(Get-Content -Raw (Join-Path $PSScriptRoot "evidence/image.id")).Trim()
$root=Split-Path -Parent $PSScriptRoot
$opts=@('run','--rm','--pull=never','--read-only','--network','none','--cap-drop','ALL','--cpus','0.5','--memory','4g','--tmpfs','/workspace:rw,size=256m','--tmpfs','/tmp:rw,size=128m','--entrypoint','python')
function AddBind($p,$dest){'--mount'; "type=bind,src=$((Resolve-Path -LiteralPath $p).Path),dst=$dest,readonly"}
$opts+=AddBind "$PSScriptRoot/checks" '/checks'; $a="$root/audit-c-tail-20261130-113005"; $r1="$root/c-fullgate-20261130-r01/evidence"; $chain="$root/abc-fusion-20261130-r01/evidence/stages-03/C"
$opts+=AddBind "$a/release/validation.jsonl" '/validation.jsonl'; $opts+=AddBind "$a/release/train.jsonl" '/train.jsonl'
foreach ($e in @{official="$a/official-parent"; R4guard="$root/audit-c-r4guard-log-20261130-114444/local-R4guard"; C05="$r1/short01/good-r7/candidate"; C06="$r1/final60/good-r7/candidate"; C08="$chain/round3/candidate"; C09="$a/chain-r8/candidate"; C09parent="$a/seed-parent"}.GetEnumerator()){$opts+=AddBind $e.Value "/frozen/$($e.Key)"}
$opts+=AddBind "$r1/final60/good-r7/start.json" '/start.json'; $opts+=AddBind "$root/audit-c-r4guard-log-20261130-114444/local-R4guard" '/previous'
docker @opts $base -B -m unittest discover -s /checks -p 'test_gate*.py' -v; exit $LASTEXITCODE
