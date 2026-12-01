from pathlib import Path
p=Path(__file__).resolve().parent/'context/cfix'
def replace1(s,a,b):
 assert s.count(a)==1,(a,s.count(a));return s.replace(a,b)
f=p/'c_deadline.py';s=f.read_text(encoding='utf-8');s=s[:s.index('def _abort(')]+'''@contextmanager
def process_window(end):
    """Telemetry only. The host owns the process lifetime, even if a reply is slow."""
    global _logfd, _origin
    if not cli_process:
        yield
        return
    _origin=time.monotonic(); _logfd=_open_log()
    try:
        mark('round_start',end)
        yield
    finally:
        if _logfd is not None:
            os.close(_logfd); _logfd=None


@contextmanager
def rpc_window(end, phase):
    # In-flight requests are never replayed or interrupted by a timer.
    # Genuine SDK errors (e.g. an actual closed host pipe) must still propagate.
    mark(phase,end)
    yield
    mark(phase,end,'received')
''';s=s.replace('"""CLI-only, bounded C deadlines for synchronous SDK calls. Never retry ambiguous RPCs."""','"""C round diagnostics; no signal, alarm, kill, timeout or watchdog."""').replace('import signal\n','').replace('import threading\n','').replace('from contest_harness.errors import HarnessError\n','').replace('import math\n','');f.write_text(s,encoding='utf-8')
f=p/'decision_gate.py';s=f.read_text();s=replace1(s,"    if rnd.dataset_key=='C': c_deadline.check(deadline-1.,'decision_before_finish')\n",'');s=s.replace("rpc_window(deadline-1.,'model_receipt')","rpc_window(deadline,'model_receipt')");f.write_text(s,encoding='utf-8')
f=p/'contest_submission.py';s=f.read_text();s=replace1(s,"cmd+=['--one-stage','--fit-until',str(time.monotonic()+remaining)]","cmd+=['--one-stage']");s=replace1(s,'timeout=remaining,check=True','timeout=None if t==\'C\' else remaining,check=True');s=replace1(s,"    if t=='C': c_deadline.check(end,'round_start')\n",'');s=replace1(s,'                        cv.check_time(end-10); distinct(row,ids)\n','                        distinct(row,ids)\n');s=replace1(s,"    wall=float((120 if rnd.wall_seconds is None else rnd.wall_seconds) if t=='C' else (rnd.wall_seconds or 120))", "    wall=rnd.wall_seconds\n    if not (type(wall) in (int,float) and math.isfinite(wall) and wall>0): wall=60. if t=='C' else 120.");a=s.index('                # Deadlines are absolute');b=s.index('            else:\n                reserve=min',a);s=s[:a]+'''                # A wall hint may select workload shape; it never kills a worker,
                # invalidates a completed candidate, or cancels a protocol frame.
                stage=str(old[1]['stage']) if ext else 'official'
                short=stage=='R4guard' and wall<90
                target={'official':'R4guard','R4guard':'C05' if short else 'C06','C05':'C06','C06':'C08','C08':'C09','C09':'C09'}[stage]
                remaining=wall
                cfg.update(fit_plan=target,deadline_owner='platform',wall_hint_s=wall)
                if stage in ('C08','C09'):
                    cfg['fit_rows_planned_max']=min(len(ids),2048 if stage=='C08' else 3840)
'''+s[b:]; s=replace1(s,"            if remaining<1: raise TimeoutError('fit budget')","            if t!='C' and remaining<1: raise TimeoutError('fit budget')");s=s.replace('                cv.check_time(submit_by)\n','') if False else s;s=''.join(l for l in s.splitlines(keepends=True) if l.strip()!='cv.check_time(submit_by)');a=s.index("            phase='pre_submit'");b=s.index("                phase='submit'",a);s=s[:a]+'''            with cg.timed(timings,'submit_and_receipt'), (c_deadline.rpc_window(end,'candidate_receipt') if t=='C' else nullcontext()):
'''+s[b:];a=s.index("            if t=='C':\n                c_deadline.mark('validation'");b=s.index("            from summary_metrics",a);s=s[:a]+'''            if t=='C': c_deadline.mark('validation',end)
            with cg.timed(timings,'gate_measure'):
                pair=evaluate(rnd,old,new,ids,math.inf if t=='C' else end-8,cfg,meta,sub.get('summary'))
'''+s[b:];a=s.index('class SubmitAdmissionClosed');b=s.index('def check_candidate_npz',a);s=s[:a]+s[b:];f.write_text(s,encoding='utf-8')
f=p/'fit_worker.py';s=f.read_text();s=s.replace('Isolated, deadline-killable training.','Isolated single-stage training; the platform owns its lifetime.');s=replace1(s,"; p.add_argument('--fit-until',type=float,required=True)",'');s=replace1(s,'n=len(x); seconds=a.fit_until-time.monotonic(); take=tb.plan(stage,n,seconds)','n=len(x); take=min(n,2048 if stage==\'C08\' else 3840)');s=replace1(s,',tail_seconds_at_plan=round(seconds,3)','');s=replace1(s,'return a.fit_until-time.monotonic() >= max(1.,10. * len(x)/113089.)','return True  # short path returns before this callback');s=replace1(s,'c.continue_head(x,y,m,s,deadline=a.fit_until)','c.continue_head(x,y,m,s)');f.write_text(s,encoding='utf-8')
