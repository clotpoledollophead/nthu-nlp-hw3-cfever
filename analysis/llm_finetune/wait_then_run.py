"""Wait for baseline results and GPU release; execute the follow-up notebook once."""
import csv,json,time,subprocess,os,fcntl
from pathlib import Path
import nbformat
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'bert_student_output/llm_finetuned_sub6';OUT.mkdir(exist_ok=True)
lock=(OUT/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
cfg=json.loads((ROOT/'analysis/llm_finetune/config.json').read_text())
expected={x['name'] for x in cfg['models']}
status=OUT/'queue-status.json'
def report(state,**extra):
    payload={'state':state,'pid':os.getpid(),'time_unix':time.time(),**extra}
    status.write_text(json.dumps(payload,indent=2));print(json.dumps(payload),flush=True)
report('waiting_for_baseline',expected_models=sorted(expected))
deadline=time.monotonic()+24*3600
try:
    while True:
        comparison=ROOT/'bert_student_output/llm_baseline/model-comparison.csv'
        failures=ROOT/'bert_student_output/llm_baseline/failures.json'
        done=set();failed=set()
        try:
            if comparison.exists():
                with comparison.open() as f:done={r['model'] for r in csv.DictReader(f)}
            if failures.exists():failed={r['model'] for r in json.loads(failures.read_text())}
        except (json.JSONDecodeError,KeyError):pass
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
        free_to_start=all(int(x.strip())<2048 for x in gpu.strip().splitlines())
        if expected <= done|failed and free_to_start:break
        if time.monotonic()>deadline:raise TimeoutError('Baseline did not finish/release GPU within 24h; no training started')
        time.sleep(20)
    report('running_notebook',baseline_successful=sorted(done),baseline_failed=sorted(failed))
    path=ROOT/'llm_finetuned_sub6.ipynb';n=nbformat.read(path,as_version=4)
    def save_cell(**kwargs):nbformat.write(n,path)
    client=NotebookClient(n,timeout=None,kernel_name='nlp-hw3',resources={'metadata':{'path':str(ROOT)}},on_cell_executed=save_cell)
    try:client.execute()
    finally:nbformat.write(n,path)
    report('completed')
except Exception as exc:
    report('failed',error=repr(exc));raise
