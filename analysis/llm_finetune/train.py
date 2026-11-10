"""Task-supervised LoRA classification with the sub6 example recipe; fixed final epoch."""
import os
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
import json,math,random,gc,time,hashlib,traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer,AutoModelForCausalLM,get_linear_schedule_with_warmup
from peft import LoraConfig,get_peft_model,PeftModel,TaskType
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT)
cfg=json.loads((ROOT/'analysis/llm_finetune/config.json').read_text())
# Snapshot of the baseline's common prompt/evaluation functions, not its execution cell.
nb=json.loads((ROOT/'analysis/llm_finetune/baseline_snapshot.ipynb').read_text())
for i in [1,2,3,4]:exec(''.join(nb['cells'][i]['source']),globals())
OUT=ROOT/'bert_student_output/llm_finetuned_sub6';OUT.mkdir(exist_ok=True)
MAX_INPUT_TOKENS=cfg['max_tokens'];BATCH_SIZE=cfg['eval_batch_size'];SEED=cfg['seed']
# Exact sub6 display helper instead of a new normalizer.
import ast
sub6=json.loads((ROOT/'past_notebooks/submission04-09/NLP_HW3_NTHU_115065538_submission6.ipynb').read_text())
tree=ast.parse(''.join(sub6['cells'][7]['source']));tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef)]
exec(compile(tree,'sub6-title','exec'),globals())
contexts=[context(ev) for ev in evidence]
examples=json.loads((OUT/'training-examples.json').read_text())
manifest=json.loads((OUT/'training-manifest.json').read_text())
run_key=hashlib.sha256(json.dumps([cfg,manifest['examples_sha'],system_prompt],sort_keys=True).encode()).hexdigest()[:16]
RESULTS=OUT/run_key;RESULTS.mkdir(exist_ok=True)
(OUT/'active-run.json').write_text(json.dumps({'run_key':run_key,'results':str(RESULTS),'config':cfg},indent=2))
summary=[];failures=[];trained_probabilities=[];control_probabilities=[]

def token_ids(tokenizer,prompts):
    encoded=tokenizer(prompts,add_special_tokens=False)['input_ids']
    return [x if len(x)<=MAX_INPUT_TOKENS else x[:MAX_INPUT_TOKENS-16]+x[-16:] for x in encoded]

def run_model(spec):
    started=time.time();random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    model_dir=Path(spec['path']);out_dir=RESULTS/spec['name'];out_dir.mkdir(exist_ok=True)
    model=None
    try:
        tok=AutoTokenizer.from_pretrained(model_dir,local_files_only=True);tok.padding_side='left'
        if tok.pad_token_id is None:tok.pad_token=tok.eos_token
        choices=[tok.encode(x,add_special_tokens=False) for x in 'ABC'];assert all(len(x)==1 for x in choices)
        choices=[x[0] for x in choices]
        model=AutoModelForCausalLM.from_pretrained(model_dir,local_files_only=True,dtype=torch.bfloat16).to('cuda')
        # Matched context/token limit zero-shot control, measured before any updates.
        controls,_=infer(model.eval(),tok,choices,model_dir,out_dir,data['claim'].tolist(),contexts,'control')
        control_dir=out_dir/'control';control_dir.mkdir(exist_ok=True)
        baseline_metrics=evaluate(controls,np.array([len(tok.encode(prompt(tok,c,e),add_special_tokens=False)) for c,e in zip(data['claim'],contexts)]),spec,model_dir,control_dir,started)
        final=out_dir/'adapter-final'
        if (final/'COMPLETE').exists():
            model=PeftModel.from_pretrained(model,final,is_trainable=False)
        else:
            model=get_peft_model(model,LoraConfig(task_type=TaskType.CAUSAL_LM,r=cfg['lora_rank'],lora_alpha=cfg['lora_alpha'],lora_dropout=0.05,target_modules=['q_proj','v_proj']))
            model.config.use_cache=False
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            model.enable_input_require_grads()
            model.print_trainable_parameters()
            encoded=[]
            for start in range(0,len(examples),256):
                encoded.extend(token_ids(tok,[prompt(tok,x['claim'],x['context']) for x in examples[start:start+256]]))
            targets=[x['target'] for x in examples]
            # Three-way discriminative CE, matching the task-trained classifier objective.
            optimizer=torch.optim.AdamW([x for x in model.parameters() if x.requires_grad],lr=cfg['learning_rate'],weight_decay=0.01)
            updates=math.ceil(len(examples)/cfg['grad_accum'])*cfg['epochs']
            scheduler=get_linear_schedule_with_warmup(optimizer,int(updates*0.1),updates)
            begin=0
            resume=out_dir/'resume.pt'
            if resume.exists():
                state=torch.load(resume,map_location='cpu',weights_only=True)
                from peft import set_peft_model_state_dict
                set_peft_model_state_dict(model,state['adapter'])
                optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler']);begin=state['epoch']
            model.train();optimizer.zero_grad(set_to_none=True)
            for epoch in range(begin,cfg['epochs']):
                order=np.random.default_rng(SEED+epoch).permutation(len(examples)).tolist()
                loss_sum=0.
                for start in range(0,len(order),cfg['grad_accum']):
                    ids=order[start:start+cfg['grad_accum']]
                    for i in ids:
                        batch=tok.pad({'input_ids':[encoded[i]]},return_tensors='pt').to('cuda')
                        logits=model(**batch,logits_to_keep=1,use_cache=False).logits[:,-1,choices].float()
                        loss=F.cross_entropy(logits,torch.tensor([targets[i]],device='cuda'))
                        if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss')
                        (loss/len(ids)).backward();loss_sum+=loss.detach().item()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True)
                    if start%(cfg['grad_accum']*50)==0:
                        progress={'model':spec['name'],'epoch':epoch+1,'examples':min(start+len(ids),len(order)),'total':len(order),'mean_loss':loss_sum/(start+len(ids))}
                        print(json.dumps(progress),flush=True);(out_dir/'progress.json').write_text(json.dumps(progress))
                from peft import get_peft_model_state_dict
                tmp=out_dir/'resume.tmp.pt'
                torch.save({'adapter':get_peft_model_state_dict(model),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'epoch':epoch+1},tmp)
                tmp.replace(resume)
                model.save_pretrained(out_dir/f'adapter-epoch{epoch+1}');tok.save_pretrained(out_dir/f'adapter-epoch{epoch+1}')
            model.save_pretrained(final);tok.save_pretrained(final)
            (final/'COMPLETE').write_text(run_key)
            del optimizer,scheduler,encoded;gc.collect();torch.cuda.empty_cache()
        model.gradient_checkpointing_disable();model.eval()
        scores,lengths=infer(model,tok,choices,final,out_dir,data['claim'].tolist(),contexts,'trained')
        metrics=evaluate(scores,lengths,spec,model_dir,out_dir,started)
        metrics.update({'training_run':run_key,'training_recipe':'sub6 gold-first and balanced synthetic augmentation; LoRA three-class CE','matched_control_strict':baseline_metrics['strict_cfever'],'delta_strict':metrics['strict_cfever']-baseline_metrics['strict_cfever']})
        (out_dir/'dev-metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2))
        summary.append({'model':spec['name'],'accuracy':metrics['accuracy'],'strict_cfever':metrics['strict_cfever'],'control_strict':baseline_metrics['strict_cfever'],'delta_strict':metrics['delta_strict']})
        trained_probabilities.append(torch.tensor(scores).softmax(1));control_probabilities.append(torch.tensor(controls).softmax(1))
    finally:
        del model;gc.collect();torch.cuda.empty_cache()

for spec in cfg['models']:
    try:run_model(spec)
    except Exception as exc:
        failures.append({'model':spec['name'],'error':str(exc)});traceback.print_exc();gc.collect();torch.cuda.empty_cache()
    pd.DataFrame(summary).to_csv(RESULTS/'model-comparison.csv',index=False)
    (RESULTS/'failures.json').write_text(json.dumps(failures,indent=2))
if len(trained_probabilities)==len(cfg['models']):
    for arm,probs in [('trained',trained_probabilities),('control',control_probabilities)]:
        path=RESULTS/f'ensemble-{arm}';path.mkdir(exist_ok=True)
        avg=torch.stack(probs).mean(0).numpy()
        evaluate(np.log(avg.clip(1e-12)),np.zeros(len(data),dtype=int),{'name':f'equal-ensemble-{arm}'},Path('fixed_equal_probability_average'),path,time.time())
# Distinguish completed runs with model failures from a successful ensemble.
(RESULTS/'completion.json').write_text(json.dumps({'successful_models':len(summary),'failures':failures,'ensemble_complete':len(trained_probabilities)==len(cfg['models'])},indent=2))
print('Training/evaluation finished',RESULTS,flush=True)
if failures:raise SystemExit(1)
