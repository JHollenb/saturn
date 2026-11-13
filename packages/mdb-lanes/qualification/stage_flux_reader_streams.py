"""Separate text and image attention carriers from four observed fresh parents."""
import argparse
import hashlib
import json
import os
import runpy
import shutil
import subprocess
from pathlib import Path

HERE=Path(__file__).resolve().parent
H=runpy.run_path(str(HERE/'flux_source_receiver.py'))
read,save,sha=[H[k] for k in ('read','save','sha')]


def stage(run,fresh,audit,panel='streams',operand_study=None,head_groups=None,control_study=None):
    from mdb_lanes.job_support import one_lease_scheduling_contract
    from mdb_lanes.payload import stage_worker
    evidence=audit/'compact-collection-01/extracted/binding-minimal-result';report=read(evidence/'audit.json')
    if report['mechanics_status']!='verified' or any(sha(evidence/n)!=v for n,v in read(evidence/'files.json').items()):raise ValueError('fresh audit inventory differs')
    old=read(fresh/'request.json');c=dict(old['config']);jid=read(fresh/'submission.json')['job_id']
    if jid!=report['source_job']:raise ValueError('fresh audit/request differs')
    root=Path(c['output_scratch'])/jid/'binding-minimal-result';parents=read(evidence/'source-fresh-parents.json')
    code='import json\nfrom pathlib import Path\nr=Path('+repr(str(root))+')\nparents='+repr({r:p['parent'] for r,p in parents.items()})+'\n'
    if panel in ('upstream','commit','last-writer'):code+='parents.update({"initial-"+k:v["initial"] for k,v in json.loads((r/"fresh-parents.json").read_text()).items()})\n'
    code+='''inventory=json.loads((r/'files.json').read_text());names={'prefixes.json','fresh-parents.json','cases.json'}
prefixes=json.loads((r/'prefixes.json').read_text())['operands']
for fields in prefixes.values():
 for a in fields.values():names.add(a['path'])
for fp in parents.values():
 n='store/cuts/'+fp+'.json';names.add(n);cut=json.loads((r/n).read_text())
 for page in cut['slots'].values():names.add('store/pages/'+page+'.json')
 for blob in cut['physical_blobs']:names.add('store/blobs/'+blob+'.safetensors')
print(json.dumps({n:dict(sha256=inventory[n],bytes=(r/n).stat().st_size) for n in sorted(names)}))
'''
    inputs=json.loads(subprocess.run(['ssh','gpuhost','python3','-I','-'],input=code,text=True,capture_output=True,check=True).stdout)
    for k in ('conditioning','origin_parents','new_prompt_encoding','reconstruct_values'):c.pop(k,None)
    c.update(schema='mdb-reader-streams-plan-v1',input_root=str(root),source_files_sha256=report['native_manifest_sha256'],inputs=inputs,
        parents={r:p['parent'] for r,p in parents.items()},expected_prefix_counts=dict(native_blocks=0,native_sdpa=0,native_transitions=0),
        case_specs=[dict(id='base',kind='base'),dict(id='band2',kind='band-cross',band=2),
            dict(id='text-only',kind='band-text',band=2),dict(id='image-only',kind='band-image',band=2)],
        historical_controls={r+'.'+arm:r+'.'+arm for r in parents for arm in ('base','band2')},
        semantic_hypotheses=dict(stage='Exploratory path separation; all predictions frozen before target execution.',
            timing='Text-only attention output changes working text at joint0, first image at joint1; image-only output preserves current text through joint0 and changes current image.',
            alternatives=['color response mainly current image attention carrier','color response mainly continuing text carrier','both paths contribute with interaction'],
            consumer='Compare signed green-score response and RGB energy for text-only/image-only/full band2 against the same baseline. Retain interaction full-text-image+base.',
            masks='Same baseline-only green/yellow masks frozen in fresh-seed campaign; visual baseline conformance checked separately.',
            caveat='Separates attention output streams, not individual heads or semantic concepts. Full and base are eight historical controls; eight stream-split futures are new.'),
        scope='Four already observed seed193 color/order parents;8historical base/band2 controls+8new text-only/image-only attention-output futures. Each new split computes native full attention for base and changedKV at identical Q/shape/strides then routes one complete stream. All16local reader forecasts seal before any target block. Native image continuation observed, not numerically predicted.',
        planned_counts=dict(sdpa=12,staged_matmuls=0,staged_softmax=0,linear=48,layernorm=16,swiglu=16,
            native_sdpa=408,native_blocks=400,native_transitions=432,images=16,model_loads=1,encodes=0,noise_draws=0))
    if panel not in ('streams','kv','value-streams','heads','upstream','commit','last-writer'):raise ValueError('unknown reader panel')
    c['panel']=panel
    if panel=='kv':
        c.update(case_specs=[dict(id='base',kind='base'),dict(id='band2',kind='band-cross',band=2),
                dict(id='keys-only',kind='band-key',band=2),dict(id='values-only',kind='band-value',band=2)],
            semantic_hypotheses=dict(stage='Exploratory operand factorial; frozen before target suffixes.',
                alternatives=['value payload dominates signed color response','changed keys dominate routing response','joint key/value interaction is required'],
                prediction='Values-only has larger absolute signed green-score response on originally green object than keys-only, and the same negative sign as full band2. Each context retained, including misses.',
                arithmetic='All16complete text reader head/residual/MLP/text fields predicted from own modified K/V before any target block.',
                controls='Eight base/full historical controls; eight new K-only/V-only band cases; receiving textKV/query/state held fixed.',
                caveat='Native final image observed, not numerically forecast. K/V edits affect both query streams; image dominance of jointKV does not certify dominance for each operand separately.'),
            scope='Four observed seed193 color/order parents,8historical base/full controls+8new band2K-only/V-only futures. Freeze16primitive reader predictions and value-dominance/sign hypotheses before any targetblock. Full original native suffix;0prefix regeneration/encodes/noise/retries. Signed operand effects and factorial interaction retained.',
            planned_counts={**c['planned_counts'],'sdpa':16,'native_sdpa':400})
    elif panel=='value-streams':
        if operand_study is None:raise ValueError('audited operand controls required')
        control_evidence=operand_study/'compact-collection-01/extracted/binding-minimal-result'
        control_audit=read(control_evidence/'audit.json')
        if control_audit['mechanics_status']!='verified' or any(sha(control_evidence/n)!=v for n,v in read(control_evidence/'files.json').items()):raise ValueError('operand control audit differs')
        c.update(case_specs=[dict(id='base',kind='base'),dict(id='band2',kind='band-value',band=2),
                dict(id='text-only',kind='value-text',band=2),dict(id='image-only',kind='value-image',band=2)],
            historical_control_root=str(Path(c['output_scratch'])/control_audit['source_job']/'binding-minimal-result'),
            historical_control_manifest_sha256=control_audit['native_manifest_sha256'],
            historical_controls={r+'.'+arm:r+'.'+oldarm for r in parents for arm,oldarm in (('base','base'),('band2','values-only'))},
            semantic_hypotheses=dict(stage='V-only output-stream mediation; frozen before target execution.',
                prediction='Image-only V-source output has larger absolute green-score response on originally green object than text-only and retains negative sign in all four contexts; retain misses.',
                timing='Text-only first changes image at joint1 and text at joint0; image-only has reciprocal timing. Current exit closures match base/full V-only stream choices.',
                controls='Eight base/full-V historical controls from independently audited operand panel; eight new V-only stream-split futures.',
                caveat='Routes complete streams, not individual heads. Native final image observed, not numerically forecast; applies only to tested contexts/clock/source band.'),
            scope='Four observed seed193 parents;8historical base/values-only controls+8new V-only text/image output splits.16local primitive reader forecasts and image-dominance/sign hypotheses sealed before targets. Copy source imageVband2 only; K/textV/Q fixed, then route complete native output streams. No raw-prompt/independentFlash/full-image forecast or universal symbol claim.')
    if panel=='heads':
        groups=head_groups or [list(range(i,i+6)) for i in range(0,24,6)]
        if any(not g or len(set(g))!=len(g) or any(type(h) is not int or not 0<=h<24 for h in g) for g in groups):raise ValueError('invalid head groups')
        rows=[dict(id='base',kind='base'),dict(id='band2',kind='band-value',band=2),dict(id='image-only',kind='value-image',band=2)]
        for i,g in enumerate(groups):
            rows.extend(dict(id=f'g{i}-{arm}',kind='image-head-'+arm,band=2,heads=g) for arm in ('add','remove'))
        n=len(parents)*len(rows);splits=len(parents)*(len(rows)-2)
        c.update(case_specs=rows,selection=dict(groups=groups,source='Fixed contiguous image-head groups, or explicitly supplied groups; no target-based rank selection in this screen.'),
            historical_controls={r+'.base':r+'.base' for r in parents},
            semantic_hypotheses=dict(stage='Exploratory image-head screen; group choices frozen before native suffixes.',
                alternatives=['one head cohort carries the value response','several cohorts are redundant or cooperative','local image-write ranks differ from final RGB ranks'],
                prediction='All output-routed groups preserve current baseline text; their first possible image effect is joint0. No frozen winner or semantic head label.',
                consumer='Rank signed green-score effects, RGB response projection and local image response separately; retain complement asymmetry and all counterexamples.',
                caveat='Baseline-mask color instrument, fixed seed193, four known contexts. Head output surgery identifies a carrier under these Q/K/V, not an upstream source or universal concept.'),
            scope='Four observed seed193 parents; baseline/fullV/image-only controls plus paired image-head cohort additions/removals. Text is baseline under every cohort route. Complete text-reader forecasts seal before all target suffixes; final images and head rankings are native observations, not numerical image forecasts.',
            planned_counts=dict(sdpa=2*len(parents),staged_matmuls=0,staged_softmax=0,linear=3*n,layernorm=n,swiglu=n,
                native_sdpa=25*n+splits,native_blocks=25*n,native_transitions=27*n,images=n,model_loads=1,encodes=0,noise_draws=0))
    if panel=='upstream':
        receivers=['c0-o0','c1-o0'];conditions=c['conditions']
        c.update(upstream_receivers=receivers,new_prompt_encoding=False,reconstruct_values=False,
            conditions=[{**x,'id':x['id']+'-'+role} for x in conditions if x['id'] in receivers for role in ('own','swap')],
            case_specs=[dict(id='base',kind='base'),dict(id='band2',kind='band-value',band=2)],
            expected_prefix_counts=dict(native_blocks=150,native_sdpa=150,native_transitions=172,prefix_stops=4,latent_acts=2),
            historical_control_root=str(root),historical_control_manifest_sha256=report['native_manifest_sha256'],
            historical_controls={r+'-own.'+a:r+'.'+a for r in receivers for a in ('base','band2')},
            selection=dict(source='Actual new-seed native latent at step3/project; own conditioning retained. Opposite-color latent used through a typed project-port Act.'),
            semantic_hypotheses=dict(stage='Persistent latent source x V-band mediator, frozen before new branches.',
                prediction='Latent source exactly determines projected image and image V under fixed time; projected text remains recipient-native. Selected V band can be restored or transplanted without changing query/key or other values.',
                consumer='Measure the four-corner signed image/RGB mediation square per recipient, including nonadditivity. No frozen claim that this one band explains the complete latent effect.',
                limitation='Two opposite-color recipients, one layout, seed241 and cached new paraphrases. Latent is a persistent carrier; prior readout/MLP writer remains unidentified.'),
            scope='Two recipients; honest84-step prefix replay to actual step3/project, then own/opposite-color native latent through typed Act.replace while own conditioning persists. Four projected parents, eight sealed reader forecasts, eight27-step native image suffixes. Opposite V-band restores/transplants form a persistent-latent x mediator square. Four historical own-corner controls; no new encoding/noise or full-image numerical prediction.',
            planned_counts=dict(sdpa=8,staged_matmuls=0,staged_softmax=0,linear=24,layernorm=8,swiglu=8,
                native_sdpa=350,native_blocks=350,native_transitions=388,images=8,model_loads=1,encodes=0,noise_draws=0,prefix_stops=4,latent_acts=2))
    if panel in ('commit','last-writer'):
        c['original_source_sha256']={**c['original_source_sha256'],'diffusers/schedulers/scheduling_flow_match_euler_discrete.py':'8b96f25a6170480fb02decb58904e026250d6d68be5de8a7b8785b4c721e9d80'}
        recipes=read(fresh/'parameter-artifacts.json')['artifacts']
        names=('x_embedder.weight','transformer_blocks.0.attn.to_v.weight')
        ancestry={k:c.pop(k) for k in ('source_job','route_screen_job','route_audit_sha256','selected_head') if k in c}
        c.pop('text_parameters',None)
        c.update(prior_commit=True,schema='mdb-flux-commit-factorial-plan-v1',source_job=jid,
            recipe_ancestry=dict(inherited_metadata=ancestry,manifest_sha256=sha(fresh/'parameter-artifacts.json'),source_binding_sha256=sha(fresh/'source-binding.json')),
            selection=dict(rule='Paired opposite-color carry and current-flow source at both layouts; fixed imageV band512:768. No head selection, encoding or new random state.',source_job=jid,source_audit_sha256=sha(evidence/'audit.json')),
            forecast_parameter_sha256={a['source']['tensor']:a['source']['payload_sha256'] for a in recipes if a['source']['tensor'] in names},
            expected_prefix_counts=dict(native_blocks=300,native_sdpa=300,native_transitions=336),
            case_specs=[dict(id=f'latent-z{z}n{n}') for z,n in ((0,0),(0,1),(1,0),(1,1))]+[dict(id=f'band-z{z}n{n}') for z,n in ((0,1),(1,0),(1,1))],
            historical_controls={**{r+'.latent-z0n0':r+'.base' for r in parents},**{r+'.band-z1n1':r+'.band2' for r in parents}},
            semantic_hypotheses=dict(stage='Exploratory carry versus current flow contribution; all16commit/I/V forecasts seal before hybrid component targets.',
                prediction='Carry-only z1n0 exceeds flow-only z0n1 in signed RGB projection onto z1n1 and in absolute baseline-mask green response, under both whole-latent and V-band-only consumers, for each recipient. Negative green sign expected. Retain every miss.',
                arithmetic='Original Euler multiply/add/cast, full x_embedder and first image norm/modulation/to_v; original shapes and CUDA/BF16 primitive profile.',
                controls='Four natural00 own replays and four band11 historical controls. Natural11 arithmetic already observed during source prefixes. New01/10 transplant proximal flow without regenerating it after changing carry.',
                consumer='Full native final pass versus fixed-own Q/K/I and all-other-V with only imageV rows512:768 transplanted; signed effects, factorial interaction and finite-rounding defects retained.',
                limitation='Four source contexts, shared seed241. No earlier attention/MLP writer identification, independent floating-point implementation, numerical RGB prediction, or semantic head claim.'),
            scope='Four honest84-transition prefixes to source Z2/N2 and own Z3.16sealed mathematical commit/I/V forecasts;16original scheduler component checks feeding actual returns into genuine project-latent Acts;16whole-latent plus12actual-produced-V-band native final-pass futures. Original parameters, no encoder/noise/retries.',
            planned_counts=dict(model_loads=1,encodes=0,noise_draws=0,native_blocks=1000,native_sdpa=1000,native_transitions=1120,
                mathematical_commits=16,forecast_linear=32,forecast_layernorm=16,native_scheduler_components=16,latent_acts=16,images=28))
        if set(c['forecast_parameter_sha256'])!=set(names):raise ValueError('missing original commit forecast parameter recipes')
    if panel=='last-writer':
        c['original_source_sha256']={**c['original_source_sha256'],'diffusers/models/normalization.py':'e92ebbb130082578f3cff3361891a1adaa32331347e7bb09e4c70b208a0a6059'}
        if control_study is None:raise ValueError('audited commit control study required')
        controls=control_study/'compact-collection-02/extracted/binding-minimal-result';cr=read(controls/'audit.json')
        if cr['mechanics_status']!='verified' or any(sha(controls/n)!=v for n,v in read(controls/'files.json').items()):raise ValueError('commit control audit changed')
        c.pop('prior_commit');names=(*names,'norm_out.linear.weight','proj_out.weight')
        c.update(last_writer=True,schema='mdb-flux-last-writer-plan-v1',
            historical_control_root=str(Path(c['output_scratch'])/cr['source_job']/'binding-minimal-result'),historical_control_manifest_sha256=cr['native_manifest_sha256'],
            historical_controls={r+f'.r{i}u{i}':r+('.latent-z0n0' if i==0 else '.latent-z0n1') for r in parents for i in (0,1)},
            forecast_parameter_sha256={a['source']['tensor']:a['source']['payload_sha256'] for a in recipes if a['source']['tensor'] in names},
            case_specs=[dict(id=f'r{ri}u{ui}') for ri,ui in ((0,0),(0,1),(1,0),(1,1))],
            expected_prefix_counts=dict(native_blocks=300,native_sdpa=300,native_transitions=336,source_write_captures=4),
            selection=dict(rule='Step2/single19 incoming combined R versus raw fused to_out U; complete text/image transplants, recipient gate/temb/Z2/conditioning fixed.',source_job=jid,control_job=cr['source_job']),
            semantic_hypotheses=dict(stage='Exploratory last learned writer, frozen before mixed block targets.',
                prediction='Incoming residual-only r1u0 exceeds new-write-only r0u1 in signed RGB projection onto r1u1 and in absolute baseline-green score change in each recipient; both green effects expected negative. Retain all misses.',
                numerical='All16 complete Y19/N2/Z3/I3/V3 predictions seal before mixed target blocks; original full geometry/primitives and gate once.',
                controls='Own/own equals prior baseline; source/source with recipientZ2 fixed equals prior flow-only. Eight historical controls; eight crossed producer-state occurrences.',
                limitation='Combined U includes fused attention/MLP projection, not separated H/M. U is clamped, not regenerated from chosen R. One shared seed/four dependent contexts. Native RGB observed, not numerically forecast.'),
            scope='Four84-step honest source replays; capture step2/single19 R/U/gate then original N2/Z3.16sealed complete local-to-value forecasts;32typed image/text Acts;16explicit raw U-return transplants scoped to target step2only;16native31-operation full image futures. RecipientZ2/conditioning fixed; eight known controls, eight new mixed producer states.',
            planned_counts=dict(model_loads=1,encodes=0,noise_draws=0,native_blocks=716,native_sdpa=716,native_transitions=832,
                forecast_linear=64,forecast_layernorm=32,forecast_silu=16,mathematical_writes=16,mathematical_commits=16,typed_acts=32,write_transplants=16,source_write_captures=4,images=16))
        if set(c['forecast_parameter_sha256'])!=set(names):raise ValueError('last-writer original forecast parameter recipes incomplete')
    run.mkdir(parents=True,exist_ok=False);save(run/'plan.json',c)
    extras=[(HERE/n,n) for n in ('flux_reader_route_future.py','flux_reader_routes.py','flux_reader_arithmetic.py','flux_reader_attention.py',
        'flux_source_receiver.py','flux_reentry_reference.py','flux_family_custody.py')]
    if panel=='upstream':extras.extend((HERE/n,n) for n in ('flux_reader_upstream.py','flux_latent_reader.py'))
    if panel in ('commit','last-writer'):extras.extend((HERE/n,n) for n in ('flux_commit_factorial.py','flux_latent_reader.py'))
    if panel=='last-writer':extras.append((HERE/'flux_last_writer.py','flux_last_writer.py'))
    for n in ('parameter-artifacts.json','retrieve_weights.py','source-binding.json'):
        shutil.copyfile(fresh/n,run/n);extras.append((run/n,n))
    worker=HERE/'flux_reader_route_future_worker.py';pre=run/'preflight.v1.json'
    save(pre,dict(schema_version='mrun-preflight-config-v1',hashed_roots=[worker.name,*[n for _,n in extras],pre.name],path_token_allowlist=[str(root),c['model_path'],c['output_scratch'],'binding-minimal-result']))
    extras.append((pre,pre.name))
    req=dict(schema='mdb-reader-'+panel+'-request-v1',worker_script=worker.name,config=c,model=c['model'],execution_environment=old['execution_environment'],
        needs=dict(cuda=True,host='gpuhost'),task_family='forward',backend='diffusers',device='cuda',dtype='bfloat16',batch_size=1,height=512,width=512,
        source_hashes={n:sha(p) for p,n in [(worker,worker.name),*extras]},
        resource_exception=dict(ram_mb=9216,vram_mb=10240,cpu_threads=4,disk_gb=2,est_wall_s=150,
            calibration_job='job-4c4cf4ac3624',measured_peak_rss_mb=8209.8,measured_peak_vram_mb=9264.,
            reason='Same scalar B1/512px model/VAE and16suffixes measured98.26s,8209.8MBRSS/9264MBVRAM. At most8extra attention calls for stream splits; no extra blocks, encoders or weights.9GBRAM/10GBVRAM reserve,150sestimate.'),
        scheduling_contract=one_lease_scheduling_contract(model_loads=1,logical_operations=32,logical_branches=16,logical_checkpoint_replays=16,max_local_work_items=64,
            checkpoint_policy='One resident model; declared sealed forecasts before native target suffixes. No encodes/noise/retries; '+panel+' factorial cases.'))
    if panel=='heads':
        n=len(parents)*len(c['case_specs'])
        req['resource_exception'].update(ram_mb=10240,disk_gb=4,est_wall_s=360,reason='Same measured resident B1/512px model/VAE and27-step suffix.44suffixes instead of16; prepared operands are now recipes, not per-case retained KV copies.10GBRAM/VRAM,360s estimate;600s worker/900s outer. No prefix or encoder.')
        req['scheduling_contract']=one_lease_scheduling_contract(model_loads=1,logical_operations=2*n,logical_branches=n,logical_checkpoint_replays=n,max_local_work_items=2*n,
            checkpoint_policy=f'One model, {n} sealed local reader forecasts then {n} native suffixes; paired image head groups. No target-ranked selection inside the panel, no encodes/noise/retries.')
    elif panel=='upstream':
        req['resource_exception'].update(est_wall_s=180,reason='Same measured resident transformer/VAE, two84-step source-prefix replays plus8suffixes,350blocks/8images; no encoder or new noise. Existing9GBRAM/10GBVRAM covers measured scalar geometry.')
        req['scheduling_contract']=one_lease_scheduling_contract(model_loads=1,logical_operations=24,logical_branches=8,logical_checkpoint_replays=8,max_local_work_items=32,
            checkpoint_policy='Two native84-step prefix replays;2typed latent Acts;4projected parents/4pre-attention stops;8sealed forecasts then8suffixes. One model, no encoder/noise/retries.')
    elif panel=='commit':
        req['resource_exception'].update(ram_mb=10240,disk_gb=2,est_wall_s=180,
            calibration_job='job-d521b09f9834',measured_peak_rss_mb=4948.9,measured_peak_vram_mb=9380.,
            reason='28future geometry measured117.63s scheduler/71.40s experiment,4948.9MBsampledRSS/9380MBVRAM/390MBraw. Later same-pipeline last-writer load was killed at6993MBRSS above6758MBceiling with6GiBRAM. Restore established10GiBRAM/10GiBVRAM envelope;2GBdisk/180sestimate/600sworker/900souter.')
        req['scheduling_contract']=one_lease_scheduling_contract(model_loads=1,logical_operations=56,logical_branches=28,logical_checkpoint_replays=28,max_local_work_items=84,
            checkpoint_policy='Four84-transition source prefixes;16sealed commit/I/V forecasts;16original scheduler component checks;16typed project-latent Acts;28native28-transition futures/28VAE.1120navigation steps/1000blocks. One finite lease,0encodes/noise/retries; paired carry x flow and fixed-receiver V-band consumers.')
    elif panel=='last-writer':
        req['resource_exception'].update(ram_mb=10240,est_wall_s=180,calibration_job='job-d521b09f9834',measured_peak_rss_mb=4948.9,measured_peak_vram_mb=9380.,
            reason='Same model/512px VAE. Earlier last-writer job-e8f2d590a1e8 killed during setup at6993MBRSS above6758MBceiling with6GiB; previous fresh80 family peaked8889MBRSS. Restore established10GiBRAM/10GiBVRAM;2GBdisk/180sestimate/600sworker/900souter.16images/716blocks,one resident load,no extra encoding/noise.')
        req['scheduling_contract']=one_lease_scheduling_contract(model_loads=1,logical_operations=32,logical_branches=16,logical_checkpoint_replays=16,max_local_work_items=64,
            checkpoint_policy='Four84-step source prefixes;16sealed Y/N/Z/I/V forecasts;16native31-step suffixes/16VAE;32I/T Acts,16scoped U-return transplants.832navsteps/716blocks,0encodes/noise/retries. Eight controls+eightmixed states; one finite lease.')
    req['request_sha256']=hashlib.sha256(json.dumps(req,sort_keys=True,allow_nan=False).encode()).hexdigest();save(run/'request.json',req)
    runpy.run_path(str(HERE/'stage_flux_source_receiver.py'))['bind'](req['execution_environment']);stage_worker(run/'payload',worker=worker,config=c,request=req,additional_files=extras)
    return dict(request_sha256=req['request_sha256'],cases=len(parents)*len(c['case_specs']))


def submit(run):
    from mdb_lanes.job_support import guarded_mrun_launch
    from mdb_lanes.payload import worker_command
    r=read(run/'request.json');runpy.run_path(str(HERE/'stage_flux_source_receiver.py'))['bind'](r['execution_environment'])
    if (run/'submission.json').exists() or any(sha(run/'payload'/n)!=v for n,v in r['source_hashes'].items()):raise ValueError('changed/already submitted streams campaign')
    cmd=worker_command(r['worker_script']);cmd.insert(cmd.index('python')+1,'-B');os.environ.setdefault('MRUN_URL','http://192.0.2.10:9025')
    resources={k:r['resource_exception'][k] for k in ('ram_mb','vram_mb','cpu_threads','disk_gb','est_wall_s')}
    panel=r['config'].get('panel','streams');pc=r['config']['planned_counts']
    job=guarded_mrun_launch(cmd,request=r,model=r['model'],task='forward',experiment='mdb-reader-'+panel,payload=run/'payload',gpu=True,needs=r['needs'],prefer_host='gpuhost',timeout_s=900,preflight=True,retry_on_kill=False,**resources,
        note=f"{pc['images']} B1/512px {panel} futures, all local forecasts seal before targetblocks. One model, {pc['native_transitions']} steps/{pc['native_blocks']} blocks/{pc['native_sdpa']} native SDPA/{pc['images']} VAE; pre-seal prefix blocks={r['config']['expected_prefix_counts']['native_blocks']},0encodes/noise/retries. Paired fixed head cohorts or declared factorial. {resources['est_wall_s']}s estimate/600s worker/900s outer; measured resident model memory.")
    save(run/'submission.json',dict(job_id=str(job)));return dict(job_id=str(job))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--fresh',type=Path);p.add_argument('--audit',type=Path);p.add_argument('--panel',choices=('streams','kv','value-streams','heads','upstream','commit','last-writer'),default='streams');p.add_argument('--operand-study',type=Path);p.add_argument('--head-groups',help='JSON list of image head lists');p.add_argument('--control-study',type=Path);p.add_argument('--submit',action='store_true');a=p.parse_args()
    print(json.dumps(submit(a.run.resolve()) if a.submit else stage(a.run.resolve(),a.fresh.resolve(),a.audit.resolve(),a.panel,a.operand_study.resolve() if a.operand_study else None,json.loads(a.head_groups) if a.head_groups else None,a.control_study.resolve() if a.control_study else None)))
