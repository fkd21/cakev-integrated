"""Build a self-contained Colab notebook and source ZIP; exclude outputs/secrets."""
from pathlib import Path
import argparse
import base64
import io
import json
import zipfile

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--t4',action='store_true',help='Build the separate sm_75-only T4 development notebook')
args=parser.parse_args()
profile='t4-development' if args.t4 else 'native'
allowed_targets=('sm_75',) if args.t4 else ('sm_80','sm_89')
output_name='CAKEV_integrated_T4_colab.ipynb' if args.t4 else 'CAKEV_integrated_colab.ipynb'
pilot_prefix='pilot-t4-development-' if args.t4 else 'pilot-'
full_prefix='fixed_pool_full-t4-development-' if args.t4 else 'fixed_pool_full-'

root=Path(__file__).resolve().parents[1]
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(root.rglob('*')):
        rel=p.relative_to(root)
        if not p.is_file() or any(part.startswith('.') or part in {'__pycache__','build','results','third_party'} for part in rel.parts):continue
        if p.suffix not in {'.py','.toml','.json','.md','.sh','.cu'}:continue
        z.writestr('integrated/'+rel.as_posix(),p.read_bytes())
(root/'CAKEV_integrated.zip').write_bytes(buf.getvalue())
payload=base64.b64encode(buf.getvalue()).decode()
cells=[]
def markdown(s):cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(True)})
def code(s):cells.append({'cell_type':'code','metadata':{},'source':s.splitlines(True),'execution_count':None,'outputs':[]})
markdown('# CAKE-V integrated experiments\nSelect Runtime → Change runtime type → GPU. This notebook embeds the source code.\nRun the pilot first; inspect errors before expanding experiments. No GPU results have been prefilled.\nAgent runs additionally require a separately authenticated Codex/Claude CLI on this runtime.')
if args.t4:
    cells[0]['source']=('# CAKE-V integrated T4 development experiments\n'
        'Select a T4 GPU runtime. This is the explicitly selected sm_75 development configuration, '
        'separate from the A100/L4 configuration. The candidate pool, numerical tests and real Volta gate are unchanged.\n'
        'Run the pilot first and retain failures and partial attempts. T4 compatibility is established only by observed results. '
        'Agent runs additionally require a separately authenticated Codex/Claude CLI.\n').splitlines(True)
code("import base64, io, zipfile, pathlib, os\narchive=zipfile.ZipFile(io.BytesIO(base64.b64decode("+repr(payload)+")))\narchive.extractall('/content/cakev_submission')\nos.chdir('/content/cakev_submission/integrated')\nprint(pathlib.Path.cwd())")
code("import sys, json\nfrom tools.pilot_support import EvidenceRun, validate_pilot, write_manifest\n"
     +"RUN_PROFILE="+repr(profile)+"\nDEVELOPMENT_TARGET="+repr(args.t4)+"\n"
     +"EVIDENCE=EvidenceRun(root="+repr('results/evidence-t4-development' if args.t4 else 'results/evidence')+")\n"
     +"with zipfile.ZipFile(EVIDENCE.path/'source.zip','w',zipfile.ZIP_DEFLATED) as saved:\n    for name in archive.namelist():\n        saved.writestr(name,archive.read(name))\n"
     +"PILOT_OUT=pathlib.Path('results')/("+repr(pilot_prefix)+"+EVIDENCE.path.name)\n"
     +"configuration={'profile':RUN_PROFILE,'development_target':DEVELOPMENT_TARGET,'allowed_targets':"+repr(list(allowed_targets))+",'pilot_out':str(PILOT_OUT)}\n"
     +"(EVIDENCE.path/'configuration.json').write_text(json.dumps(configuration,indent=2),encoding='utf-8')\n"
     +"EVIDENCE.run('gpu-check',['nvidia-smi'])\nEVIDENCE.run('nvcc-check',['nvcc','--version'])\nimport torch\nassert torch.cuda.is_available(), 'Select a GPU runtime'\ncap=torch.cuda.get_device_capability()\nTARGET=f'sm_{cap[0]}{cap[1]}'\n"
     +"assert TARGET in "+repr(allowed_targets)+", "+repr('Select T4 for this development notebook' if args.t4 else 'Use A100 or L4 for this initial verified configuration')+"\n"
     +"configuration['target']=TARGET\n(EVIDENCE.path/'configuration.json').write_text(json.dumps(configuration,indent=2),encoding='utf-8')\nprint(RUN_PROFILE, TARGET, PILOT_OUT)")
setup="set -euo pipefail\napt-get update -qq\napt-get install -y -qq build-essential m4 libz3-dev pkg-config curl\nif ! command -v cargo >/dev/null; then\n  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs -o /tmp/cakev-rustup.sh\n  sh /tmp/cakev-rustup.sh -y --profile minimal\nfi\nexport PATH=\"$HOME/.cargo/bin:$PATH\"\nbash tools/setup_linux.sh"
code("EVIDENCE.run('setup',['bash','-lc',"+repr(setup)+"])")
code("os.environ['VOLTA']=str(pathlib.Path('build/volta/release/volta').resolve())\nos.environ['VOLTA_SRC']=str(pathlib.Path('third_party/volta').resolve())\nEVIDENCE.environment()\nEVIDENCE.run('volta-version',[os.environ['VOLTA'],'--version'])\nEVIDENCE.run('tests',[sys.executable,'-m','pytest','tests','-q'])\nEVIDENCE.run('parser-tests',[sys.executable,'-m','pytest','upstream/verifier/tests/test_parse.py','-q'])")
if args.t4:
    code("# Four real T4 development checks before the complete candidate pool\nSMOKE_OUT=pathlib.Path('results')/('smoke-t4-development-'+EVIDENCE.path.name)\nEVIDENCE.run('smoke-t4',[sys.executable,'-u','tools/smoke_t4.py','--target',TARGET,'--out',str(SMOKE_OUT)])")
markdown('## Fixed-pool pilot\nThis uses real Volta and 63 candidates per kernel/arm. B and C see the same fixed candidate stream; this experiment measures gating, not agent learning.')
code("assert not PILOT_OUT.exists(), 'Preserve this attempt; rerun the GPU/evidence cell for a fresh output directory'\nEVIDENCE.run('pilot',[sys.executable,'-u','-m','cakev.experiment','--target',TARGET,'--seeds','1','--out',str(PILOT_OUT)])\nvalidate_pilot(PILOT_OUT)\nEVIDENCE.run('pilot-audit',[sys.executable,'tools/audit_pilot.py','--results',str(PILOT_OUT)])")
markdown('## Five repeats after pilot inspection\nChange RUN_FULL only after the pilot completed. Stop and diagnose tool errors rather than treating them as detected bugs.')
code("RUN_FULL=False\nif RUN_FULL:\n    EVIDENCE.run('full',[sys.executable,'-u','-m','cakev.experiment','--target',TARGET,'--seeds','5','--out',"+repr('results/'+full_prefix)+"+EVIDENCE.path.name])")
markdown('## Real agent smoke, then A/B/C\n'
         'Install the official Codex CLI in the GPU runtime terminal with `npm install -g @openai/codex`. '
         'Authenticate there with `codex login --device-auth`, complete the official browser flow, and check '
         '`codex login status`. Do not put credentials or login output in notebook cells, command logs, or result archives. '
         'The selected small-budget model is `gpt-6-luna`; confirm it is available to the authenticated account. '
         'Change RUN_AGENT only when the CLI is ready. Agent inference consumes account usage.\n\n'
         'One C/add smoke permits 4 candidates, then successful completion and an independent audit unlock '
         'six A/B/C runs with up to 8 candidates each. Every run requires at least two distinct candidates '
         'and an accepted final selection. A failure stops this cell and retains the partial attempt. '
         'Rerunning the cell creates a fresh attempt. Raw CLI JSONL retains the reported token usage.')
code("""RUN_AGENT=False
AGENT='codex'
MODEL='gpt-6-luna'
if RUN_AGENT:
    import uuid
    assert MODEL, 'Set the authorized model'
    AGENT_OUT=pathlib.Path('results')/('agent-'+RUN_PROFILE+'-'+EVIDENCE.path.name+'-'+uuid.uuid4().hex[:8])
    AGENT_SMOKE_OUT=AGENT_OUT/'smoke'
    AGENT_ABC_OUT=AGENT_OUT/'abc'
    agent_command=[sys.executable,'-u','-m','cakev.agent_experiment','--agent',AGENT,
                   '--model',MODEL,'--target',TARGET,'--min-candidates','2',
                   '--timeout','900','--repeats','1']
    EVIDENCE.run('agent-smoke',agent_command+['--arms','C','--workloads','f32_add',
                 '--budget','4','--max-tool-calls','20','--out',str(AGENT_SMOKE_OUT)])
    EVIDENCE.run('agent-smoke-audit',[sys.executable,'-m','cakev.agent_audit','--results',str(AGENT_SMOKE_OUT)])
    EVIDENCE.run('agent-abc',agent_command+['--arms','A','B','C','--workloads','f32_add','f32_mul',
                 '--budget','8','--max-tool-calls','40','--out',str(AGENT_ABC_OUT)])
    EVIDENCE.run('agent-abc-audit',[sys.executable,'-m','cakev.agent_audit','--results',str(AGENT_ABC_OUT)])
    EVIDENCE.run('agent-artifact-audit',[sys.executable,'tools/audit_agent_artifacts.py','--results',str(AGENT_OUT)])
""")
if args.t4:
    markdown('## Seeded real-agent repair comparison\n'
         'After CLI authentication, enable RUN_REPAIR to run twelve independent sessions: '
         'add/mul × duplicate-store/tail-overrun × A/B/C. Each agent must submit the same '
         'starting candidate for its case, charged against a cap of four candidates, then '
         'autonomously propose at least one further candidate. A sees no verifier result, '
         'B sees only the gate, and C also sees diagnostics. Read `tools/repair_protocol.md`. '
         'All scheduled outcomes, including failure to repair, are retained without retries. '
         'This is one repeat in a bounded recipe space; it does not establish statistical superiority.')
    code("""RUN_REPAIR=False
if RUN_REPAIR:
    import uuid
    REPAIR_OUT=pathlib.Path('results')/('repair-'+RUN_PROFILE+'-'+EVIDENCE.path.name+'-'+uuid.uuid4().hex[:8])
    repair_command=[sys.executable,'-u','-m','cakev.agent_experiment','--agent','codex',
                    '--model','gpt-6-luna','--target',TARGET,'--profile','repair',
                    '--repair-cases','dup_store_race','tail_overrun','--budget','4',
                    '--min-candidates','2','--max-tool-calls','20','--timeout','900',
                    '--repeats','1','--arms','A','B','C','--workloads','f32_add','f32_mul',
                    '--out',str(REPAIR_OUT)]
    EVIDENCE.run('agent-repair',repair_command,check=False)
    EVIDENCE.run('repair-audit',[sys.executable,'-m','cakev.agent_audit','--results',str(REPAIR_OUT)],check=False)
    EVIDENCE.run('repair-artifact-audit',[sys.executable,'tools/audit_agent_artifacts.py','--results',str(REPAIR_OUT)],check=False)
    EVIDENCE.run('repair-report',[sys.executable,'tools/summarize_repair_results.py',
                 '--results',str(REPAIR_OUT),'--out',str(REPAIR_OUT/'report')],check=False)
""")
markdown('## Save results (also run after a failed stage)\n'
         'Download all logs before disconnecting the runtime. The archive includes complete and partial attempts, '
         'setup/test output, agent transcripts and tool ledgers, verifier streams, effective source, referenced '
         'compiler cache files and SHA-256 manifests; it excludes CLI authentication files. '
         'A completed archive alone does not mean a pilot passed: inspect command exit codes, '
         'fixed-pool completeness.json, and agent audit.json. Missing cache files are listed explicitly.')
code("""import hashlib, shutil
# Keep the runtime's effective source, including any deliberate runtime fixes.
with zipfile.ZipFile(EVIDENCE.path/'source_effective.zip','w',zipfile.ZIP_DEFLATED) as saved:
    for item in sorted(pathlib.Path('.').rglob('*')):
        if not item.is_file() or any(part.startswith('.') or part in {'__pycache__','build','results','third_party'} for part in item.parts):
            continue
        if item.suffix in {'.py','.toml','.json','.md','.sh','.cu'}:
            saved.write(item,'integrated/'+item.as_posix())
# Export manifests include aligned references as well as evaluated candidates.
library_parents=set()
collection_errors=[]
for manifest_path in pathlib.Path('results').rglob('export.json'):
    try:
        library=json.loads(manifest_path.read_text(encoding='utf-8')).get('files',{}).get('library')
        if library:
            library_parents.add(pathlib.Path(library).resolve().parent)
    except (OSError,ValueError) as error:
        collection_errors.append({'path':str(manifest_path),'error':str(error)})
cache_manifest=[]
with zipfile.ZipFile(EVIDENCE.path/'compiled_artifacts.zip','w',zipfile.ZIP_DEFLATED) as saved:
    for parent in sorted(library_parents):
        if not parent.is_dir():
            collection_errors.append({'path':str(parent),'error':'Referenced cache directory missing'})
            continue
        key=hashlib.sha256(str(parent).encode()).hexdigest()[:16]
        for item in sorted(parent.rglob('*')):
            if item.is_file() and not item.is_symlink():
                member='cache/'+key+'/'+item.relative_to(parent).as_posix()
                saved.write(item,member)
                cache_manifest.append({'original_path':str(item),'archive_path':member,
                                       'sha256':hashlib.sha256(item.read_bytes()).hexdigest(),'bytes':item.stat().st_size})
(EVIDENCE.path/'compiled_artifacts_manifest.json').write_text(json.dumps(cache_manifest,indent=2),encoding='utf-8')
(EVIDENCE.path/'collection_errors.json').write_text(json.dumps(collection_errors,indent=2),encoding='utf-8')
EVIDENCE.run('report',[sys.executable,'tools/summarize_results.py','--results','results'],check=False)
from IPython.display import Markdown, display
report=pathlib.Path('results/analysis/report.md')
if report.exists():
    display(Markdown(report.read_text(encoding='utf-8')))
manifest=write_manifest()
from google.colab import files
archive_path=shutil.make_archive('/content/cakev_experiment_results-'+EVIDENCE.path.name,'zip','results')
print(archive_path,'files:',len(manifest),'cache files:',len(cache_manifest),'collection errors:',collection_errors)
files.download(archive_path)
""")
notebook={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'accelerator':'GPU','cakev':{'profile':profile,'development_target':args.t4,'allowed_targets':list(allowed_targets)}},'cells':cells}
if args.t4: notebook['metadata']['colab']={'gpuType':'T4','name':output_name}
(root/output_name).write_text(json.dumps(notebook),encoding='utf-8')
print('Created source ZIP and',output_name,'('+profile+')')
