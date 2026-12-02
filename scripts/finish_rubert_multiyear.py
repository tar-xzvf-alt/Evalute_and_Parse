"""One explicit annotation continuation, immutable merge, then Windows A/B training.

Never repeats accepted labels or schema-rejected batches. The caller can explicitly
authorize one failed transport batch; subsequent failures stop without retries.
The first-pass files and the previously assembled partial dataset stay untouched.
"""
import argparse
import base64
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_rubert_multiyear_annotation as annotation
from src.rubert_dataset import ASSESSMENTS, CHECKPOINT, REVISION, read_jsonl
from src.rubert_training import load_dataset, training_topic_weights

SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
       '-o', 'ConnectTimeout=10', 'Admin@192.168.0.241']
PYTHON = r'D:\RuBERT\.venv-rubert\Scripts\python.exe'
MODEL_FILES = ['src/rubert_dataset.py', 'src/rubert_model.py', 'src/rubert_training.py',
               'scripts/train_rubert_pair.py', 'tests/test_rubert_dataset.py',
               'tests/test_rubert_model.py', 'tests/test_rubert_supervisor.py']


def remote_python(script, timeout=60, payload=None):
    if payload is None:
        command = PYTHON + ' -'
        data = script.encode('utf-8')
    else:
        encoded = base64.b64encode(script.encode()).decode()
        command = PYTHON + ' -c "import base64;exec(base64.b64decode(\'' + encoded + '\'))"'
        data = payload
    result = subprocess.run(SSH + [command], input=data, capture_output=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError('Remote command failed; inspect saved stage before retrying')
    return json.loads(result.stdout.decode('utf-8-sig'))


def has_complete_valid_response(events, expected_ids):
    """A finish event alone is not proof of a complete answer to this batch.

    Transport errors may be followed by another message containing only a suffix
    or subset. Block resubmission only when an entire completed response matches
    the original IDs and schema; never combine or promote partial messages here.
    """
    messages = {}
    for event in events:
        identifier = event.get('part', {}).get('messageID')
        if identifier:
            messages.setdefault(identifier, []).append(event)
    for candidate in [events] + list(messages.values()):
        try:
            rows, _ = annotation.parse_response(candidate, expected_ids)
            for row in rows:
                annotation.validate_label(row)
            return True
        except (ValueError, TypeError, KeyError):
            continue
    return False


def prepare_continuation(sample, destination, retry_transport_batch=None):
    assert not destination.exists(), 'Never overwrite or silently restart a continuation'
    frozen = json.loads((sample / 'selection_manifest.json').read_text())
    original = sample / 'luna_low_028r2'
    status = json.loads((original / 'run_manifest.json').read_text())
    assert status['status'] != 'running', 'Original job must be stopped'
    assert frozen['model'] == annotation.MODEL
    for relative, expected in frozen.get('input_sha256', {}).items():
        assert annotation.sha(ROOT / relative) == expected, 'Original frozen input changed'
    for name, key in [('selection50000.jsonl', 'selection_sha256'),
                      ('new_annotation_selection.jsonl', 'new_selection_sha256'),
                      ('reused_labels.jsonl', 'reused_labels_sha256')]:
        assert annotation.sha(sample / name) == frozen[key]
    accepted = read_jsonl(original / 'predictions.jsonl')
    accepted_ids = {r['id'] for r in accepted}
    assert len(accepted) == len(accepted_ids) == status['valid']
    for row in accepted:
        annotation.validate_label({k: v for k, v in row.items() if k != 'batch'})
    requests = status['requests']
    submitted = [i for r in requests for i in r['ids']]
    assert len(submitted) == len(set(submitted)) == status['submitted']
    assert accepted_ids <= set(submitted)
    assert all(r['status'] != 'submitted' for r in requests), 'Ambiguous in-flight batch'
    selected_retry_ids = set()
    if retry_transport_batch is not None:
        last = requests[-1]
        assert last['batch'] == retry_transport_batch and last['status'] == 'provider_or_cli_error'
        assert not accepted_ids & set(last['ids'])
        events = read_jsonl(original / 'batches' / f'{last["batch"]:04}' / 'events.jsonl')
        assert any(e.get('type') == 'error' and e.get('error', {}).get('type') == 'provider.transport' for e in events)
        assert not has_complete_valid_response(events, last['ids']), 'Complete answer exists; recover offline, do not resubmit'
        selected_retry_ids = set(last['ids'])
    new_rows = read_jsonl(sample / 'new_annotation_selection.jsonl')
    pending = {r['id'] for r in new_rows} - set(submitted)
    desired = pending | selected_retry_ids
    assert desired and not desired & accepted_ids
    batches = []
    for path in sorted((sample / 'batches').glob('*.json')):
        assert annotation.sha(path) == frozen['batch_sha256'][path.name]
        rows = json.loads(path.read_text())['posts']
        ids = {r['id'] for r in rows}
        if ids & desired:
            assert ids <= desired, 'Never silently resubmit part of a completed batch'
            batches.append(path)
    assert {r['id'] for p in batches for r in json.loads(p.read_text())['posts']} == desired
    destination.mkdir(); (destination / 'batches').mkdir()
    for name in ['selection50000.jsonl', 'reused_labels.jsonl']:
        shutil.copyfile(sample / name, destination / name)
    annotation.write_jsonl(destination / 'new_annotation_selection.jsonl', (r for r in new_rows if r['id'] in desired))
    for path in batches:
        shutil.copyfile(path, destination / 'batches' / path.name)
    manifest = {**frozen, 'status': 'explicit_continuation_frozen_before_requests',
                'created_utc': annotation.now(), 'new_llm_inputs': len(desired),
                'new_selection_sha256': annotation.sha(destination / 'new_annotation_selection.jsonl'),
                'batch_sha256': {p.name: annotation.sha(p) for p in sorted((destination / 'batches').glob('*.json'))},
                'original_batch_names_in_order': [p.name for p in batches],
                'previously_unsubmitted_inputs': len(pending),
                'explicit_transport_retry_inputs': len(selected_retry_ids),
                'explicit_transport_retry_batch': retry_transport_batch,
                'schema_rejected_inputs_retried': 0, 'accepted_labels_retried': 0,
                'first_pass_accepted_labels': len(accepted),
                'first_pass_status_sha256': annotation.sha(original / 'run_manifest.json'),
                'first_pass_predictions_sha256': annotation.sha(original / 'predictions.jsonl'),
                'original_partial_dataset_manifest_sha256': annotation.sha(sample / 'dataset/manifest.json')}
    annotation.write_json(destination / 'selection_manifest.json', manifest)
    return manifest


def merge_dataset(sample, continuation, frozen):
    assert annotation.sha(sample / 'selection50000.jsonl') == frozen['selection_sha256']
    assert annotation.sha(sample / 'reused_labels.jsonl') == frozen['reused_labels_sha256']
    original = sample / 'luna_low_028r2'
    assert annotation.sha(original / 'run_manifest.json') == frozen['first_pass_status_sha256']
    assert annotation.sha(original / 'predictions.jsonl') == frozen['first_pass_predictions_sha256']
    assert annotation.sha(sample / 'dataset/manifest.json') == frozen['original_partial_dataset_manifest_sha256']
    selected = read_jsonl(sample / 'selection50000.jsonl')
    assert len(selected) == frozen['selected'] and len({r['id'] for r in selected}) == len(selected)
    by_id = {r['id']: r for r in selected}
    labels = {}; provenance = {}
    for record in read_jsonl(sample / 'reused_labels.jsonl'):
        label = record['label']; annotation.validate_label(label)
        assert record['id'] == label['id'] and record['id'] not in labels
        assert by_id[record['id']]['split'] == 'train'
        labels[record['id']] = label
        provenance[record['id']] = {'kind': 'reused_original', 'original_id': record['original_id'],
                                    'original_provenance': record['provenance']}
    for folder, kind in [(original, 'first_pass_luna_low_028r2'),
                         (continuation / 'luna_low_028r2', 'explicit_continuation_luna_low_028r2')]:
        for record in read_jsonl(folder / 'predictions.jsonl'):
            label = {k: v for k, v in record.items() if k != 'batch'}
            annotation.validate_label(label)
            assert label['id'] in by_id and label['id'] not in labels
            labels[label['id']] = label
            provenance[label['id']] = {'kind': kind, 'batch': record['batch'],
                                        'source': str((folder / 'predictions.jsonl').relative_to(sample))}
    dataset = continuation / 'dataset'; dataset.mkdir()
    manifest = {'status': 'provisional_machine_labels_not_human_gold', 'selected': len(selected),
                'accepted': len(labels), 'missing': len(selected) - len(labels),
                'checkpoint': CHECKPOINT, 'revision': REVISION, 'seed': annotation.SEED,
                'assessments': ASSESSMENTS, 'topics': list(range(1, 9)),
                'model': annotation.MODEL, 'prompt_revision': '0.2.8-r2',
                'splits_preserved_from_frozen_selection': True, 'corrections_applied': False,
                'schema_rejected_inputs_retried': 0, 'support': {},
                'selection_sha256': frozen['selection_sha256'],
                'old_partial_dataset_preserved': True, 'training_started': False}
    mapping = json.loads((sample / 'full_corpus_group_membership.json').read_text())
    old = ROOT / 'data/raw/pfo/training2019'
    protected = read_jsonl(old / 'rubert_baseline_v1_seed20261107/validation.jsonl')
    protected += read_jsonl(old / 'rubert_baseline_v1_seed20261107/test.jsonl')
    protected += read_jsonl(old / 'rubert_control1000_seed20261112/selection.jsonl')
    blocked = {mapping[annotation.raw_id(r)] for r in protected}
    assert not {r['near_group_id'] for r in selected} & blocked
    for split in ['train', 'validation', 'test']:
        rows = [{**r, 'include': labels[r['id']]['include'], 'assessment': labels[r['id']]['assessment'],
                 'topics': labels[r['id']]['topics'], 'label_origin': provenance[r['id']]['kind'],
                 'provenance': provenance[r['id']]}
                for r in selected if r['split'] == split and r['id'] in labels]
        annotation.write_jsonl(dataset / (split + '.jsonl'), rows)
        target = sum(r['split'] == split for r in selected)
        manifest['support'][split] = {'A': len(rows), 'B': sum(r['include'] for r in rows),
                                     'target_rows': target, 'coverage': len(rows) / target,
                                     'assessment': dict(Counter(r['assessment'] for r in rows if r['include'])),
                                     'topics': dict(Counter(t for r in rows for t in r['topics'])),
                                     'regions': dict(Counter(r['source_region'] for r in rows)),
                                     'years': dict(Counter(r['year'] for r in rows))}
    annotation.write_json(continuation / 'missing_label_ids.json', sorted(set(by_id) - set(labels)))
    manifest['artifact_sha256'] = {p.name: annotation.sha(p) for p in dataset.iterdir() if p.is_file()}
    annotation.write_json(dataset / 'manifest.json', manifest)
    load_dataset(dataset, 'A'); _, b = load_dataset(dataset, 'B'); training_topic_weights(b['train'])
    return dataset, manifest


def launch_training(destination, dataset, frozen_code):
    """Transfer an explicit allowlist, verify remotely, then submit one durable job."""
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    project = 'D:/RuBERT/project_multiyear50k_' + stamp
    run_dir = 'D:\\RuBERT\\outputs\\multiyear50k_' + stamp
    task_name = 'ParseVK-RuBERT-Multiyear50k-' + stamp
    event_name = 'Global\\ParseVK_Multiyear50k_' + stamp
    files = {name: destination / 'source_snapshot' / name for name in MODEL_FILES}
    files.update({'dataset/' + p.name: p for p in dataset.iterdir() if p.is_file()})
    for name, expected in frozen_code.items():
        assert annotation.sha(files[name]) == expected
    archive = destination / 'training_deployment.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as bundle:
        for name, path in files.items():
            bundle.writestr(name, path.read_bytes())
    expected = {name: annotation.sha(path) for name, path in files.items()}
    script = r'''import sys,zipfile,io,json,hashlib,subprocess,os,shutil
from pathlib import Path
payload=sys.stdin.buffer.read();root=Path(PROJECT);expected=json.loads(EXPECTED)
assert Path('D:/RuBERT/.parsevk-training-root').is_file() and not root.exists()
assert shutil.disk_usage('D:/').free>10*2**30
assert hashlib.sha256(payload).hexdigest()==ARCHIVE_SHA
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
 assert set(archive.namelist())==set(expected)
 for name in archive.namelist():
  p=Path(name);assert not p.is_absolute() and '..' not in p.parts
 root.mkdir();archive.extractall(root)
for name,value in expected.items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==value,name
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['HF_HOME']='D:/RuBERT/cache/huggingface';os.environ['PYTHONUTF8']='1'
test=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],cwd=root,capture_output=True)
(root/'preflight_tests_stdout.log').write_bytes(test.stdout);(root/'preflight_tests_stderr.log').write_bytes(test.stderr)
assert test.returncode==0,'Remote offline tests failed'
sys.path.insert(0,str(root))
from src.rubert_training import load_dataset,training_topic_weights
import torch
assert torch.cuda.is_available()
_,a=load_dataset(root/'dataset','A');_,b=load_dataset(root/'dataset','B');training_topic_weights(b['train'])
print(json.dumps({'status':'deployed_and_verified','project':str(root),'archive_sha256':ARCHIVE_SHA,
 'tests_returncode':test.returncode,'gpu':torch.cuda.get_device_name(0),'A_counts':{s:len(r) for s,r in a.items()},'B_counts':{s:len(r) for s,r in b.items()}}))
'''.replace('PROJECT', repr(project)).replace('EXPECTED', repr(json.dumps(expected))).replace('ARCHIVE_SHA', repr(annotation.sha(archive)))
    deployment = remote_python(script, timeout=300, payload=archive.read_bytes())
    annotation.write_json(destination / 'training_deployment.json', deployment)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    launch = {'status': 'submission_planned', 'task_name': task_name, 'run_dir': run_dir,
              'project': project, 'event_name': event_name, 'source_commit': commit,
              'source_sha256': frozen_code, 'dataset_manifest_sha256': annotation.sha(dataset / 'manifest.json'),
              'tasks': ['A', 'B'], 'balance_topics': True, 'epochs_each': 3, 'max_length': 512,
              'automatic_retries': 0, 'test_evaluation_in_training': False,
              'requested_utc': annotation.now()}
    passport = destination / 'training_launch.json'
    assert not passport.exists(); annotation.write_json(passport, launch)
    powershell = r'''
$ErrorActionPreference='Stop'
$ProgressPreference='SilentlyContinue'
[Console]::OutputEncoding=New-Object System.Text.UTF8Encoding
$taskName='__TASK__'; $runDir='__RUN__'; $eventName='__EVENT__'; $project='__PROJECT__'
if(Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue){throw 'Task already exists'}
if(Test-Path $runDir){throw 'Run output already exists'}
$running=Get-ScheduledTask | Where-Object {$_.TaskName -like 'ParseVK-RuBERT*' -and $_.State -eq 'Running'}
if($running){throw 'Another managed training task is running'}
$handle=New-Object System.Threading.EventWaitHandle($false,[System.Threading.EventResetMode]::ManualReset,$eventName)
try {
 $arguments='"'+$project+'\scripts\train_rubert_pair.py" --project "'+$project+'" --runtime-root "D:\RuBERT" --dataset "'+$project+'\dataset" --tasks A B --balance-topics --run-dir "'+$runDir+'" --source-commit __COMMIT__ --event-name "'+$eventName+'"'
 $action=New-ScheduledTaskAction -Execute 'D:\RuBERT\.venv-rubert\Scripts\python.exe' -Argument $arguments -WorkingDirectory $project
 $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType S4U -RunLevel Limited
 $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Hours 8) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
 Register-ScheduledTask -TaskName $taskName -Action $action -Principal $principal -Settings $settings -Description 'One authorized multiyear50k A then weighted B training; offline; no test tuning or retries' | Out-Null
 Start-ScheduledTask -TaskName $taskName
 [ordered]@{status='submitted';task_name=$taskName;run_dir=$runDir;submitted_utc=[DateTime]::UtcNow.ToString('o')} | ConvertTo-Json | Set-Content -Encoding UTF8 ('D:\RuBERT\logs\'+$taskName+'_submission.json')
 Write-Output ('TRAINING SUBMITTED: '+$taskName)
 if(-not $handle.WaitOne([TimeSpan]::FromHours(8))){throw 'Wait timed out; inspect before retrying'}
 $status=Get-Content -Raw (Join-Path $runDir 'status.json') | ConvertFrom-Json
 Write-Output ($status | ConvertTo-Json -Depth 8)
 if($status.status -ne 'completed'){throw 'Training failed; inspect persistent logs'}
} finally {$handle.Dispose()}
'''.replace('__TASK__', task_name).replace('__RUN__', run_dir).replace('__EVENT__', event_name).replace('__PROJECT__', project.replace('/', '\\')).replace('__COMMIT__', commit)
    (destination / 'training_submission.ps1').write_text(powershell)
    wrapper = "[Console]::OutputEncoding=New-Object System.Text.UTF8Encoding; $OutputEncoding=[Console]::OutputEncoding; $ProgressPreference='SilentlyContinue'; & ([ScriptBlock]::Create([Console]::In.ReadToEnd()))"
    encoded = base64.b64encode(wrapper.encode('utf-16le')).decode()
    with (destination / 'training_waiter_stdout.log').open('wb') as out, (destination / 'training_waiter_stderr.log').open('wb') as err:
        result = subprocess.run(SSH + ['powershell.exe -NoProfile -NonInteractive -EncodedCommand ' + encoded],
                                input=powershell.encode(), stdout=out, stderr=err, timeout=8 * 3600 + 120)
    launch.update(status='waiter_finished' if result.returncode == 0 else 'waiter_failed_inspect_before_retry',
                  waiter_returncode=result.returncode, waiter_finished_utc=annotation.now())
    annotation.write_json(passport, launch)
    if result.returncode:
        raise RuntimeError('Training waiter failed; never resubmit without inspecting remote state')
    report = remote_python(r'''import json,hashlib
from pathlib import Path
root=Path(RUN_DIR);status=json.loads((root/'status.json').read_text());models={}
for task in ['A','B']:
 d=root/('model_'+task);best=json.loads((d/'best_checkpoint.json').read_text());p=d/best['path']
 models[task]={'best_checkpoint':best,'completed':json.loads((d/'completed.json').read_text()),
               'validation':json.loads((d/f"validation_epoch_{best['epoch']}.json").read_text()),
               'weights_sha256':hashlib.sha256((p/'model.safetensors').read_bytes()).hexdigest()}
print(json.dumps({'status':status,'models':models}))
'''.replace('RUN_DIR', repr(run_dir)))
    annotation.write_json(destination / 'completed_training_report.json', report)
    return launch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--retry-transport-batch', type=int)
    parser.add_argument('--train-after-annotation', action='store_true')
    args = parser.parse_args(); run = args.run.resolve()
    assert run.parent == ROOT / 'data/raw/pfo'
    sample = run / 'sample50k'; destination = sample / 'continuation_v1'
    frozen = prepare_continuation(sample, destination, args.retry_transport_batch)
    code = {}
    for name in MODEL_FILES:
        path = destination / 'source_snapshot' / name; path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, path); code[name] = annotation.sha(path)
    annotation.write_json(destination / 'training_source_sha256.json', code)
    (destination / 'continuation_runner_snapshot.py').write_bytes(Path(__file__).read_bytes())
    (destination / 'annotation_runner_snapshot.py').write_bytes(Path(annotation.__file__).read_bytes())
    status = {'status': 'running', 'phase': 'continuing_annotation', 'started_utc': annotation.now(),
              'new_requests_inputs': frozen['new_llm_inputs'], 'retry_transport_inputs': frozen['explicit_transport_retry_inputs'],
              'training_after_success_authorized': args.train_after_annotation,
              'training_minimum_accepted_coverage_each_split': .98,
              'controller_sha256': annotation.sha(Path(__file__)),
              'annotation_helper_sha256': annotation.sha(Path(annotation.__file__))}
    save = lambda: annotation.write_json(destination / 'continuation_status.json', status)
    save()
    try:
        result = annotation.annotate(destination, frozen)
        status['phase'] = 'merging_accepted_labels'; save()
        dataset, manifest = merge_dataset(sample, destination, frozen)
        status.update(annotation_status=result['status'], accepted_labels=manifest['accepted'], missing_labels=manifest['missing'])
        if result['status'] not in {'completed_all_valid', 'completed_with_missing_labels'}:
            status.update(status='stopped_annotation_error', phase='finished_without_training')
        elif args.train_after_annotation:
            assert all(s['coverage'] >= .98 for s in manifest['support'].values()), 'Coverage gate not met'
            status['phase'] = 'deploying_and_training_windows'; save()
            launch = launch_training(destination, dataset, code)
            status.update(status='completed', phase='training_completed', windows_run_dir=launch['run_dir'])
        else:
            status.update(status='completed', phase='annotation_completed_no_training')
    except KeyboardInterrupt:
        status['status'] = 'interrupted_no_retry'
    except Exception as error:
        status.update(status='stopped_error_inspect_before_retry', error_type=type(error).__name__)
    finally:
        status['finished_utc'] = annotation.now(); save()
    print(json.dumps(status, ensure_ascii=False), flush=True)
    return 0 if status['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
