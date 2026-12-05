"""Run the unmodified EffGen AgentLoop baseline on the five comparison sets."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from public_inputs import UPSTREAM_REVISION, build_arc_search, load_samples, source_description
from tools_runtime import isolated_python, require_python_sandbox


ROOT = Path(__file__).resolve().parent
BENCHMARKS = ('math500', 'bb_easy', 'simpleqa', 'longmemeval', 'arc_c')
ENDPOINT_ENV = ('EFFGEN_BASE_URL', 'OPENAI_BASE_URL', 'OPENAI_API_BASE')


def read_json(path):
    with path.open(encoding='utf-8') as stream:
        return json.load(stream)


def load_profile(path):
    profile = read_json(path)
    if profile['condition'] != '1.3_code' or profile['upstream_commit'] != UPSTREAM_REVISION:
        raise ValueError('Use the public EffGen v1.3.0 code profile.')
    if set(profile['benchmarks']) != set(BENCHMARKS):
        raise ValueError('The profile must list the five comparison benchmarks.')
    if profile['agent'] != {'mode': 'SINGLE', 'prompt_optimization': 'off', 'custom_routing': 'off'}:
        raise ValueError('The code profile uses the default Agent without optional enhancements.')
    sample_file = profile['sample_profile']
    if Path(sample_file).name != sample_file:
        raise ValueError('The sample profile must be a filename beside the code profile.')
    paper = read_json(path.with_name(sample_file))
    if paper['upstream']['commit'] != profile['upstream_commit']:
        raise ValueError('The comparison profiles must use the same EffGen revision.')
    samples = {name: paper['benchmarks'][name]['sample'] for name in BENCHMARKS}
    return profile, samples


def verify_checkout(path):
    checkout = path.resolve(strict=True)
    git = ('git', '-C', str(checkout))
    commit = subprocess.check_output((*git, 'rev-parse', 'HEAD'), text=True).strip()
    if commit != UPSTREAM_REVISION:
        raise ValueError(f'Check out public EffGen commit {UPSTREAM_REVISION}.')
    tracked = ('effgen', 'tests', 'pyproject.toml', 'setup.py')
    if subprocess.check_output(
        (*git, 'status', '--porcelain', '--untracked-files=all', '--', *tracked), text=True
    ):
        raise ValueError('Use a clean checkout of the upstream AgentLoop code.')
    if not (checkout / 'tests/benchmarks/agentloop/live.py').is_file():
        raise ValueError('Could not find the upstream AgentLoop harness.')
    return checkout


def load_upstream(checkout, profile):
    sys.path.insert(0, str(checkout))
    import effgen
    from effgen.core.agent import AgentConfig, AgentMode
    from tests.benchmarks.agentloop import live

    for module in (effgen, live):
        if not Path(module.__file__).resolve().is_relative_to(checkout):
            raise ValueError('The imported EffGen and AgentLoop must come from the verified checkout.')
    fields = live.LiveRun.__dataclass_fields__
    if any(fields[name].default != value for name, value in profile['official_defaults'].items()):
        raise ValueError('The profile does not match the upstream AgentLoop defaults.')
    if AgentConfig.__dataclass_fields__['mode'].default != AgentMode.SINGLE:
        raise ValueError('The upstream Agent does not have the expected default mode.')
    if any(list(live.find_spec(name).tools) != profile['benchmarks'][name] for name in BENCHMARKS):
        raise ValueError('The profile does not match the upstream benchmark tool sets.')
    return live


def model_endpoint(value):
    if not value:
        raise ValueError('Set EFFGEN_BASE_URL to the model server API.')
    address = urlsplit(value)
    if (address.scheme not in ('http', 'https') or not address.hostname
            or address.username or address.password or address.query or address.fragment
            or not address.path.rstrip('/').endswith('/v1')):
        raise ValueError('Use an HTTP(S) /v1 model endpoint with credentials supplied separately.')
    return value.rstrip('/')


@contextmanager
def benchmark_environment(state_dir):
    settings = {
        'EFFGEN_HOME': str(state_dir),
        'EFFGEN_COST_DB': str(state_dir / 'costs.sqlite'),
        'EFFGEN_SESSIONS_DIR': str(state_dir / 'sessions'),
        'EFFGEN_CAPABILITY_CACHE': 'off',
    }
    previous = {key: os.environ.pop(key, None) for key in (*ENDPOINT_ENV, *settings)}
    os.environ.update(settings)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def model_probe(key):
    def probe(base_url, model, timeout_s=10):
        import httpx

        headers = {'Authorization': f'Bearer {key}'} if key else {}
        try:
            with httpx.Client(timeout=timeout_s, trust_env=False, follow_redirects=False) as client:
                response = client.get(f'{base_url}/models', headers=headers)
                response.raise_for_status()
                body = response.json()
            served = [item['id'] for item in body['data'] if isinstance(item.get('id'), str)]
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as error:
            raise ValueError(f'Model-list preflight failed ({type(error).__name__}).') from None
        if model not in served:
            raise ValueError('The selected model is not listed by the endpoint.')
        return served
    return probe


@contextmanager
def benchmark_tools(live, names, key, knowledge_search):
    registry = live.TOOLS
    probe = live.probe_endpoint
    tools = dict(registry)
    if 'python_exec' in names:
        tools['python_exec'] = replace(tools['python_exec'], func=isolated_python)
    if 'knowledge_search' in names:
        if knowledge_search is None:
            raise ValueError('ARC-C requires the shared public search index.')
        tools['knowledge_search'] = replace(tools['knowledge_search'], func=knowledge_search)
    try:
        live.TOOLS = tools
        live.probe_endpoint = model_probe(key)
        yield
    finally:
        live.TOOLS = registry
        live.probe_endpoint = probe


def inspect(profile, samples, names):
    return {
        'condition': profile['condition'],
        'upstream_commit': profile['upstream_commit'],
        'agent': profile['agent'],
        'official_defaults': profile['official_defaults'],
        'accuracy': {'summary.json': 'percent', 'comparison.json': 'fraction'},
        'tool_adapters': profile['tool_adapters'],
        'benchmarks': {
            name: {'sample': samples[name], 'tools': profile['benchmarks'][name],
                   'public_input': source_description(name)}
            for name in names
        },
    }


def write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')


def run(args, profile, samples, names):
    if args.effgen_repo is None or args.data_dir is None or args.output_dir is None:
        raise ValueError('Pass --effgen-repo, --data-dir and a new --output-dir for a live run.')
    if args.output_dir.exists():
        raise ValueError('Choose a new output directory for this run.')
    checkout = verify_checkout(args.effgen_repo)
    endpoint = model_endpoint(os.environ.get('EFFGEN_BASE_URL'))
    key = os.environ.get('EFFGEN_API_KEY', '')
    model = args.model or os.environ.get('EFFGEN_MODEL')
    if not model or not model.strip():
        raise ValueError('Pass --model or set EFFGEN_MODEL.')
    if any('python_exec' in profile['benchmarks'][name] for name in names):
        try:
            require_python_sandbox()
        except RuntimeError as error:
            raise ValueError(str(error)) from None

    report = inspect(profile, samples, names)
    report['statistics'] = {}
    with TemporaryDirectory(prefix='effgen-code-') as temporary:
        scratch = Path(temporary)
        with benchmark_environment(scratch):
            live = load_upstream(checkout, profile)
            inputs = {}
            for name in names:
                cohort, receipt = load_samples(name, args.data_dir, samples[name])
                knowledge = None
                if 'knowledge_search' in profile['benchmarks'][name]:
                    knowledge = build_arc_search(args.data_dir, samples[name], cohort)
                    receipt['retrieval'] = knowledge.receipt
                sample_path = scratch / f'{name}.jsonl'
                with sample_path.open('x', encoding='utf-8') as stream:
                    for item in cohort:
                        stream.write(json.dumps(item.to_dict(), ensure_ascii=False) + '\n')
                inputs[name] = sample_path, receipt, knowledge

            args.output_dir.mkdir(parents=True, mode=0o700)
            for name, (sample_path, receipt, knowledge) in inputs.items():
                plan = live.LiveRun(bench=name, model=model, base_url=endpoint,
                                    out_dir=args.output_dir / name, api_key=key or 'EMPTY',
                                    samples_path=sample_path, n=args.limit,
                                    label=profile['condition'], resume=False)
                with benchmark_tools(live, profile['benchmarks'][name], key, knowledge):
                    outcome = live.run_cell(plan)
                scores = [record['score'] for record in outcome.records]
                attempts = [record['attempt'] for record in outcome.records]
                errors = sum(bool(attempt.get('error')) or attempt.get('outcome') == 'failed'
                             for attempt in attempts)
                report['statistics'][name] = {
                    'sample': receipt, 'scored': len(scores), 'state': outcome.summary['state'],
                    'errors': errors,
                    'accuracy': sum(scores) / len(scores) if scores else None,
                }
    write_json(args.output_dir / 'comparison.json', report)
    return all(row['state'] == 'done' for row in report['statistics'].values())


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog='Set EFFGEN_BASE_URL and EFFGEN_API_KEY for live execution. '
               'Keep generated run directories local; the upstream harness writes its own raw records.',
    )
    parser.add_argument('--config', type=Path, default=ROOT / '1.3_code.json')
    parser.add_argument('--benchmark', choices=('all', *BENCHMARKS), default='all')
    parser.add_argument('--effgen-repo', type=Path, help='Git checkout of public EffGen v1.3.0')
    parser.add_argument('--data-dir', type=Path, help='Public benchmark cache, shared with 1.3_mod')
    parser.add_argument('--model', help='Model ID served by the endpoint')
    parser.add_argument('--output-dir', type=Path, help='New local result directory')
    parser.add_argument('--limit', type=int, help='Evaluate at most this many items per benchmark')
    parser.add_argument('--inspect', action='store_true', help='Show settings without loading data or calling a model')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    names = BENCHMARKS if args.benchmark == 'all' else (args.benchmark,)
    try:
        profile, samples = load_profile(args.config)
        if args.inspect:
            if args.effgen_repo is not None:
                load_upstream(verify_checkout(args.effgen_repo), profile)
            print(json.dumps(inspect(profile, samples, names), ensure_ascii=False, indent=2))
        elif not run(args, profile, samples, names):
            parser.exit(1, 'An upstream benchmark cell did not complete. See comparison.json.\n')
    except ValueError as error:
        parser.error(str(error))
    except ModuleNotFoundError as error:
        parser.exit(2, f'Missing Python dependency: {error.name}\n')
    except (OSError, TypeError, KeyError, ImportError, subprocess.CalledProcessError) as error:
        parser.exit(2, f'Unable to start the benchmark ({type(error).__name__}).\n')


if __name__ == '__main__':
    main()
