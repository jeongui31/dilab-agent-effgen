"""Run the EffGen 1.3_mod benchmark condition against an OpenAI-compatible server."""

import argparse
from concurrent.futures import CancelledError
from contextlib import contextmanager
from dataclasses import replace
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import urlsplit

from method import solve


REVISION = 'a98f74f8daeb73b0bd54c2fd7dd4b10506e63ca9'
BENCHMARKS = ('math500', 'bb_easy', 'simpleqa', 'longmemeval', 'arc_c')
HERE = Path(__file__).resolve().parent


class DeadlineExceeded(TimeoutError):
    pass


class AgentExecutionError(RuntimeError):
    pass


class Budget:
    def __init__(self, settings):
        self.end = time.monotonic() + settings['task_timeout_s']
        self.max_calls = settings['tool_calls']
        self.retries = settings['tool_retries']
        self.calls = 0
        self.lock = threading.Lock()
        self.tool_locks = {}

    def remaining(self):
        time_left = self.end - time.monotonic()
        if time_left <= 0:
            raise DeadlineExceeded('task deadline exceeded')
        return time_left

    def wrap(self, spec):
        tool_lock = self.tool_locks.setdefault(spec.name, threading.Lock())

        def call(**args):
            if not tool_lock.acquire(timeout=self.remaining()):
                raise DeadlineExceeded('task deadline exceeded')
            try:
                from tools_runtime import call_with_timeout

                for attempt in range(self.retries + 1):
                    remaining = self.remaining()
                    with self.lock:
                        if self.calls >= self.max_calls:
                            return 'Error: tool budget exhausted'
                        self.calls += 1
                    result = call_with_timeout(spec, args, remaining)
                    self.remaining()
                    if not retryable_tool_error(result) or attempt == self.retries:
                        return result
                    delay = min(4, 2 ** attempt)
                    if self.remaining() <= delay:
                        return result
                    time.sleep(delay)
            finally:
                tool_lock.release()
        return replace(spec, func=call)


def retryable_tool_error(result):
    text = result.lstrip().casefold()
    if text.startswith(('traceback (', 'error: traceback', 'error: no code',
                        'error: empty ', 'error: code input limit', 'error: code output limit',
                        'error: search query input limit')):
        return False
    return text.startswith(('error:', '[error]', 'tool execution failed:'))


def load_settings(path):
    with path.open(encoding='utf-8') as stream:
        config = json.load(stream)
    if config['condition'] != '1.3_mod' or config['upstream']['commit'] != REVISION:
        raise ValueError('Expected the pinned EffGen 1.3_mod condition')
    if set(config['benchmarks']) != set(BENCHMARKS):
        raise ValueError('The profile must cover the five declared benchmarks')
    generation = config['generation']
    routing = config['routing']
    optimization = config['optimization']
    if (not 0 <= generation['temperature'] <= 2 or not 0 < generation['top_p'] <= 1
            or routing['strategy'] != 'paper'
            or not 0 <= routing['complexity_threshold'] <= routing['hierarchical_threshold'] <= 10
            or not 0 < optimization['target_compression_ratio'] <= 1
            or optimization['max_prompt_tokens'] > optimization['max_context_tokens']):
        raise ValueError('Invalid generation, routing or optimization settings')
    for profile in config['benchmarks'].values():
        if type(profile['sample']['count']) is not int or profile['sample']['count'] < 1:
            raise ValueError('Expected a positive sample count per benchmark')
    return config


def check_checkout(path):
    if path is None:
        raise ValueError('Pass --effgen-repo with a Git checkout of public EffGen v1.3.0')
    root = path.resolve(strict=True)
    git = ['git', '-C', str(root)]
    observed = subprocess.run([*git, 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True)
    if observed.stdout.strip() != REVISION:
        raise ValueError(f'Check out EffGen commit {REVISION}')
    protected = ('effgen', 'tests', 'pyproject.toml', 'setup.py')
    state = subprocess.run([*git, 'status', '--porcelain', '--untracked-files=all', '--', *protected],
                           capture_output=True, text=True, check=True)
    if state.stdout:
        raise ValueError('Use a clean EffGen checkout for the agent and public benchmark harness')
    if not (root / 'tests/benchmarks/agentloop/harness/benchmarks').is_dir():
        raise ValueError('The public AgentLoop benchmark harness is missing')
    return root


def bind_checkout(root):
    sys.path.insert(0, str(root))
    for name in ('effgen', 'tests.benchmarks.agentloop'):
        module = importlib.import_module(name)
        if not Path(module.__file__).resolve().is_relative_to(root):
            raise ValueError(f'{name} was imported from another installation')


@contextmanager
def runtime_state():
    with tempfile.TemporaryDirectory(prefix='effgen-run-') as directory:
        path = Path(directory)
        values = {'EFFGEN_HOME': directory, 'EFFGEN_COST_DB': str(path / 'costs.sqlite'),
                  'EFFGEN_SESSIONS_DIR': str(path / 'sessions'), 'EFFGEN_CAPABILITY_CACHE': 'off'}
        previous = {key: os.environ.get(key) for key in values}
        os.environ.update(values)
        try:
            yield
        finally:
            for key, old_value in previous.items():
                if old_value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = old_value


def validate_endpoint(endpoint):
    if not endpoint:
        raise ValueError('Set EFFGEN_BASE_URL to an OpenAI-compatible /v1 endpoint')
    value = urlsplit(endpoint)
    if (value.scheme not in ('http', 'https') or not value.hostname
            or value.username or value.password or value.query or value.fragment
            or not value.path.rstrip('/').endswith('/v1')):
        raise ValueError('The model endpoint must be an HTTP(S) /v1 URL without credentials')
    return endpoint.rstrip('/')


def transport_for(config, budget, client, *, endpoint, thinking_control, observed, lock):
    import httpx

    base = httpx.URL(endpoint)
    origin = (base.scheme, base.host, base.port)
    prefix = base.path.rstrip("/") + "/"

    class WireTransport(httpx.BaseTransport):
        def handle_request(self, request):
            url = request.url
            if (url.scheme, url.host, url.port) != origin or not url.path.startswith(prefix):
                raise ValueError("The request is outside the configured model API")
            remaining = min(budget.remaining(), config['request_timeout_s'])
            existing = request.extensions.get('timeout', {})
            request.extensions['timeout'] = {
                key: min(remaining, existing[key]) if existing.get(key) is not None else remaining
                for key in ('connect', 'read', 'write', 'pool')
            }
            if request.method == 'POST' and request.url.path.rstrip('/').endswith('/completions'):
                payload = json.loads(request.read())
                for key in ('temperature', 'top_p', 'top_k', 'repetition_penalty', 'stop', 'seed'):
                    payload[key] = config[key]
                cap_name = 'max_completion_tokens' if 'max_completion_tokens' in payload else 'max_tokens'
                payload[cap_name] = config['max_tokens']
                if cap_name == 'max_completion_tokens':
                    payload.pop('max_tokens', None)
                if thinking_control == 'chat-template':
                    payload['chat_template_kwargs'] = {**(payload.get('chat_template_kwargs') or {}),
                                                        'enable_thinking': False}
                body = json.dumps(payload, separators=(',', ':')).encode()
                headers = request.headers.copy()
                headers.pop('content-length', None)
                headers.pop('transfer-encoding', None)
                request = httpx.Request(request.method, request.url, content=body, headers=headers,
                                        extensions=request.extensions)
                with lock:
                    observed['requests'] += 1
            return client.handle_request(request)

        def close(self):
            client.close()

    return WireTransport()


class Experiment:
    def __init__(self, config, endpoint, model, key, thinking_control):
        import httpx
        from effgen.core.agent import Agent, AgentConfig, AgentMode
        from effgen.core.complexity_analyzer import ComplexityAnalyzer
        from effgen.models import load_model
        from effgen.prompts import ModelSize, OptimizationConfig, PromptOptimizer
        from tests.benchmarks.agentloop.agent_binding import (
            agent_config_kwargs, answer_text, build_tools, read_outcome,
        )
        from tests.benchmarks.agentloop.harness.benchmarks import load_benchmark

        self.config = config
        self.endpoint = endpoint
        self.model = model
        self.key = key
        self.thinking_control = thinking_control
        self.http = httpx
        self.Agent, self.AgentConfig, self.AgentMode = Agent, AgentConfig, AgentMode
        self.load_model, self.load_benchmark = load_model, load_benchmark
        self.agent_config_kwargs = agent_config_kwargs
        self.read_answer, self.read_outcome, self.build_tools = answer_text, read_outcome, build_tools
        self.analyze = ComplexityAnalyzer().analyze
        profile = ModelSize[config['optimization']['profile']]

        def optimize(text, max_tokens):
            options = OptimizationConfig.for_model_size(profile)
            options.max_prompt_tokens = max(1, max_tokens)
            return PromptOptimizer(options).optimize(text, preserve_format=config['optimization']['preserve_format'])
        self.optimize = optimize

    def item(self, benchmark, sample, specs, settings):
        generation = self.config['generation']
        budget = Budget(settings['budget'])
        model_calls = {'requests': 0}
        counter_lock = threading.Lock()
        specs = [budget.wrap(spec) for spec in specs]

        def call_agent(stage_name, system, user, iterations, *, allow_tools=True):
            timeout = min(budget.remaining(), generation['request_timeout_s'])
            transport = transport_for(generation, budget, self.http.HTTPTransport(trust_env=False),
                                      endpoint=self.endpoint, thinking_control=self.thinking_control,
                                      observed=model_calls, lock=counter_lock)
            with self.http.Client(transport=transport, follow_redirects=False, trust_env=False) as client:
                adapter = self.load_model(self.model, provider='openai_compatible', base_url=self.endpoint,
                                          api_key=self.key, context_length=generation['context_length'],
                                          timeout=timeout, max_retries=generation['transport_retries'], http_client=client)
                try:
                    kwargs = self.agent_config_kwargs(
                        self.AgentConfig, temperature=generation['temperature'], top_p=generation['top_p'],
                        max_tokens=generation['max_tokens'], seed=generation['seed'],
                    )
                    config = self.AgentConfig(
                        name=f'benchmark_{stage_name}', model=adapter, system_prompt=system,
                        tools=self.build_tools(specs) if allow_tools else [],
                        mode=self.AgentMode.SINGLE, enable_sub_agents=False, max_iterations=iterations,
                        capability_probe=False, **kwargs,
                    )
                    with self.Agent(config) as agent:
                        response = agent.run(user)
                    if self.read_outcome(response) == 'failed':
                        raise AgentExecutionError('EffGen reported an execution failure')
                    return self.read_answer(response)
                finally:
                    adapter.unload()

        def plan(stage_name, system, user):
            return call_agent(stage_name, system, user, 1, allow_tools=False)

        started = time.monotonic()
        row = {'benchmark': benchmark.key, 'sample_id': sample.sample_id}
        try:
            answer, details = solve(
                benchmark.system_prompt(bool(specs)), benchmark.user_prompt(sample, bool(specs)),
                sample.question, sample.context, benchmark.key, settings,
                analyze=self.analyze, optimize=self.optimize, generate=plan, stage=call_agent,
            )
            budget.remaining()
            score, _ = benchmark.score(sample, answer)
            score = float(score)
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("The benchmark returned an invalid score")
            row.update(answer=answer, score=score, correct=score == 1, error=None, method=details)
        except (KeyboardInterrupt, CancelledError):
            raise
        except Exception as error:
            error_type = type(error).__name__
            row.update(answer='', score=0.0, correct=False, error=error_type, method=None)
        row.update(model_requests=model_calls['requests'], tool_attempts=budget.calls,
                   elapsed_s=round(time.monotonic() - started, 3))
        return row


def inspect(settings, names, args):
    from public_inputs import source_description

    return {'condition': settings['condition'], 'upstream': settings['upstream'],
            'routing': settings['routing'], 'optimization': settings['optimization'],
            'generation': settings['generation'], 'thinking_control': args.thinking_control,
            'benchmarks': {name: {**settings['benchmarks'][name], 'public_input': source_description(name)}
                           for name in names}}


def evaluate(config, names, args):
    from public_inputs import build_arc_search, load_samples
    from tools_runtime import require_python_sandbox, specs_for

    if args.output is None:
        raise ValueError('Pass --output for a benchmark run')
    summary_path = args.output.with_suffix('.summary.json')
    if args.output == summary_path or args.output.exists() or summary_path.exists():
        raise ValueError('Choose a new output file')
    if not args.data_dir:
        raise ValueError('Pass --data-dir for the public benchmark cache')
    if any('python_exec' in config['benchmarks'][name]['tools'] for name in names):
        try:
            require_python_sandbox()
        except RuntimeError as error:
            raise ValueError(str(error)) from None
    endpoint = validate_endpoint(os.environ.get('EFFGEN_BASE_URL'))
    model = args.model or os.environ.get('EFFGEN_MODEL')
    if not model or not model.strip():
        raise ValueError('Pass --model or set EFFGEN_MODEL')
    worker = Experiment(config, endpoint, model, os.environ.get('EFFGEN_API_KEY') or 'EMPTY', args.thinking_control)
    inputs = {}
    for name in names:
        profile = config['benchmarks'][name]
        samples, receipt = load_samples(name, args.data_dir, profile['sample'])
        if len(samples) != profile['sample']['count']:
            raise ValueError(f'{name} did not provide the configured number of questions')
        search = build_arc_search(args.data_dir, profile['sample'], samples) if name == 'arc_c' else None
        if search is not None:
            receipt['retrieval'] = search.receipt
        benchmark = worker.load_benchmark(name)
        specs = specs_for(benchmark, profile, knowledge_search=search)
        inputs[name] = benchmark, specs, samples[:args.limit], receipt

    run_summary = inspect(config, names, args)
    run_summary['model'] = model
    run_summary['statistics'] = {}
    with args.output.open('x', encoding='utf-8') as output:
        for name, (benchmark, specs, samples, receipt) in inputs.items():
            profile = config['benchmarks'][name]
            settings = {'routing': config['routing'], 'optimization': config['optimization'],
                        'budget': profile['budget']}
            counts = {'items': 0, 'correct': 0, 'score_sum': 0.0, 'errors': 0,
                      'model_requests': 0, 'tool_attempts': 0}
            for sample in samples:
                row = worker.item(benchmark, sample, specs, settings)
                counts['items'] += 1
                counts['correct'] += row['correct']
                counts['score_sum'] += row['score']
                counts['errors'] += row['error'] is not None
                counts['model_requests'] += row['model_requests']
                counts['tool_attempts'] += row['tool_attempts']
                output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                output.flush()
            counts['accuracy'] = counts['score_sum'] / counts['items'] if counts['items'] else None
            run_summary['statistics'][name] = {'samples': receipt, **counts}
    with summary_path.open('x', encoding='utf-8') as summary:
        json.dump(run_summary, summary, ensure_ascii=False, allow_nan=False, indent=2)
        summary.write('\n')


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            'Setup: install the public EffGen v1.3.0 checkout and this folder\'s requirements.txt.\n'
            'MATH-500 and BB-Easy require Linux with bubblewrap and system Python.\n'
            'The model server must accept vLLM-compatible generation fields.\n'
            'For a live run, set EFFGEN_BASE_URL and, if needed, EFFGEN_API_KEY.\n\n'
            'Example:\n'
            '  python run_effgen.py --effgen-repo ../effGen --data-dir ./data '
            '--benchmark math500 --model MODEL --output math500.jsonl'
        ),
    )
    parser.add_argument('--config', type=Path, default=HERE / '1.3_mod.json')
    parser.add_argument('--benchmark', choices=('all', *BENCHMARKS), default='all')
    parser.add_argument('--effgen-repo', type=Path, help='Git checkout of public EffGen v1.3.0')
    parser.add_argument('--data-dir', type=Path, help='Directory for public benchmark inputs')
    parser.add_argument('--model', help='Model ID served by the selected endpoint')
    parser.add_argument('--output', type=Path, help='New JSONL output file')
    parser.add_argument('--limit', type=int, help='Maximum questions to run per selected benchmark')
    parser.add_argument('--thinking-control', choices=('model-default', 'chat-template'), default='model-default',
                        help='Use chat-template for a serving template that must explicitly disable thinking')
    parser.add_argument('--inspect', action='store_true', help='Print settings without importing EffGen or loading data')
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive')
    names = BENCHMARKS if args.benchmark == 'all' else (args.benchmark,)
    try:
        config = load_settings(args.config)
        if args.inspect:
            if args.effgen_repo is not None:
                check_checkout(args.effgen_repo)
            print(json.dumps(inspect(config, names, args), indent=2, ensure_ascii=False))
        else:
            with runtime_state():
                bind_checkout(check_checkout(args.effgen_repo))
                evaluate(config, names, args)
    except (KeyError, TypeError, ValueError, OSError, ImportError, subprocess.CalledProcessError) as error:
        if type(error) is ValueError:
            parser.error(str(error))
        if isinstance(error, ModuleNotFoundError):
            parser.exit(2, f'Missing Python dependency: {error.name}\n')
        parser.exit(2, f'Unable to start run: {type(error).__name__}\n')


if __name__ == '__main__':
    main()
