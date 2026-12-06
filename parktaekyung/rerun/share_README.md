# team_paper / team_code 실험 설정 (MATH-500, BB-Easy) — 박태경

## 파일

| 파일 | 내용 |
|---|---|
| `components_on.py` | 에이전트 구성. 프롬프트 최적화, 라우팅, 메모리, 자식 반복 한도, 도구 호출 한도를 하네스에 끼워 넣는다 |
| `rerun/run_one.py` | 실행 본체. 실험 하나(벤치마크 × 조건)를 effGen 공개 하네스(`live.run_cell`)로 돌린다 |
| `rerun/make_team_samples.py` | 팀 공유 `benchmark-datasets.zip`을 하네스 문항 형식으로 바꾼다 |
| `rerun/check_team.py` | 모델 호출 없이 한도 설정을 확인한다 (부모 10회, 도구 한도, 자식 절반) |
| `rerun/collect_records.py` | 아래 `run_records/`를 만든 스크립트 |
| `run_records/<bench>-<조건>/` | 실험별 실제 기록 (아래 "기록 파일" 참고) |

effGen 저장소는 고치지 않았다. 하네스의 `LiveRun.agent_factory` 훅으로 에이전트를 만들 때만 끼워 넣는다.
effGen 공개 코드 v1.3.0(https://github.com/ctrl-gaurav/effGen)을 `effGen/`에 두고 실행한다.

## 실험

| 실험 | 프롬프트 최적화 | 라우팅 | 도구 호출 형식 | 부모 max_iterations | 자식 max_iterations | 문항당 max tool calls |
|---|---|---|---|---|---|---|
| MATH-500 team_paper | system / MEDIUM | paper | react (텍스트) | 10 | 5 (부모의 절반) | 10 |
| MATH-500 team_code | system / SMALL | effgen | auto (서버 도구 호출) | 10 | effGen 코드 값 | 10 |
| BB-Easy team_paper | system / MEDIUM | paper | react (텍스트) | 10 | 5 (부모의 절반) | 10 (합의는 15) |
| BB-Easy team_code | system / SMALL | effgen | auto (서버 도구 호출) | 10 | effGen 코드 값 | 10 (합의는 15) |
| Raw (모델 혼자) | 없음 | 없음 | 도구 없음 | – | – | – |

- 공통 생성 설정 (논문 표 49): temperature 0.0, top_p 0.9, top_k 50, repetition_penalty 1.0, max_tokens 2048, seed 42.
  effGen이 재시도·자식·종합 단계에서 생성 설정을 스스로 바꾸므로, 모든 요청에서 이 값으로 덮어쓴다 (`run_one.py`의 `Wire`).
- context 32,768, timeout 300초, max_retries 3, concurrency 8. 모델 Qwen/Qwen2.5-3B-Instruct, vLLM (`--enable-auto-tool-choice --tool-call-parser hermes`).
- team_paper만 논문 설정 두 가지를 더 쓴다: 메모리를 논문 표 28 MEDIUM 값(요약 기준 0.85, 최근 메시지 10개)으로,
  MATH-500에 계산기와 함께 코드 실행 도구(`python_exec`, 논문 표 48). team_code는 effGen 기본값(0.8, 4개)과 계산기만.
- 데이터: 팀 공유 `benchmark-datasets.zip`. MATH-500 500문항, BB-Easy 500문항.
- Raw: BB-Easy는 팀 데이터로 새로 돌렸고(`team_raw`), MATH-500은 팀 파일이 기존 파일과 같은 500문항이라 기존 Raw 실행(`raw`)을 쓴다.

## 프롬프트 최적화

- 대상은 **시스템 프롬프트뿐**이다. 문제 본문은 바꾸지 않는다.
- effGen의 `PromptOptimizer(OptimizationConfig.for_model_size(ModelSize.<등급>))`로 에이전트를 만들기 전에 한 번 변환한다
  (`components_on.py`의 `_optimizer`, `make_factory`에서 `compress="sys"`).
- 등급: team_paper는 논문 정의 3.1(3B = MEDIUM)을 따라 MEDIUM, team_code는 effGen 코드 기본값 SMALL.
- 문제 본문에 적용하는 옵션(`compress="query"`, `_CompressQuery`)도 있지만 이 실험에서는 쓰지 않았다.
- 변환 전후 프롬프트와 최적화기 결과는 `run_records/<bench>-<조건>/prompt_opt.json`에 있다.

## 라우팅과 복잡도 점수

두 조건 모두 에이전트를 `AgentMode.AUTO`, `enable_sub_agents=True`로 만든다. 복잡도 점수 C(q)는 effGen
`ComplexityAnalyzer`(0~10점, 길이 0.15 · 요구사항 수 0.25 · 도메인 범위 0.20 · 도구 필요 0.20 · 추론 깊이 0.20의 가중합)로 같고,
**분할 여부를 정하는 규칙만 다르다.**

- `paper` (team_paper, `components_on.py`의 `_PaperRoute`): 논문 Algorithm 1. **C(q) ≥ 7.0이면 분할, 아니면 단일 실행.**
  - 점수와 기준은 effGen 코드 그대로 쓴다: `ComplexityAnalyzer().analyze(q)`, `should_use_sub_agents(score, threshold=7.0)`.
  - 점수를 매기는 q는 질문만이다 (LongMemEval은 대화 기록 뒤 `Question:` 다음 부분만).
  - 정한 뒤 `mode=SUB_AGENTS`(분할) 또는 `mode=SINGLE`로 실행한다. 분할 뒤 전략 선택과 분해는 effGen 코드 그대로다.
- `effgen` (team_code): effGen v1.3.0 AUTO 라우터 그대로. C(q)는 분할 판단에 쓰지 않고,
  명시적 요청 · 키워드 트리거 · 요구사항 2개 이상 중 하나면 분할한다 (`router.py`의 `_should_use_sub_agents`).
  `_log_auto_route`는 결정을 기록만 하고 바꾸지 않는다.

문항별 C(q)와 분할 여부는 `run_records/<bench>-<조건>/routing.jsonl`에 한 줄씩 있다.

## 실행 한도

- 부모 max_iterations: 10 (`run_one.py`의 `TEAM_ITERATIONS`).
- 자식 max_iterations: team_paper는 부모의 절반 10 // 2 = 5 (논문 51쪽, `_half_child_iterations`).
  team_code는 effGen 코드 값 (coding 8, synthesis 3, research/analysis/general 5).
- 문항당 max tool calls: MATH-500 10, BB-Easy 10 (`TEAM_TOOL_CALLS`). 합의한 BB-Easy 값은 15인데 10으로 돌렸다.
  한도에 걸린 문항이 없으면 15로 돌린 것과 결과가 같다 (아래 결과의 "도구 한도에 걸린 문항").
- 도구 한도는 effGen에 없어서 새로 넣었다 (`_cap_tool_calls`). 모든 도구 호출이 지나는 `Agent._execute_tool`에서 센다.
  한도를 넘은 호출은 실행하지 않고 "최종 답을 쓰라"는 문구를 돌려준다.
  **부모 에이전트의 호출만 센다.** 자식 에이전트는 별도 객체라 한도를 따로 받지 않는다.

## 결과

<!-- RESULTS -->

- 정확도는 하네스 채점기 기준이다.
- "분할 문항"은 실제 실행 기록에 작업 분해 이벤트가 있는 문항 수, "라우팅 분할 판정"은 `routing.jsonl`에서 분할로 판정한 줄 수다.
- team_code BB-Easy의 빈 출력은 모델이 도구 호출을 JSON이 아닌 파이썬 문법(`f"..."`)으로 써서 서버가 도구 호출로 읽지 못했고,
  effGen이 답에서 도구 호출 글을 지우면서 빈 답이 된 경우다.

## 기록 파일 (`run_records/<bench>-<조건>/`)

| 파일 | 내용 |
|---|---|
| `condition.json` | 프롬프트 최적화, 라우팅, 메모리, 자식 max_iterations, max tool calls |
| `manifest.json` | 모델, 생성 설정, max_steps, 문항 파일 해시, effGen revision |
| `prompt_opt.json` | 변환 전후 시스템 프롬프트, 최적화기 결과 |
| `routing.jsonl` | 문항별 복잡도 점수와 분할 판정 |
| `tool_budget.jsonl` | 문항별 실행한 도구 호출 수, 한도로 거절된 호출 수, 작업 분해 여부 |
| `summary.json` | 정확도, 빈 출력, 평균 C(q), 분할 문항, 도구 한도에 걸린 문항 |

문항별 답안(`records.jsonl`)은 넣지 않았다.

## 실행

```bash
# effGen/ 에 공개 코드 v1.3.0, .venv-effgen 에 effGen 의존성
.venv-effgen/bin/python rerun/make_team_samples.py ~/benchmark-datasets.zip   # data/team/*.jsonl
.venv-effgen/bin/python rerun/check_team.py                                    # CHECK OK 확인
CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen2.5-3B-Instruct --port 8001 \
  --enable-auto-tool-choice --tool-call-parser hermes &
for s in team_paper team_code; do for b in math500 bb_easy; do
  .venv-effgen/bin/python rerun/run_one.py --system $s --bench $b --port 8001
done; done
.venv-effgen/bin/python rerun/run_one.py --system team_raw --bench bb_easy --port 8001
.venv-effgen/bin/python rerun/collect_records.py --out run_records
```
