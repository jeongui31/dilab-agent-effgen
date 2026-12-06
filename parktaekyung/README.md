# effGen 실험 조건 비교 — 박태경

Qwen2.5-3B-Instruct로 MATH-500과 BB-Easy를 각 500문항씩 평가한 코드입니다. 조건은 논문 설정과 코드 설정 두 가지입니다.
effGen은 [v1.3.0 태그 (커밋 a98f74f)](https://github.com/ctrl-gaurav/effGen/tree/a98f74f8daeb73b0bd54c2fd7dd4b10506e63ca9)를 **수정 없이** 씁니다.
에이전트를 만드는 단계에만 우리 코드를 끼워 넣습니다(하네스 `live.run_cell`의 `agent_factory`).
그래서 effGen 원본은 이 폴더에 넣지 않았습니다.

> 여시형·박지원은 커밋 `37de05a`, 이관우와 박태경은 `a98f74f`(v1.3.0 태그)를 썼습니다.

## 검토할 파일

| 파일 | 설명 |
|---|---|
| [rerun/run_one.py](rerun/run_one.py) | 실행 본체. 실험 하나(벤치마크 × 조건)를 effGen 하네스로 돌립니다. 조건 이름(`--system`), 팀 합의 한도, 생성 설정, 정지 문자열이 모두 여기 있습니다. |
| [components_on.py](components_on.py) | 에이전트 구성. 프롬프트 최적화, 논문 라우팅(복잡도 점수), 메모리, 자식 에이전트 반복 한도, 문항당 도구 호출 한도와 실패 재시도를 넣습니다. |
| [rerun/make_team_samples.py](rerun/make_team_samples.py) | 팀 공유 `benchmark-datasets.zip`을 하네스 문항 형식(`data/team/*.jsonl`)으로 바꿉니다. |
| [rerun/check_team.py](rerun/check_team.py) | 모델 호출 없이 한도 설정을 확인합니다. 부모 10회, 도구 한도를 부모·자식이 함께 세는지, 재시도, 문제 원문 매핑을 봅니다. |
| [rerun/run_extra.sh](rerun/run_extra.sh) | 여러 조건을 한 번에 돌리는 스크립트입니다. |
| [rerun/compare_cap.py](rerun/compare_cap.py) | 두 실행을 문항 단위로 비교합니다(정확도, McNemar, 분할 문항 수, 도구 호출 수). |
| [rerun/rescore_t33.py](rerun/rescore_t33.py) | 저장된 답을 논문 부록 T.3.3 방식(마지막 숫자 비교)으로 다시 채점합니다. 모델 호출은 하지 않습니다. |
| [rerun/collect_records.py](rerun/collect_records.py) | 실행 기록(조건, 프롬프트 최적화 결과, 라우팅, 도구 사용)을 공유용으로 모읍니다. |
| [setup.sh](setup.sh) | 처음 한 번 실행하는 설치 스크립트입니다. effGen v1.3.0을 받고 가상환경 두 개(effGen, vLLM)를 만듭니다. |
| [requirements-effgen.txt](requirements-effgen.txt) | 실제 실행에 쓴 effGen 가상환경의 패키지 목록(`pip freeze`)입니다. |

그 밖의 파일은 같은 실험 전후에 쓴 것입니다.
- **11월 초 첫 실행:** `run_cell.py`, `run_all.sh` 등 루트의 실행 스크립트로 돌렸습니다. 설명은 [KIT_README.md](KIT_README.md)와 [RESULTS.md](RESULTS.md)에 있습니다.
- **11월 22일 이후 재실험:** [rerun/README.md](rerun/README.md)에 날짜별 조건이 기록돼 있습니다.
- **분석 스크립트:** `analyze.py`, `trajectories.py`, `rerun/deep*.py`, `rerun/why_math.py` 등입니다.
- **후속 연구:** `rf/`와 `rerun/rawtool.py`는 effGen 없이 모델과 도구만 붙여 도구 결과 활용을 보는 실험입니다.

## 조건별 설정

조건 이름은 `rerun/run_one.py --system`에 넣는 값입니다.

| 항목 | 논문 설정 (`team_paper2_stop`) | 코드 설정 (`team_code`) |
|---|---|---|
| 프롬프트 최적화 | 시스템 프롬프트만, MEDIUM (논문 정의 3.1: 3B는 MEDIUM) | 시스템 프롬프트만, SMALL (코드가 모델 이름으로 고르는 값) |
| 분할 판단 | 복잡도 점수 7점 이상이면 분할 (알고리즘 1). 점수는 부록 D 표 14–16의 키워드로 계산하고, 하네스 문장이 아닌 문제 원문에 매깁니다. | effGen v1.3.0 AUTO 라우터 그대로 (`router.py`) |
| 도구 호출 형식 | 텍스트 ReAct (알고리즘 1) | auto: 서버의 도구 호출 기능 사용 (vLLM hermes 파서) |
| 메모리 | 표 28 MEDIUM 값 | effGen 기본값 |
| MATH-500 도구 | 계산기 + 코드 실행(`python_exec`, 표 48) | 계산기 |
| 자식 에이전트 반복 한도 | 부모의 절반, 5회 (51쪽) | effGen 역할별 값 |
| 도구 실패 시 재시도 | 표 50 횟수, 1·2·4초 간격 (T.3.5) | 없음 |
| 정지 문자열 | 표 49의 두 개 (`\n\nObservation:`, `\n\nFinal Answer:`) | effGen 기본 네 개 |
| 생성 설정 | 표 49 값으로 모든 요청 고정 (temperature 0.0, top_p 0.9, max_tokens 2048, seed 42) | 두 가지로 돌림. 고정(`team_code`)과 코드 기본값(`team_code_default`: 하네스 기본값에 effGen이 단계별로 바꾸는 값 그대로) |

두 조건에 똑같이 적용한 팀 합의 사항은 아래와 같습니다.
- **부모 에이전트 반복:** 10회
- **문항당 도구 호출 한도:** MATH-500 10회, BB-Easy 15회. 부모와 자식 에이전트의 호출을 합쳐서 셉니다.
- **나머지:** 같은 모델, 같은 vLLM 서버(0.33.0), 같은 팀 데이터, 같은 하네스 채점기

추가로 돌린 조건은 두 가지입니다.
- **`team_paper3`:** 논문 설정에서 에이전트에 하네스 문장 대신 문제 원문만 넣었습니다. MATH-500만 달라집니다.
  - 이렇게 하면 "답을 `\boxed{}`에 넣어라"는 지시가 빠집니다. 그래서 boxed 사용률이 88%에서 48%로 떨어지고, 하네스 점수도 10%p 낮아집니다.
  - 답 형식을 보지 않는 T.3.3 채점으로는 45.7 대 44.8로 거의 같습니다.
- **`team_raw`:** 도구 없이 모델만 사용합니다(Raw).

## 결과 (하네스 채점, 500문항, 정확도 %)

| 조건 | MATH-500 | BB-Easy |
|---|---|---|
| 논문 보고값 Raw | 55.0 | 42.1 |
| 논문 보고값 EffGen | 59.2 | 81.7 |
| 재현 Raw | 63.4 | 45.2 |
| 논문 설정 (`team_paper2_stop`, 3회 평균) | 41.7 | 78.5 |
| 논문 설정, 문제 원문 입력 (`team_paper3`, 3회 평균) | 31.3 | – |
| 코드 설정, 생성 설정 고정 (`team_code`, 3회 평균) | 55.5 | 86.1 |
| 코드 설정, 코드 기본 생성 설정 (`team_code_default`, 3회 평균) | 52.5 | 88.5 |

- **실행 간 차이:** 같은 조건을 다시 돌려도 MATH-500은 문항의 약 25%에서 정답 여부가 바뀝니다. 그래서 3회 평균을 씁니다.
- **BB-Easy:** 논문의 향상폭이 재현됩니다.
- **MATH-500:** 재현되지 않습니다. 재현 Raw가 논문 Raw보다 이미 높습니다.

## 실행

```bash
bash setup.sh                                                        # effGen v1.3.0, .venv-effgen, .venv-vllm
.venv-effgen/bin/python rerun/make_team_samples.py ~/benchmark-datasets.zip   # data/team/*.jsonl
.venv-effgen/bin/python rerun/check_team.py                          # CHECK OK 확인
CUDA_VISIBLE_DEVICES=0 .venv-vllm/bin/vllm serve Qwen/Qwen2.5-3B-Instruct --port 8001 \
  --enable-auto-tool-choice --tool-call-parser hermes &
for r in results_team2 results_team3 results_team4; do               # 3회
  for s in team_paper2_stop team_code team_code_default; do
    for b in math500 bb_easy; do
      .venv-effgen/bin/python rerun/run_one.py --system $s --bench $b --port 8001 --results $r
    done
  done
done
.venv-effgen/bin/python rerun/rescore_t33.py                         # T.3.3 재채점
```

- **5문항만 시험:** `--n 5`를 붙입니다.
- **모델이 실제로 받은 요청 보기:** `--wire-log`를 붙이면 `wire_log.ndjson`에 남습니다.
- **SimpleQA:** `TAVILY_API_KEY` 환경변수가 필요합니다(`read -rs TAVILY_API_KEY && export TAVILY_API_KEY`). 키는 코드에 넣지 않습니다.

측정 당시 데이터와 같은지 확인할 SHA-256입니다.

| 입력 파일 | SHA-256 |
|---|---|
| data/team/math500.jsonl | `dbf0a91f456de175aca4a6d267269da3aa7432e79c352392872da3194a75f668` |
| data/team/bb_easy.jsonl | `57610b5455f6e9150dc8b25a288e5ba89718ab11d12df3367b3cad02770e035b` |

환경은 Python 3.11.16, vLLM 0.33.0입니다. GPU는 24GB 1장에 3B 모델 서버 하나를 띄웠습니다.
