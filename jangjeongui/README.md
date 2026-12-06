# effGen 재현 실험 (MATH-500, BB-Easy)

## 실행

```bash
tmux new-session -d -s vllm "bash /home/user27/effGen_jangjeongui/vllm_serve_8400_super.sh"  # vLLM 서버 (GPU 0, 포트 8400)
bash run_paper.sh math500
bash run_code.sh  math500 
python run_raw.py --bench math500 --out runs/raw-math500   # 에이전트 없이 모델만
```


## 두 조건

| 항목 | team_paper (`run_paper.sh`) | team_code (`run_code.sh`) |
|---|---|---|
| 프롬프트 최적화 | medium (논문 정의 3.1) | small (effGen `create_optimizer_for_model`) |
| 라우팅·분해 | `paper_routing.py` (아래) | effGen 라우터 |
| 자식 max_iterations | 부모 × 0.5 = 5 | specialization별 (coding 8, synthesis 3, 나머지 5) |
| 도구 | MATH-500: effGen calculator + python_exec<br>BB-Easy: effGen python_repl (I.3) | 하네스 calculator, python_exec |
| 도구 재시도 | MATH-500 3회, BB-Easy 2회 (Table 50) | 없음 |
| 호출 형식 | MATH-500 auto, BB-Easy react (V.4) | auto |
| 채점 | 논문 방식 (Y.4, T.3.3) | 하네스 기본 |
| 결과 폴더 | `runs/eval_*/…-paper-alg7` | `runs/eval_*/…-code` |

공통 설정:

- 부모 max_iterations 10
- 문항당 도구 호출 한도: MATH-500 10회, BB-Easy 15회 (부모와 자식 합산)
- 생성: temperature 0.0, top_p 0.9, max_tokens 2048, seed 42, context 32768
- 요청 timeout 300초, 서버 요청 재시도 3회, 동시 실행 32

프롬프트 최적화는 시스템 프롬프트에만 적용한다. 변환 전후는 `prompt_opt.json`에 남는다.

| 등급 | max_prompt_tokens | few_shot | chain_max_depth | structured_output | 압축 목표 | 적용된 기법 |
|---|---|---|---|---|---|---|
| small | 1024 | 2 | 3 | True | 0.7 | medium의 세 가지 + structured_format |
| medium | 2048 | 3 | 5 | False | 0.8 | simplification, redundancy_removal, bullet_formatting |

## 라우팅 구현

| 단계 | 구현 | 논문 |
|---|---|---|
| 복잡도 C(q) | 5개 factor 가중합 (0.15/0.25/0.20/0.20/0.20). 키워드는 원문 그대로, 보정 없음 | App. D, Alg. 8 |
| 라우팅 | C < 7.0이면 single, C ≥ 9.0이면 hierarchical.<br>그 사이는 하위 작업 의존성으로 결정: 없으면 parallel, 선형 사슬이면 sequential, 그 외는 hybrid | Alg. 7 |
| 분해 | 전략별 프롬프트와 JSON 구조 원문. 부모와 같은 모델 | App. E.4 |
| 실행 | parallel: 병렬 실행 후 합성<br>sequential: 이전 결과를 다음 단계에 전달, 마지막 출력이 답<br>hybrid: 단계별 실행(독립 작업은 병렬), 선행 결과 전달 후 합성<br>hierarchical: worker 실행 후 manager sub-agent가 합성·검증 | Alg. 1, F.4 |
| sub-agent | 부모의 모델·도구·설정 상속. 깊이 ≤ 3, 병렬 ≤ 5, max_iterations는 부모 × 0.5 | Alg. 11, Table 23 |
| 생성 설정 | 모든 요청에 temperature 0.0, top_p 0.9, top_k 50, repetition_penalty 1.0, seed 42, 2048 tokens 강제 | Y.3 |

생성 설정은 모델 어댑터에서 덮어쓰므로, effGen이 재시도할 때 temperature를 올려도 이 값이 유지된다.

논문이 정하지 않았거나 서로 어긋나는 부분은 아래처럼 정했다.

- τ_H: 본문과 Fig. 6/7은 8.5, Algorithm 7은 9.0이다. 9.0을 쓴다.
- 의존성 파악: 방법이 적혀 있지 않다. hybrid 프롬프트(`depends_on` 포함)로 먼저 분해해 의존성을 보고, 정해진 전략의 프롬프트로 다시 분해한다.
- 분해 응답을 JSON으로 읽지 못하면 single로 실행한다.
- 키워드 매칭: domain은 부분 문자열(Table 14), tool과 reasoning은 단어 단위(Eq. 17, Alg. 8)다.
- Table 71의 stop sequence `"\n\nFinal Answer:"`는 최종 답을 잘라서 적용하지 않는다.

## 결과 폴더의 파일

| 파일 | 내용 |
|---|---|
| `condition.json`, `manifest.json` | 실행 조건, 모델·생성 설정·문제 파일 |
| `records.jsonl`, `summary.json` | 문항별 답안과 채점, 정확도와 종료 사유 |
| `prompt_opt.json` | 변환 전후 시스템 프롬프트, 토큰 수, 기법 |
| `routing.jsonl` | 문항별 C(q)와 factor별 점수, 라우팅 결정. paper는 분해 결과와 자식 결정(`depth` > 0)도 남긴다 |
| `tool_budget.jsonl` | 문항별 도구 실행, 거절, 재시도 횟수 |
| `subagents.jsonl` | (paper) sub-agent별 system prompt, 입력(전달받은 선행 결과 포함), 출력 |
| `model_calls.jsonl` | (paper) 모든 모델 호출의 실제 요청과 출력 |
| `paper_scored.jsonl`, `paper_score_summary.json` | (BB-Easy) 논문 채점과 하네스 채점 비교 |

## 도구 한도와 재시도 (`run_harness.py`의 `install_per_question_tools`)

- 문항마다 도구를 새로 만든다. 그래서 호출 한도(`ToolBudget`), 재시도, REPL 세션이 문항별로 따로 간다. 자식 에이전트는 부모의 도구를 함께 쓴다.
- 한도를 넘은 호출은 실행하지 않고 "답을 내라"는 문구를 돌려준다.
- 재시도는 1초, 2초, 4초 쉬고 다시 부른다. 시도할 때마다 한도에서 차감한다.
  - 실패 판정: 하네스 도구는 결과가 `Error`로 시작할 때, python_repl은 `success: False`일 때.
- 주의할 점:
  - 코드 오류는 재시도해도 대개 같은 오류가 나서 한도만 쓴다.
  - python_repl은 세션이 유지되므로, 오류 전에 실행된 부분이 재시도 때 한 번 더 실행될 수 있다.
- python_repl은 제한 모드(허용 import만)로 돌고, 호출당 30초 제한이 있다.
  - effGen 원본에서 바꾼 곳은 이것 하나다: `effgen/tools/builtin/_repl_worker.py`에 허용 모듈을 미리 import하는 `_preload_allowed_modules()`를 추가했다.

## 채점기

| | 답 영역 (앞에서 못 찾으면 다음) | 판정 |
|---|---|---|
| BB-Easy (T.3.3) | `\boxed{}` → Final Answer 뒤 → 마지막 줄 | 마지막 숫자를 소수 둘째 자리로 반올림, 오차 0.01 미만이면 정답. 음수와 과학적 표기법 허용. sorting은 정수 목록 전체 일치 |
| MATH-500 (Y.4) | `\boxed{}` → Final Answer → 마지막 줄 | LaTeX 정규화 후 문자열 비교, 다르면 sympy로 동치 비교 |

예전 결과 폴더를 다시 채점하려면 `python bb_easy_paper_scorer.py <결과 폴더>`를 실행한다.