# 세 시스템 비교 재실험 (2026-11-22)

Raw Model, 논문에 기술된 EffGen, 공개 코드 기반 EffGen을 같은 조건에서 비교합니다.

```bash
N=5 bash rerun/run_rerun.sh
nohup bash rerun/run_rerun.sh > run_rerun.log 2>&1 &
```

## 세 시스템

| | Raw Model | 논문 EffGen | 공개 코드 EffGen |
|---|---|---|---|
| 근거 | 논문 §4.1 "direct prompting", 하니스 `system_prompt(False)` | 논문 Algorithm 1, p.36, 표 49 | 깃 v1.3.0 하니스 그대로 |
| 도구 | 없음 | 있음 | 있음 |
| 도구 호출 | 없음 | 텍스트 ReAct | `auto` (코드 기본값) |
| 프롬프트 압축 | 없음 | 시스템 프롬프트, SMALL | 없음 |
| 분할 | 없음 | 질문의 C(q) ≥ 7이면 분할 | 없음 (SINGLE) |
| 메모리 | 없음 | 켬 | 끔 |

## 추가 조건: 논문 EffGen + 공개 코드 호출 방식 (`paper_auto`, 2026-11-23)

논문 EffGen과 공개 코드 EffGen은 도구 호출 형식(텍스트 ReAct 대 `auto`)과 시스템 프롬프트 압축이 동시에 다릅니다(분할은 0건, 메모리는 문항 간 전달 없음). 둘을 나누려고 논문 EffGen 설정에서 호출 방식만 공개 코드 기본값 `auto`로 바꾼 조건을 더 돌립니다.

| 비교 | 다른 점 |
|---|---|
| 논문 ↔ `paper_auto` | 도구 호출 형식만 |
| `paper_auto` ↔ 공개 | 시스템 프롬프트 압축만 |

```bash
bash rerun/run_extra.sh
```

`auto`는 서버 능력 시험 결과(`~/.effgen/capabilities.json`)로 방식을 정하므로, 공개 코드 EffGen과 같은 방식으로 풀립니다. 로그의 `Tool calling strategy:` 줄로 확인합니다.

## 통일한 조건

| 조건 | 값 | 근거 |
|---|---|---|
| 모델, 서버 | Qwen2.5-3B-Instruct, vLLM, GPU당 서버 1개 | |
| 생성 | temperature 0.0, top_p 0.9, top_k 50, repetition 1.0, 2,048토큰, seed 42 | 표 49, 71, 73 |
| 컨텍스트 | 32,768 | §4.1 |
| 제한 | 요청당 300초, 재시도 3회 (아래 T.3.4 확인 참고) | T.3.4, Y.5 |
| 도구 호출 한도 | MATH 10, BB-Easy 15, SimpleQA 3, LongMemEval 5, ARC-C 8 (루프는 +1턴) | 표 50 |
| 채점, 프롬프트, 도구 | 공개 하니스 | |

effGen은 재시도, 하위 에이전트, 종합 단계에서 생성 설정을 스스로 바꿉니다. 그래서 나가는 요청마다 위 값을 강제합니다. 원래 요청한 값은 각 셀의 `wire.json`에 남습니다.

## 표본

| 벤치마크 | 문항 | 방법 |
|---|---|---|
| ARC-C | 300 / 1,172 | AI2 원본 `schoolGrade` 7개 학년 비율 배정, seed 42 |
| SimpleQA | 500 / 4,326 | OpenAI 원본 `topic` 10개 비율 배정, seed 42 |
| MATH-500 | 500 | 전체 |
| BB-Easy | 240 | 공개 생성기 전체 (논문 표기는 500) |
| LongMemEval | 500 | 전체 (oracle) |

비율 배정은 최대잉여법입니다. 논문은 층 기준을 "난이도 분포"로만 적어서, 논문과 같은 문항이라는 보장은 없습니다. `../arc_c_300.py`(출처 시험 기준)는 이 표본으로 대체되었으므로 쓰지 않습니다.

## 논문 원문만으로 정해지지 않아 정한 것

1. **엔진:** 논문 EffGen도 v1.3.0 엔진입니다. 논문 기준 버전 v0.2.10은 하위 에이전트가 모델을 부르지 않는 자리표시자입니다.
2. **압축 위치:** Algorithm 1은 질문, p.36 "Recommended"는 시스템 프롬프트입니다. 구체적인 사용법이 있는 p.36을 따릅니다.
3. **크기:** 정의 3.1(`1B ≤ SMALL < 3B`)로는 3B가 MEDIUM이고, p.36의 3B 예시는 SMALL입니다. SMALL을 씁니다. 이번 다섯 시스템 프롬프트에서 MATH-500과 ARC-C를 확인하니 차이는 `Task:` 머리말과 끝 줄바꿈이었습니다.
4. **q의 범위:** 질문만 채점합니다. 이때 v1.3.0 분석기로는 다섯 벤치마크 전체에서 7 이상이 0건입니다(v0.2.10 분석기로는 ARC-C 2건). 따라서 논문 EffGen에서도 분할은 일어나지 않습니다.
5. **정지 문자열:** 표 49의 `\n\nFinal Answer:`를 그대로 보내면 최종 답이 잘리므로 effGen 기본값을 둡니다.
6. **생성 설정:** 본문 §4.1은 temperature 0.1, 부록 표 49와 71은 0.0입니다. 부록을 따릅니다.
7. **ARC-C 지식 DB:** 비공개라 논문 §4.1 설명대로 만든 `knowledge_db`를 씁니다.

## 알려진 채점·데이터 문제 (세 시스템에 똑같이 적용, 고치지 않음)

- **LongMemEval 절단:** 하니스가 대화를 뒤 12,000자만 남깁니다. 423/500이 잘리고 근거가 전부 사라진 문항이 234개입니다. `report.py`가 근거 보존 여부별 점수를 따로 냅니다.
- **LongMemEval 기권 30문항:** `_abs`는 `question_id`에 붙는데 채점기는 `question_type`에서 찾아서 기권 채점이 한 번도 적용되지 않습니다.
- **MATH 8문항:** 정답이 `\text{...}`뿐이면 정규화 후 빈 문자열이 되어 어떤 답도 오답입니다.
- **SimpleQA:** 정답이 답 안에 포함되거나 첫 숫자가 0.1 이내면 정답입니다.

## SimpleQA 검색: Tavily

Raw는 검색하지 않으므로 1단계에서 같이 돕니다. EffGen 두 시스템은 1단계가 끝난 뒤 동시에 돌고, 검색 캐시 하나를 같이 씁니다. 같은 검색어면 두 시스템이 같은 결과를 받습니다.

- **도구:** 이름, 설명, 인자, 출력 형식(`[Result i] 제목` + 본문 500자, 3건)은 하니스 `web_search`와 같고, 검색만 Tavily API로 합니다. 설정은 basic, `auto_parameters` 끔, 자동 답변 끔으로 요청당 1크레딧입니다.
- **실패 처리:** 서버 오류(5xx)나 네트워크 오류는 1, 2, 4초 간격으로 다시 시도합니다(부록 T.3.5). 요청 한도 초과(429)는 우리 쪽 할당량 문제라 최대 8번, 최대 60초까지 기다리며 다시 시도합니다.
- **그래도 검색이 안 된 문항:** 429, 5xx, 네트워크 오류로 끝내 검색 결과를 못 받은 문항은 채점하지 않습니다. 기록에서 빼고 실행을 exit 1로 끝내며, 다시 실행하면 그 문항만 다시 돕니다. 이 처리를 넣기 전 기록에 "Error: search failed (HTTP Error 429 …)"처럼 남은 문항도 다음 실행 시작 때 빠집니다. 400처럼 검색어 때문에 난 오류는 모델에 그대로 돌려주고 채점합니다. 실패 결과는 캐시에 남기지 않습니다.
- **크레딧 소진:** 키 오류나 크레딧 소진(HTTP 401·432·433)이 나거나 셀당 요청이 `TAVILY_MAX_REQUESTS`(기본 1,600)를 넘으면 검색을 멈춥니다. 그 뒤 문항은 기록에서 빼서 다음 실행 때 다시 돕니다. 실패로 채점하지 않습니다.
- **요청 간격:** 키 하나를 두 셀이 같이 쓰므로, 셀마다 검색 요청 사이를 1.5초 이상 둡니다(두 셀 합쳐 분당 80회 이하, `TAVILY_MIN_INTERVAL`로 조정). 셀당 동시 문항은 4개입니다. 2026-11-23 첫 실행에서는 간격 없이 돌아 429가 약 800번 났습니다.
- **사용량:** 셀마다 `wire.json`의 `search`에 요청 수와 오류 수가 남습니다.
- **논문과 다른 점:** 논문 본문은 "DuckDuckGo"(W.1)라고 적었지만, 코드는 ddgs를 엔진 지정 없이 불러 기본값 `auto`(여러 검색 엔진을 무작위 순서로 사용)로 검색합니다. 이전 SimpleQA 실행도 이 방식이었습니다. 숫자를 직접 비교하지 마세요.

키는 서버에서만, 셸 기록에 남지 않게 넣습니다.

```bash
read -rs TAVILY_API_KEY && export TAVILY_API_KEY
nohup bash rerun/run_rerun.sh > run_rerun.log 2>&1 &
```

검색 수단 후보 (2026-11-22 약관 확인):

| 후보 | 판단 |
|---|---|
| Brave Search API | 제외. 약관 3(b)가 결과 저장과 AI 모델 벤치마크 용도를 금지 |
| Google Custom Search API | 제외. 신규 가입 불가 |
| Serper | 제외. Google 결과를 대신 긁어 오는 방식이라 차단 우회와 성격이 같음 |
| Tavily | 후보. 월 1,000회 무료, 이후 1회 $0.008. 약관의 "내부 업무 목적", "서비스 성능 분석 공개 제한"(3.2) 때문에 논문·외부 공개 전에는 서면 확인 필요 |
| ddgs (하니스 기본, `auto`) | 논문 코드와 같은 방식이지만 지금 서버에서 차단 상태 |

메모리 주의: 문항마다 새 에이전트라 "메모리 켬"이 다음 문항으로 넘기는 정보는 없습니다(하니스 설계).

## 부록 T.3.4(표 50) 반영 확인 (2026-11-24)

- 도구 호출 한도: 표 50 값 그대로 (`MAX_TOOL_CALLS`).
- 시간 제한: 논문은 **문항당** 5분, 초과 시 오답. kit의 `TIMEOUT_S=300`은 하니스(`live.py`)를 거쳐 모델 요청 1회의 제한으로만 들어감. 실행 후 `attempt.latency_s`로 확인:
  - 20개 셀 중 300초 초과는 math500/paper 1문항(304초)뿐이고 원래 오답 → 논문 방식으로 오답 처리해도 점수 변화 없음.
  - 최대값: math500 paper 304s, paper_auto 71s, public 62s, raw 22s / bb_easy 23~51s / 나머지 ≤34s. arc_c·simpleqa raw는 `latency_s`가 0으로 기록됨(요청 1회라 300초 요청 제한이 곧 문항 제한).
  - 동시 실행이라 서버 대기 시간이 포함됨 → 실제보다 길게 잡힘.
- 재시도: 표 50은 BB-Easy·LongMemEval 2회, 나머지 3회. kit은 전부 3회. 재시도는 오류 시에만 작동하고 두 벤치마크 오류 0건이라 결과와 무관.

## 추가 조건: 공개 코드 + EffGen 구성요소 4개 모두 켬 (`public_on`, 2026-11-24)

기존 `public`은 하니스가 만드는 에이전트 그대로입니다. 하니스는 라우팅·분할(SINGLE), 메모리(끔), 압축(연결 안 됨)을 모두 끈 채로 평가합니다. `public_on`은 같은 공개 코드에서 네 구성요소를 켜고, 각 구성요소는 코드 자체의 동작을 따릅니다.

| 구성요소 | `public_on` | 근거 |
|---|---|---|
| 라우팅·분할 | `AgentMode.AUTO`, v1.3.0 라우터(`router.py` `_should_use_sub_agents`: 복잡도 + 키워드·요구사항 수) | 코드 설정값 |
| 메모리 | `enable_memory=True` | 코드 설정값 |
| 프롬프트 압축 | `PromptOptimizer` SMALL, 시스템 프롬프트에 적용 | 어떤 릴리스에도 연결돼 있지 않아 적용 위치는 논문 설정과 같게 정함 |
| 도구 호출 | `auto` (이 서버에서는 함수 호출) | 코드 기본값 |

- `paper_auto`와는 라우팅 규칙만 다릅니다(논문 τ=7 규칙 대 v1.3.0 라우터). `public`과는 구성요소 켬/끔이 다릅니다.
- 라우터의 결정은 `routing.jsonl`에 문항마다 기록합니다(관찰만, 결정은 바꾸지 않음).
- 모델 없이 분할 여부만 미리 계산한 값(같은 표본, 하니스가 보내는 프롬프트 그대로): MATH-500 389/500, BB-Easy 0/240, SimpleQA 141/500, LongMemEval 500/500, ARC-C 72/300.
- 하위 에이전트의 생성 설정은 `Wire`가 모든 요청에 강제로 맞춥니다. 하위 에이전트의 도구 호출은 문항 기록(`tool_calls`)에 남지 않습니다.

```bash
N=5 SYS=public_on bash rerun/run_extra.sh     # 점검, results_rerun_test/
SYS=public_on bash rerun/run_extra.sh         # 전체, results_rerun/
```

## 추가 조건: 논문 설정 + 프롬프트 최적화 MEDIUM (`paper_med`, 2026-11-25)

논문은 3B 모델의 등급을 두 곳에서 다르게 적었습니다. 정의 3.1(4쪽)은 3B 이상 7B 미만을 MEDIUM으로 정의하고, 부록 C.9(36쪽) 사용 예시는 Qwen2.5-3B에 SMALL을 씁니다. 기존 `paper`는 36쪽 예시를 따라 SMALL이었으므로, 정의 3.1을 따른 MEDIUM 조건을 추가합니다.

- `paper`와는 최적화 등급만 다릅니다(SMALL ↔ MEDIUM). 나머지(텍스트 ReAct, 논문 τ=7 라우팅, 메모리 켬, 시스템 프롬프트 압축)는 같습니다.
- 코드는 설정 없이 만들면 SMALL입니다(`OptimizationConfig()` 기본값). 모델 이름으로 등급을 고르는 `create_optimizer_for_model`도 '3b'를 SMALL로 분류합니다(에이전트에는 연결 안 됨). 그래서 `public_on`은 SMALL을 유지합니다.
- 두 등급의 압축 결과는 다섯 시스템 프롬프트 모두에서 다릅니다. SMALL은 "Task:" 머리말을 붙이고(`use_structured_output=True`), BB-Easy는 줄 순서와 "Instructions:" 머리말도 다릅니다. 내용 자체는 같습니다.

```bash
N=5 SYS=paper_med bash rerun/run_extra.sh     # 점검
SYS=paper_med bash rerun/run_extra.sh         # 전체
```

## 추가 조건: 논문 설정 v2 (`paper_v2`, 2026-11-26)

`paper_med`에서 논문과 다르게 돌았던 세 가지를 논문대로 고친 조건입니다. 나머지는 `paper_med`와 같습니다.

| 항목 | `paper_med` (이전) | `paper_v2` | 근거 |
|---|---|---|---|
| 단기 메모리 | 코드 기본값: 요약 기준 0.8, 최근 4개 | 요약 기준 0.85, 최근 10개, 4,096토큰, 100개 | 논문 표 28 (69쪽) MEDIUM |
| MATH-500 도구 | 계산기 | 계산기 + python_exec, 시스템 프롬프트에 python_exec 안내 한 줄 추가 | 논문 표 48 (115쪽) "Calculator, Code" |
| 자식 에이전트 반복 한도 | 코드 역할별 값 (조사 5, 코딩 8, 분석 5, 종합 3, 일반 5) | 부모 한도의 절반 (MATH 5, BB 8, SQA 2, ARC 4, LME 3) | 논문 51쪽 `As.max_iterations ← Ap.max_iterations/2` |

추가된 프롬프트 줄: `Use the python_exec tool for longer computations: write a short program and print the result.` (BB-Easy 프롬프트 문장을 본뜸)

```bash
.venv-effgen/bin/python rerun/check_v2.py     # 모델 호출 없이 설정만 확인, 마지막 줄 CHECK OK
N=5 SYS=paper_v2 bash rerun/run_extra.sh      # 점검
SYS=paper_v2 bash rerun/run_extra.sh          # 전체
```

## 추가 조건: 팀 합의 한도 (`team_paper`, `team_code`, 2026-11-26)

팀이 정한 반복·도구 한도로 돌리는 조건입니다. 데이터는 팀 공유 파일 `benchmark-datasets.zip`을 씁니다.

| 항목 | `team_paper` (논문 설정) | `team_code` (코드 설정) | 근거 |
|---|---|---|---|
| 부모 반복 한도 | 모든 과제 10 | 모든 과제 10 | 논문에 과제별 값 없음, 코드 기본값 10 |
| 도구 호출 한도 (문항당) | MATH 10, BB 10, ARC 8, LME 5, SQA 3 | 같음 | 표 50 (BB-Easy만 팀 합의로 10, 표 50은 15) |
| 자식 반복 한도 | 10의 절반 = 5 | 코드 역할별 (조사 5, 코딩 8, 분석 5, 종합 3, 일반 5) | 논문 51쪽 / 코드 기본값 |
| 나머지 | `paper_v2`와 같음 | `public_on`과 같음 | |

- 도구 호출 한도는 v1.3.0에 없어서 새로 넣었습니다(`components_on._cap_tool_calls`). 한도를 넘는 호출은 실행하지 않고, "도구 한도에 도달했으니 최종 답을 쓰라"는 결과(`[tool limit]`로 시작)를 돌려줍니다.
- 데이터: MATH-500은 기존과 같은 500문항입니다(문제·정답·순서 확인). BB-Easy는 500문항으로, 기존 240문항과는 210문항이 겹치지만 id가 달라서 기존 결과와 문항별 비교는 안 됩니다.

```bash
.venv-effgen/bin/python rerun/make_team_samples.py ~/benchmark-datasets.zip   # data/team/ 생성
.venv-effgen/bin/python rerun/check_team.py                                  # 마지막 줄 CHECK OK
for s in team_paper team_code; do N=5 BENCHES="math500 bb_easy" SYS=$s bash rerun/run_extra.sh; done   # 점검
for s in team_paper team_code; do BENCHES="math500 bb_easy" SYS=$s bash rerun/run_extra.sh; done       # 전체
```
