# EffGen 3B 실행 키트

Qwen2.5-3B-Instruct로 EffGen 5개 벤치마크를 돌리는 키트입니다. 대상은 MATH-500, BB-Easy, SimpleQA, LongMemEval, ARC-C이고, 서버의 24GB GPU 4장(RTX 3090 또는 A5000)에서 돌립니다.
실행과 채점은 effGen 깃 저장소(태그 v1.3.0)의 공개 하니스 `tests/benchmarks/agentloop`를 그대로 씁니다.

## 무엇을 어디서 가져왔나

| 부분 | 출처 | 비고 |
|---|---|---|
| 에이전트 (EffGen) | 깃 `effgen/` (v1.3.0) | `pip install -e`로 설치 |
| 실행기 | 깃 `tests/benchmarks/agentloop/live.py` → `run_cell` | 하니스 README의 Live 예시 그대로 |
| 프롬프트·채점기·도구 4종 | 깃 `tests/benchmarks/agentloop/harness/` | 하니스 원본에서 바이트 단위로 복사된 파일 |
| 문항: MATH-500, BB-Easy, SimpleQA, ARC-C | 깃 `fixtures/samples/*.jsonl` | 200 / 240 / 50 / 200문항 (저자 실행 기록에서 뽑은 것, `SOURCE.md`) |
| 문항: MATH-500, ARC-C 전체 (`FULL=1`) | 깃 하니스 로더 `Math500().load()`, `ARCChallenge().load()` | 500 / 1,172문항. 앞 200문항은 fixture와 ID가 같아 이어서 실행됨 |
| 문항: LongMemEval | LongMemEval 저자 배포본 `longmemeval_oracle.json` (Hugging Face) | 깃에 없음. 하니스 로더가 이 파일명으로 읽음 → 500문항 |
| 결과 집계 | 깃 `tests/benchmarks/agentloop/records.py` → `RecordTree` | 모든 기록을 다시 채점해 검증하고, 끝나지 않은 실행은 거부 |
| 모델 서버 | effGen 문서 `docs/models/openai-compatible.md`의 `vllm serve` + 도구 호출 옵션 `--enable-auto-tool-choice --tool-call-parser hermes` | GPU 1장에 서버 1개. 옵션이 없으면 effGen의 도구 호출이 전부 HTTP 400으로 거부됨 |
| **ARC-C 지식 DB** (`knowledge_search` 도구) | **직접 작성** `knowledge_db/build_knowledge_db.py` | 아래 참고 |

### 직접 쓴 것

- **`knowledge_db/build_knowledge_db.py`**: 공개되지 않은 부분을 대신하는 파일입니다.
  - 하니스는 `data/knowledge_db/build_knowledge_db.py`를 불러 `KnowledgeSearchTool`을 쓰는데, 이 파일은 어디에도 공개되어 있지 않습니다.
  - 확인한 곳: effGen 깃 전체 이력, pip 배포본, 저자의 다른 공개 저장소(BeyondBench, ragX, toolform, civil-bench), 논문 본문과 부록, 웹 검색.
  - 그래서 논문 §4.1 "Retrieval Benchmark Construction"의 설명대로 만들었습니다.
    - ARC와 CSQA의 train/validation QA 쌍으로 만든 15K+ 코퍼스입니다.
    - 테스트 문항은 제외하고, 질의와 토큰이 90% 넘게 겹치는 항목도 걸러냅니다.
    - 불용어를 제거한 BM25로 2~3개 항목을 검색합니다.
  - 논문에 없는 세부사항은 직접 정했고, 파일 맨 위에 적어 두었습니다.
    - CSQA validation은 평가셋이라 코퍼스에서 뺐습니다.
    - 항목 형식은 "질문 + 정답 보기"입니다.
    - BM25 파라미터는 k1=1.5, b=0.75입니다.
  - **ARC-C 수치는 이 대체 DB에 영향을 받으니, 결과를 공유할 때 같이 적어 주세요.**
- **`make_simpleqa500.py`**: SimpleQA 500문항 파일을 만듭니다(선택 실행).
  - 깃 로더는 smolagents 묶음 50문항만 읽습니다. 논문 부록 T.3.2는 "4,326개 중 500개, 층화 추출, seed 42"라고만 쓰고 기준과 코드를 공개하지 않았습니다.
  - 그래서 OpenAI가 공개한 원본 4,326문항에서 seed 42 단순 무작위로 500개를 뽑습니다. **논문과 같은 500문항은 아닙니다.**
  - 채점기, 프롬프트, 웹 검색 도구는 하니스 그대로입니다.
- **`components_on.py`**: EffGen 구성요소를 켠 에이전트를 만듭니다(선택 실행, `run_arms.sh`).
  - 공개 하니스는 4개 구성요소를 모두 끈 채 돕니다. 이 파일은 하니스의 연결 지점(`LiveRun.agent_factory`)으로 에이전트만 바꿔 끼우고, 깃 코드는 수정하지 않습니다.
  - 스위치로 켜는 것(effGen 설정): `mode=AUTO`(라우팅·분해), `enable_memory=True`. v1.3.0 라우터는 논문의 τ=7 규칙이 아니라 키워드와 요구사항 수로 분해 여부를 정합니다.
  - 직접 연결한 것: 프롬프트 압축기(`PromptOptimizer`, `ModelSize.SMALL`, 논문 p.36 예시와 같음). 적용 위치는 논문에 두 가지가 있어서 둘 다 실행합니다.
    - `sys`: 시스템 프롬프트 압축(p.36)
    - `query`: 질문 압축(Algorithm 1). 압축기가 1,024토큰에서 앞부분만 남기므로 LongMemEval은 질문이 잘립니다.
  - 도구 호출 방식도 두 가지(`react` 텍스트 ReAct, `native` vLLM hermes)로 나눠 실행합니다.
- **`drop_failed_searches.py`, `retry_search.sh`**: SimpleQA 검색 실패 재시도.
  - 하니스의 `web_search`는 API 키 없는 `ddgs`라서 요청이 자주 거부됩니다(2026-11-13 기준, 맥과 서버 모두 DuckDuckGo 엔진 0/4).
  - 하니스는 실패한 검색 결과도 캐시에 저장해 같은 검색어에 계속 돌려줍니다.
  - 그래서 검색이 실패한 문항을 기록에서 빼고 캐시의 실패 결과를 지운 뒤 다시 돌리는 것을 반복합니다(기본 3회, 동시 요청 2개).
  - 끝까지 실패한 문항 수는 마지막 줄에 나오며, 결과와 함께 보고합니다.
- **`run_cell.py`, `report.py`, `setup.sh`, `run_all.sh`, `run_arms.sh`, `run_paper_route.sh`**: 위 코드를 호출하는 연결 코드뿐입니다.

## pip(`pip install effgen`)와의 관계

- pip 패키지는 같은 버전 깃 태그의 `effgen/` 라이브러리와 코드가 같습니다.
- 다만 이 하니스는 `tests/` 아래에 있어서 **pip에는 들어 있지 않습니다**. 그래서 깃 클론이 필요합니다.
- pip에 들어 있는 `effgen bench` 명령은 사용자가 YAML로 직접 정의한 과제를 돌리는 범용 도구입니다. 논문 벤치마크의 프롬프트, 채점기, 도구와는 연결되어 있지 않습니다.

## 실행 (서버에서)

```bash
bash setup.sh
```

1. `setup.sh`가 하는 일:
   - effGen v1.3.0 클론
   - 가상환경 두 개 생성(`.venv-effgen`, `.venv-vllm`)
   - LongMemEval 파일 다운로드
   - 지식 DB 생성
   - 하니스 자체 오프라인 테스트 실행
2. 먼저 벤치마크당 5문항만 돌려서 전체 흐름이 끝까지 도는지 확인합니다.
   ```bash
   N=5 bash run_all.sh
   ```
3. 전체를 실행합니다. `FULL=1`을 붙이면 MATH-500과 ARC-C를 데이터셋 전체(500, 1,172문항)로 돌립니다.
   ```bash
   FULL=1 bash run_all.sh
   ```
4. (선택) SimpleQA 500문항. 결과는 `results_simpleqa500/`에 따로 저장됩니다.
   ```bash
   .venv-effgen/bin/python make_simpleqa500.py
   .venv-effgen/bin/python run_cell.py --bench simpleqa --port 8003 --samples data/samples/simpleqa_500.jsonl --results results_simpleqa500
   .venv-effgen/bin/python report.py --results results_simpleqa500
   ```
5. (선택) 구성요소를 켠 4개 실행. 서버가 떠 있어야 하고, `FULL=1` 실행과 같은 문항 수로 돕니다. GPU 4장에 하나씩 동시에 돌립니다.
   ```bash
   N=5 bash run_arms.sh
   bash run_arms.sh
   ```
   | 실행 이름 | 압축 위치 | 도구 호출 |
   |---|---|---|
   | `on_sys_react` | 시스템 프롬프트 | 텍스트 ReAct |
   | `on_sys_native` | 시스템 프롬프트 | 네이티브 |
   | `on_q_react` | 질문 | 텍스트 ReAct |
   | `on_q_native` | 질문 | 네이티브 |
6. (선택) 논문의 라우팅 규칙으로 실행. Algorithm 1처럼 C(q) ≥ 7이면 분해(`SUB_AGENTS`), 아니면 단일(`SINGLE`)로 보냅니다. 점수 계산기와 기준(7.0)은 effGen의 `ComplexityAnalyzer`와 `should_use_sub_agents` 그대로입니다. 압축은 시스템 프롬프트, 메모리는 켭니다.
   ```bash
   N=5 bash run_paper_route.sh
   bash run_paper_route.sh
   ```
   | 실행 이름 | C(q) 계산 대상 | 도구 호출 | 벤치마크 |
   |---|---|---|---|
   | `paper_q_react` | 질문만 (LongMemEval은 대화 기록 제외) | 텍스트 ReAct | 5개 |
   | `paper_q_native` | 질문만 | 네이티브 | 5개 |
   | `paper_full_react` | 프롬프트 전체 | 텍스트 ReAct | LongMemEval |
   | `paper_full_native` | 프롬프트 전체 | 네이티브 | LongMemEval |

   문항마다 점수와 분해 여부가 `results/.../<벤치마크>/<실행>/routing.jsonl`에 남습니다.
7. 서버를 정리합니다.
   ```bash
   pkill -f 'vllm serve'
   ```

`run_all.sh`의 GPU 배치입니다. 기본은 0~3번 GPU이고, 다른 번호를 쓸 때는 `GPUS="4 5 6 7" bash run_all.sh`처럼 4개를 지정합니다.

| GPUS 순서 | 포트 | 벤치마크 |
|---|---|---|
| 1번째 | 8001 | MATH-500 |
| 2번째 | 8002 | BB-Easy |
| 3번째 | 8003 | SimpleQA → ARC-C |
| 4번째 | 8004 | LongMemEval |

벤치마크 하나만 다시 돌릴 때는 아래처럼 실행합니다. 이미 끝난 문항은 건너뛰고 이어서 돕니다.

```bash
.venv-effgen/bin/python run_cell.py --bench arc_c --port 8003
```

### 주의

- `OPENAI_BASE_URL`, `OPENAI_API_BASE`, `EFFGEN_BASE_URL`이 설정되어 있으면 하니스가 실행을 거부합니다(`live.py`). `run_all.sh`가 이 변수들을 해제합니다.
- SimpleQA는 DuckDuckGo 웹 검색(`ddgs`)을 쓰므로 서버에서 인터넷이 되어야 합니다.
  - 검색 결과는 `results/_tool_cache/`에 캐시되어, 다시 돌리면 같은 결과를 봅니다.
  - 검색이 막히면 도구가 오류 문자열을 돌려줍니다. 이 경우 정답률이 낮게 나오니, 기록에서 `tool_calls`의 결과를 꼭 확인해 주세요.
- 생성 설정은 하니스 기본값입니다: temperature 0.1, top_p 0.95, max_tokens 1024, seed 42, 최대 10스텝.

## 결과 보기

```bash
.venv-effgen/bin/python report.py
```

- 우리 정답률을 논문 Table 2(3B)의 EffGen·Raw 수치 옆에 출력합니다.
- 함께 출력하는 항목: strict 정답률(끝까지 답한 실행만 정답 인정), 평균 LLM 호출 수, 평균 도구 호출 수, 평균 토큰 수, 오류 수, 빈 출력 수, 종료 사유.
- 문항별 원본 기록은 `results/Qwen_Qwen2.5-3B-Instruct/<bench>/effgen/records.jsonl`에 있습니다.
  - 질문, 정답, 모델 출력, 파싱된 답, 도구 호출, 토큰, 지연시간이 들어 있습니다.

### 논문 Table 2 (Qwen2.5-3B)

| | MATH-500 | BB-Easy | SimpleQA | LongMemEval | ARC-C |
|---|---|---|---|---|---|
| Raw Model | 55.00 | 42.05 | 2.00 | 29.25 | 79.28 |
| EffGen | 59.20 | 81.71 | 58.00 | 32.29 | 86.10 |

### 논문 부록 T와 설정이 다른 점

이 키트는 깃 하니스 기본값을 따릅니다. 논문 부록 T.3에 적힌 설정과는 아래처럼 다르니, 수치를 비교할 때 감안해 주세요.

| | 이 키트 (깃 하니스) | 논문 부록 T.3 |
|---|---|---|
| temperature / top_p / 최대 토큰 | 0.1 / 0.95 / 1024 | 0.0 / 0.9 / 2048 |
| MATH-500 | 앞 200문항 | 500문항 전체 |
| SimpleQA | smolagents 묶음 50문항 | 원본 4,326문항 중 500문항 |
| ARC-C | 앞 200문항 | 1,172문항 중 300문항(층화 추출, seed 42) |
| BB-Easy, LongMemEval | 전체(240, 500) | 전체 |
