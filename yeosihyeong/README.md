# effGen 실험 조건 비교

Qwen2.5-1.5B-Instruct와 Qwen2.5-3B-Instruct를 MATH-500과 BB-Easy 각 500문항에서 평가할 때 사용한 코드를 조건별로 정리했습니다. 두 조건 모두 [저자의 effGen 커밋 37de05a](https://github.com/ctrl-gaurav/effGen/tree/37de05a6b4ed01c90ee38b9c254a162927ca2ac2)의 최적화기, 에이전트, 도구, 채점기를 사용합니다.

## 검토할 파일

| 폴더 | 설명 |
|---|---|
| [paper/](paper/) | [experiment.py](paper/experiment.py)는 최적화 대상, 라우터 입력과 도구 호출 한도를 정합니다. [routing.py](paper/routing.py)는 논문에 따라 복잡도를 계산하고 분할 여부와 실행 순서를 정합니다. |
| [code/](code/) | [experiment.py](code/experiment.py)는 저자의 모델별 최적화기로 시스템 지시문을 최적화하고 저자의 벤치마크 입력을 AUTO 모드로 전달합니다. |
| [experiment_setup/](experiment_setup/) | 두 조건의 실험 준비 코드입니다. [source.py](experiment_setup/source.py)는 실험 당시의 저자 커밋을 불러옵니다. [benchmark.py](experiment_setup/benchmark.py)는 같은 문항을 읽고 도구 연결, 공통 에이전트 설정과 채점을 담당합니다. |

## 조건별 구현과 근거

| 항목 | paper | github code |
|---|---|---|
| ① 프롬프트 최적화 대상 | 시스템 지시문만 벤치마크별 한 번 최적화하는 방식은 팀 선택. 1.5B **SMALL**(1,024토큰), 3B **MEDIUM**(2,048토큰). 3B는 C.9 예시의 SMALL과 본문 정의가 달라 본문 정의 적용. [정의 3.1, p. 4][def3] · [표 12, p. 35][tab12] · [C.9, p. 36][c9] | 시스템 지시문만 벤치마크별 한 번 최적화. 모델 이름으로 1.5B **TINY**(512토큰), 3B **SMALL**(1,024토큰). 저자의 기본 평가 코드에 최적화기를 연결한 부분은 팀 구현. [모델별 선택][optmodel] · [설정값][optsize] · [기본 평가 코드][live] |
| ② 라우터에 넣는 문장 | **MATH-500** · 문제 원문 / **BB-Easy** · 문제 원문. 논문은 입력을 `q`로만 표기하므로 원문 사용은 팀 선택. [알고리즘 1, p. 5][alg1] | **MATH-500** · `Problem:` + 문제 원문 + 풀이·답안 형식 지시¹ / **BB-Easy** · 문제 원문. [MATH-500 입력][mathinput] · [BB-Easy 입력][bbinput] · [라우터 전달][autorun] |
| ③ 분할 판단 | **복잡도 7점 이상**. 문제 길이·요구사항 수·분야 수·도구 종류 수·추론 수준의 가중합. 물음표, and, 번호 항목, 글머리표, 세미콜론으로 요구사항을 계산. [식 14–15, p. 38][eq14] · [표 14–15, p. 39][tab14] · [표 16·알고리즘 7, p. 40][alg7] · [알고리즘 8, p. 42][alg8] | **작업자 사용 요청 / 지정 문구 / 요구사항 2개 이상** 중 하나면 분할 대상. 30단어 초과 시 and의 반영 비중 감소. 팀 실행 코드에서 AUTO를 명시. [분할 기준][gate] · [요구사항 계산][count] |
| ④ 분할 후 실행 | **7점 이상 9점 미만** · 독립 작업은 병렬, 앞 작업의 답이 차례로 필요하면 순차, 섞여 있으면 혼합. **9점 이상** · 관리자가 작업을 배정하고 답을 종합. 그림 7의 8.5점과 달라 알고리즘 7의 9점 적용. [알고리즘 7, p. 40][alg7] · [그림 7, p. 43][fig7] · [부록 F.4.3, p. 52][manager] | **병렬·순차·혼합** · 저자 라우터가 선택한 방식으로 실행. **9점 초과로 계층형 선택 시** · 작업자를 순차 실행한 뒤 부모 에이전트가 답을 종합. [실행 방식 선택][strategy] · [실제 실행][react] |
| ⑤ 문항당 도구 호출 한도 | **MATH-500 10회 / BB-Easy 15회**. 부모·관리자·작업자의 호출을 합산하고 실제 재시도마다 1회를 차감하는 방식은 팀 구현. [표 48, p. 115][tab48] · [표 50, p. 122][tab50] | **MATH-500·BB-Easy 모두 문항당 호출 총횟수 상한 없음**. 부모 에이전트의 반복은 최대 10회. [기본 반복 한도][maxsteps] · [에이전트 설정][live] |

¹ 추가 지시는 `Solve it step by step and put the final answer in \boxed{answer}.`입니다. 문제 원문에 이미 들어 있는 답안 지시는 두 조건 모두 보존합니다.

[def3]: https://arxiv.org/pdf/2602.00887v2#page=4
[alg1]: https://arxiv.org/pdf/2602.00887v2#page=5
[tab12]: https://arxiv.org/pdf/2602.00887v2#page=35
[c9]: https://arxiv.org/pdf/2602.00887v2#page=36
[eq14]: https://arxiv.org/pdf/2602.00887v2#page=38
[tab14]: https://arxiv.org/pdf/2602.00887v2#page=39
[alg7]: https://arxiv.org/pdf/2602.00887v2#page=40
[alg8]: https://arxiv.org/pdf/2602.00887v2#page=42
[fig7]: https://arxiv.org/pdf/2602.00887v2#page=43
[manager]: https://arxiv.org/pdf/2602.00887v2#page=52
[tab48]: https://arxiv.org/pdf/2602.00887v2#page=115
[tab50]: https://arxiv.org/pdf/2602.00887v2#page=122
[optmodel]: https://github.com/ctrl-gaurav/effGen/blob/37de05a6b4ed01c90ee38b9c254a162927ca2ac2/effgen/prompts/optimizer.py#L676
[optsize]: https://github.com/ctrl-gaurav/effGen/blob/37de05a6b4ed01c90ee38b9c254a162927ca2ac2/effgen/prompts/optimizer.py#L53
[live]: https://github.com/ctrl-gaurav/effGen/blob/37de05a6b4ed01c90ee38b9c254a162927ca2ac2/tests/benchmarks/agentloop/live.py#L570
[mathinput]: https://github.com/ctrl-gaurav/effGen/blob/37de05a6b4ed01c90ee38b9c254a162927ca2ac2/tests/benchmarks/agentloop/harness/benchmarks/math500.py#L37
[bbinput]: https://github.com/ctrl-gaurav/effGen/blob/37de05a6b4ed01c90ee38b9c254a162927ca2ac2/tests/benchmarks/agentloop/harness/benchmarks/beyondbench.py#L210
[autorun]: https://github.com/ctrl-gaurav/effGen/blob/37de05a6b4ed01c90ee38b9c254a162927ca2ac2/effgen/core/agent_orchestration.py#L383
[gate]: https://github.com/ctrl-gaurav/effGen/blob/37de05a6b4ed01c90ee38b9c254a162927ca2ac2/effgen/core/router.py#L310
[count]: https://github.com/ctrl-gaurav/effGen/blob/37de05a6b4ed01c90ee38b9c254a162927ca2ac2/effgen/core/complexity_analyzer.py#L306
[strategy]: https://github.com/ctrl-gaurav/effGen/blob/37de05a6b4ed01c90ee38b9c254a162927ca2ac2/effgen/core/router.py#L455
[react]: https://github.com/ctrl-gaurav/effGen/blob/37de05a6b4ed01c90ee38b9c254a162927ca2ac2/effgen/core/agent_react.py#L773
[maxsteps]: https://github.com/ctrl-gaurav/effGen/blob/37de05a6b4ed01c90ee38b9c254a162927ca2ac2/tests/benchmarks/agentloop/live.py#L55

## 실행

팀 저장소 루트에서 실행합니다. Python 3.12 환경에 위 커밋의 effGen 의존성을 설치하고, 저자의 Git 저장소 복제본과 팀 공유 데이터의 `math500.jsonl`, `bb_easy.jsonl`을 준비합니다. `--effgen-repo`와 `--data-dir`에는 각각의 실제 경로를 지정합니다.

```sh
python -m yeosihyeong --arm paper --model 1.5B --benchmark math500 \
  --effgen-repo /path/to/effGen --data-dir /path/to/team/datasets --inspect --limit 1

python -m yeosihyeong --arm code --model 3B --benchmark bb_easy \
  --effgen-repo /path/to/effGen --data-dir /path/to/team/datasets \
  --base-url http://127.0.0.1:8000/v1 --output code-3b-bb-easy.jsonl
```

평가할 때는 선택한 모델 이름을 제공하는 OpenAI 호환 서버가 필요합니다. 입력과 프롬프트만 확인할 때는 `--inspect`를 사용합니다. 측정 당시와 동일한 데이터인지 확인할 SHA-256은 아래와 같습니다.

| 입력 파일 | SHA-256 |
|---|---|
| math500.jsonl | `ece1438db419666f6ce9b2540098362ad0037c5e211cec9cdf2714672b0998b6` |
| bb_easy.jsonl | `489d87922f78f7513a48e1f9accec02d4ff60349793acdc566bac2a594b1cb47` |

두 모델 모두 부모 반복 10회, temperature 0.0, top_p 0.9, max_tokens 2048, seed 42로 에이전트를 구성합니다. Python 도구를 사용하는 평가는 측정 환경과 같이 Linux에서 `/usr/bin/bwrap`으로 실행하며 Python 3.12 가상환경을 /runtime에 연결합니다.
