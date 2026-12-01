# analysis — 분석 실험

학습된 정책이나 VLM 표현에 질문을 던지고 그 답을 재는 코드다. 결과는 `/data/topovlm/probes/`에 쓴다.

**TopoPrompt 1단계 (2026-11)**

| 파일 | 묻는 것 |
|---|---|
| `place_graph.py` | (공용) 지나온 경로로 장소 그래프를 만들고, 접두 문장 S1·S2를 생성한다. |
| `probe_lstm.py` | 1-a. 정책의 LSTM이 지나온 위치와 재방문을 기억하는가. |
| `probe_prefix.py` | 1-c. 질문 앞에 붙인 문장이 정책이 읽는 질문·답변 위치까지 닿는가. |
| `probe_rooms.py` | 1-d a. VLM이 지금 있는 방의 이름을 맞히는가. |
| `probe_doors.py` | 1-d b. VLM이 막힌 출입구를 알아보는가. |
| `probe_timeouts.py` | 시간 초과 실패는 고착인가, 왕복인가. 보고 그림은 `docs/figures/`에 쓴다. |

**재현 격차 분석 (2026-08 ~ 10)**

| 파일 | 묻는 것 |
|---|---|
| `probe_answer_length.py` | 최소 생성 32토큰이 no-CoT를 사실상 CoT로 만드는가. |
| `probe_decoding.py` | no-CoT 격차의 후보 원인 셋(top-k, PCA 기저, 질문 형식)을 한 번에 잰다. |
| `compare_answers.py` | 논문에 실린 VLM 답과 우리 인코딩의 답을 비교한다. |
| `compare_probe_models.py` | 같은 프레임을 Prismatic 체크포인트 둘에 물어 답 형식을 비교한다. |
| `build_language_pool.py` | 언어 절제 평가에 쓸, 다른 프레임의 질문·답변 표현 모음을 만든다. |
| `attention.py` | 정책의 프레임 요약이 어느 토큰을 보는가. |

**표현 그림 (논문 부록 H.2)** — `rollout.py`로 최단 경로를 걷게 하고, `figure_encode.py`로 세 가지로 인코딩하고, `figure_plot.py`로 그린다.
