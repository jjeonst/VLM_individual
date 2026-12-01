# VLM_individual — VLM 표현으로 실내 물체 찾기

PR2L(동결한 시각-언어 모델의 은닉 상태를 정책 입력으로 쓰는 방법, [arXiv:2402.02651](https://arxiv.org/abs/2402.02651))을
Habitat ObjectNav에서 재현하고, 그 위에서 후속 연구를 하는 저장소다.

- **재현:** 같은 500 에피소드에서 성공률 CoT 47.4 %, no-CoT 46.0 %를 얻었다(논문 41.9 %, 27.8 %).
- **후속 연구:** 처음에는 지나온 공간을 문장으로 알려 주는 TopoPrompt를 시험했다. 그러다 실패의 대부분이 기억 부족이 아니라 제자리 고착이라는 것을 확인했다(시간 초과 224건 중 192건).
- **지금 방향:** 행동의 결과를 예측하는 모델(월드 모델)을 VLM 표현 위에 두고, 문장으로 그 모델을 고치는 연구로 옮겨 가는 중이다.

논의와 결과 보고는 설계서 artifact(TopoPrompt 설계서)의 날짜 탭에 쌓는다.

## 폴더

| 폴더 | 역할 |
|---|---|
| `pr2l/` | **재현의 본체.** 시연 받기 → 화면 렌더링 → VLM 인코딩 → PCA → 정책 학습 → 평가. 다른 폴더는 모두 이 폴더를 가져다 쓴다. |
| `analysis/` | **분석 실험.** 학습된 정책이나 VLM 표현에 질문을 던지고 답을 재는 코드: TopoPrompt 탐침, 실패 분석, 재현 격차 분석, 표현 그림. |
| `checks/` | **재현이 맞게 돌아가는지 검증.** 시연 재생, 평가 환경, 학습·평가 표현이 일치하는지 확인한다. 결과가 이상할 때 다시 돌린다. |
| `tools/` | **보조 도구.** 나눠 돌린 평가 결과 합치기, 평가 부분집합 고르기, slurm 작업 감시. |
| `slurm/` | **클러스터 실행 스크립트.** 위 코드를 GPU 노드에서 돌리는 `sbatch` 스크립트. 파일 이름이 실행할 코드를 가리킨다(`probe_lstm.slurm` → `analysis/probe_lstm.py`). |
| `docs/` | **문서.** 재현 사양(`IMPLEMENTATION.md`), 재현 계획(`PLAN.md`), 논문 요점, VLM 구조, 보고에 쓴 그림. `docs/papers/`의 논문 PDF는 git 밖에 둔다. |

## 무엇을 하려면 어떤 파일을

| 하고 싶은 일 | 파일 | slurm |
|---|---|---|
| 사람 시연을 받아 논문의 부표본 고르기 | `pr2l/subsample.py` | (CPU, 직접 실행) |
| 시연을 시뮬레이터에서 재생해 화면·행동·자세 만들기 | `pr2l/render.py` | `render_all.slurm` |
| 프레임마다 VLM에 질문하고 은닉 상태 저장하기 | `pr2l/vlm_features.py`, `pr2l/encode.py` | `encode_fit.slurm` → `encode_all.slurm` |
| 4096 → 1024 PCA 기저 구하기 | `pr2l/pca.py` | `encode_fit.slurm` |
| 저장한 표현을 학습용 배열로 바꾸기 | `pr2l/convert_npy.py` | `stage_convert.slurm` |
| 정책 학습하기 | `pr2l/policy.py`, `pr2l/dataset.py`, `pr2l/train.py` | `stage_train.slurm`, `train_condition.slurm` |
| 처음 보는 건물에서 평가하기 (500 에피소드) | `pr2l/evaluate.py` | `evaluate_val.slurm`, `evaluate_shard.slurm` |
| 평가하며 LSTM 상태·자세까지 저장하기 | `pr2l/evaluate.py --save-states` | `evaluate_states.slurm` |
| 언어 절제 평가 (질문·답변 위치 바꾸기) | `analysis/build_language_pool.py`, `pr2l/evaluate.py --ablate-language` | `evaluate_ablation.slurm` |
| LSTM이 지나온 경로를 기억하는지 (1-a) | `analysis/probe_lstm.py` | `probe_lstm.slurm` |
| 접두 문장이 질문·답변 위치까지 닿는지 (1-c) | `analysis/probe_prefix.py`, `analysis/place_graph.py` | `probe_prefix.slurm` → `probe_prefix_fit.slurm` |
| VLM의 방 이름 정답률 (1-d a) | `analysis/probe_rooms.py` | `probe_rooms.slurm` |
| VLM이 막힌 출입구를 알아보는지 (1-d b) | `analysis/probe_doors.py` | `probe_doors.slurm` |
| 시간 초과 실패 분류 (고착·왕복) | `analysis/probe_timeouts.py` | (CPU, 직접 실행) |
| 나눠 돌린 평가 합치기 | `tools/merge_eval.py` | — |
| 제출한 slurm 작업 감시 | `tools/watchdog.sh` | — |

## 실행 방법

모든 코드는 저장소 맨 위에서 모듈로 실행한다.

```bash
conda activate topovlm
python -m pr2l.evaluate --run-name stageB_nocotMin0C3 --condition nocot_min0 --split val --episodes 500
```

GPU 작업은 slurm으로 돌린다. 먼저 bml-dev01(RTX 3090 두 장)에서 짧게 돌려 메모리와 속도를 확인하고, 코드를 bml-head로 rsync한 뒤 제출한다.

```bash
rsync -a -c --exclude .git --exclude __pycache__ /home/jonghoon/Projects/VLM_individual/ 10.141.0.1:/home/jonghoon/Projects/VLM_individual/
ssh bml-head "cd /home/jonghoon/Projects/VLM_individual && RUN_NAME=... CONDITION=... sbatch slurm/evaluate_val.slurm"
```

dev01의 `/home`은 계산 노드와 공유되지 않는다. 그래서 제출 전마다 rsync가 필요하다. `--update` 대신 `-c`(체크섬 비교)를 쓴다. 두 기계의 시계가 달라 `--update`가 방금 고친 파일을 건너뛴 적이 있다. `--delete`는 쓰지 않는다.

## 데이터와 결과의 위치

코드만 git에 있다. 데이터, 체크포인트, 로그는 모두 `/data/topovlm` 아래에 있다.

| 경로 | 내용 |
|---|---|
| `/data/topovlm/habitat/` | 시연 에피소드, 렌더링한 프레임, VLM 표현(`embeddings/`) |
| `/data/topovlm/checkpoints/pr2l_phase4/` | 학습한 정책(`*.pt`), 학습 기록, 평가 결과(`*_eval_val.json`) |
| `/data/topovlm/probes/` | 분석 실험의 결과 (`lstm/`, `prefix/`, `rooms/`, `doors/`, `timeouts/`) |
| `/data/topovlm/slurm_logs/` | slurm 작업 로그 |
| `/data/topovlm/vlm_weights/` | Prismatic VLM 가중치 |

기준 정책은 `stageB_nocotMin0C3`(no-CoT, 최소 생성 0토큰, 성공률 46.0 %)이다.

## 이전 코드

2026년 6~8월의 이전 시도(초기 골격, 조사 자료, phase1~3, `nav_baseline`)와 2026-12 정리 전의 `vlm_topology_test/phase4` 경로는 태그 `archive/pre-cleanup-2026-12`에 남아 있다.

```bash
git checkout archive/pre-cleanup-2026-12 -- <경로>
```
