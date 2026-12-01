# slurm — 클러스터 실행 스크립트

파일 이름이 실행하는 코드를 가리킨다. 모두 저장소 맨 위에서 `python -m <폴더>.<파일>`로 실행한다. 제출 전에 코드를 bml-head로 rsync해야 한다(맨 위 README 참고). 로그는 `/data/topovlm/slurm_logs/`에 쓴다.

| 묶음 | 스크립트 |
|---|---|
| 데이터 | `render_all` |
| 인코딩 | `encode_fit`(PCA 기저) → `encode_all`, `encode_vision`(이미지 인코더 대조군) |
| 학습 | `stage_convert`, `convert_npy`, `stage_train`(변환과 학습을 한 번에), `train_condition` |
| 평가 | `evaluate_val`, `evaluate_shard`, `evaluate_states`, `evaluate_ablation` |
| 분석 | `probe_lstm`, `probe_prefix` → `probe_prefix_fit`, `probe_rooms`, `probe_doors`, `probe_answer_length`, `probe_decoding`, `attention`, `rollout` → `figure_encode` |
| 검증 | `verify_replay`, `validate_env`, `validate_repr` |

각 스크립트 맨 위 주석에 무엇을 왜 하는지, 받는 환경 변수가 적혀 있다.
