# tools — 보조 도구

| 파일 | 하는 일 |
|---|---|
| `merge_eval.py` | 여러 샤드로 나눠 돌린 평가를 하나로 합쳐 한 번의 실행처럼 성공률·SPL을 낸다. |
| `merge_1a.py` | 검증 1-A의 샤드를 합치고 우리 평가 루프와 비교한다. |
| `merge_recipe.py` | 학습 레시피 실험(부록 C)의 결과를 모아 판정한다. |
| `merge_campaign.py` | 2026-09-10 CoT·no-CoT 재학습 결과를 모아 읽는다. |
| `pick_subset.py` | 이미 돌린 평가에서 에피소드 부분집합을 골라, 더 싼 실행과 비교할 수 있게 한다. |
| `watchdog.sh` | 제출한 slurm 작업의 시작·종료·오류를 알리고, 멈춘 작업은 취소한다. `tools/watchdog.sh JOBID...` |
