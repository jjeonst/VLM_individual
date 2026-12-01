# checks — 재현 검증

재현이 맞게 돌아가는지 확인하는 코드다. 결과가 이상하거나 환경을 바꿨을 때 다시 돌린다. 번호는 `docs/IMPLEMENTATION.md` 부록 W의 실험 번호다.

| 파일 | 확인하는 것 |
|---|---|
| `verify_replay.py` | 시연을 재생하면 사람이 실제로 걸은 자리에 에이전트가 가는가. |
| `validate_env.py` | (1-A) 같은 정책을 habitat-lab의 공식 환경에서 돌려도 우리 평가 루프와 같은 결과가 나오는가. |
| `validate_representation.py` | (3-A) 평가 때 만든 표현이 학습 때 저장한 표현과 같은가. |
| `validate_conditions.py` | (5-A, 5-B) 비교하는 두 조건이 표현 외에는 정말 같은가. |
