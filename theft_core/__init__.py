"""theft_core — 1안/2안이 공유하는 도난감지 파이프라인 (S0 변화감지 · S1 사람추적 · S2 FSM · S3 경량판정/Cascade).

상위 판정(Heavy judge)만 각 안(plan1_reid, plan2_vlm)에서 구현해 주입한다.
"""

__version__ = "0.1.0"
