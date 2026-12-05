"""합성 시나리오로 S0→S1→S2→S3 흐름 검증 (영상·GPU 불필요).

    python -m pytest tests -q      또는      python tests/test_pipeline.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from theft_core.config import Config, ScoreCfg  # noqa: E402
from theft_core.detector import PersonTracker  # noqa: E402
from theft_core.evaluate import Label, score_clip  # noqa: E402
from theft_core.judge import CascadeJudge  # noqa: E402
from theft_core.pipeline import ClipProcessor  # noqa: E402
from theft_core.types import Detection  # noqa: E402
from theft_core.video import Frame  # noqa: E402

W, H, FPS = 640, 360, 30
BG = (200, 200, 200)
OBJ_BOX = (300, 200, 330, 240)


class ScriptedTracker(PersonTracker):
    """프레임 번호 → 검출 결과를 미리 정해 둔 가짜 트래커."""
    name = "scripted"

    def __init__(self, script: Dict[int, List[Detection]]):
        self.script = script

    def start_clip(self, clip_id: str) -> None:
        pass

    def track(self, image, frame_idx: int) -> List[Detection]:
        return self.script.get(frame_idx, [])


def person_box(x: int) -> Tuple[int, int, int, int]:
    return (x, 60, x + 90, 330)


def render(person: Optional[Tuple[Tuple[int, int, int, int], Tuple[int, int, int], Tuple[int, int, int]]],
           obj: bool) -> np.ndarray:
    img = np.full((H, W, 3), BG, np.uint8)
    if obj:
        x1, y1, x2, y2 = OBJ_BOX
        img[y1:y2, x1:x2] = (40, 40, 160)
    if person:
        (x1, y1, x2, y2), top, bottom = person
        mid = (y1 + y2) // 2
        img[y1:mid, x1:x2] = top
        img[mid:y2, x1:x2] = bottom
    return img


def make_scenario(taker_top, taker_bottom, owner_top=(30, 30, 200), owner_bottom=(60, 40, 20)):
    """0~3s 빈 화면 → 주인(id1) 등장·물건 놓기 → 퇴장 → 반출자(id2) 등장·가져감 → 퇴장."""
    frames, script = [], {}
    n = int(22 * FPS)
    for i in range(n):
        t = i / FPS
        person, obj, det = None, False, None
        if 3.0 <= t < 8.0:                                 # 주인: 물건 왼쪽에 서 있음
            x = 190 if t < 7.0 else int(190 - (t - 7.0) * 250)
            person = (person_box(x), owner_top, owner_bottom)
            det = Detection(1, person_box(x), 0.9)
        if t >= 4.0:
            obj = True
        if 12.0 <= t < 18.0:                               # 반출자
            x = 190 if t < 17.0 else int(190 - (t - 17.0) * 250)
            person = (person_box(x), taker_top, taker_bottom)
            det = Detection(2, person_box(x), 0.9)
        if t >= 14.0:
            obj = False                                    # 14s에 가져감
        frames.append(render(person, obj))
        if det is not None and det.box[2] > 0:
            script[i] = [det]
    return frames, script


def run(frames, script, policies=("B1",)) -> Dict:
    cfg = Config()
    cfg.gate.enabled = False
    cfg.light.min_crops = 1
    proc = ClipProcessor(cfg, ScriptedTracker(script), CascadeJudge(cfg, None), list(policies), "syn", W, H, FPS)
    for i, img in enumerate(frames):
        proc.process(Frame(i, i / FPS, img))
    return proc.finalize()


def test_theft_clear_color_difference():
    frames, script = make_scenario(taker_top=(30, 200, 30), taker_bottom=(200, 200, 30))
    r = run(frames, script)["B1"]
    kinds = [e["kind"] for e in r.events if e["kind"] in ("placed", "owner_away", "taken", "returned")]
    assert kinds == ["placed", "owner_away", "taken"], kinds
    assert [e["t"] for e in r.events] == sorted(e["t"] for e in r.events), "이벤트 시간 순서"
    assert r.verdict == "THEFT" and r.path == "fast", (r.verdict, r.path)
    assert abs(r.t_take - 14.0) <= 1.0, r.t_take


def test_owner_same_clothes_is_not_theft():
    frames, script = make_scenario(taker_top=(30, 30, 200), taker_bottom=(60, 40, 20))
    r = run(frames, script)["B1"]
    assert r.verdict == "OWNER", (r.verdict, r.path)


def _clip(n_sec, people, obj_on):
    """people: [(t0, t1, x, tid, top, bottom)], obj_on(t) → bool. 등장 시각을 자유롭게 정한 합성 클립."""
    frames, script = [], {}
    for i in range(int(n_sec * FPS)):
        t = i / FPS
        person, det = None, None
        for t0, t1, x, tid, top, bottom in people:
            if t0 <= t < t1:
                person = (person_box(x), top, bottom)
                det = Detection(tid, person_box(x), 0.9)
        frames.append(render(person, obj_on(t)))
        if det is not None:
            script[i] = [det]
    return frames, script


RED, BROWN, GREEN, YELLOW = (30, 30, 200), (60, 40, 20), (30, 200, 30), (200, 200, 30)


def test_person_in_frame_from_start_leaves_no_ghost():
    """0초부터 사람이 서 있다가 떠남 → 떠난 자리가 '놓인 물체'로 잡히면 안 됨."""
    frames, script = _clip(12, [(0.0, 6.0, 450, 1, RED, BROWN)], lambda t: False)
    r = run(frames, script)["B1"]
    assert not [e for e in r.events if e["kind"] == "placed"], r.events
    assert r.verdict == "OWNER"


def test_owner_appears_during_background_collection():
    """기준 화면 수집(0~2초) 중에 주인이 불쑥 나타나 물건을 놓음 → 물건·주인 모두 인식."""
    # 주인은 물건 위치를 몸(bbox)으로 덮은 채 놓는다 (실제로 손으로 놓으므로)
    frames, script = _clip(18, [(0.5, 3.5, 250, 1, RED, BROWN), (9.0, 14.0, 190, 2, GREEN, YELLOW)],
                           lambda t: 1.0 <= t < 11.0)
    r = run(frames, script)["B1"]
    placed = [e for e in r.events if e["kind"] == "placed"]
    assert placed and placed[0]["owner_id"] == 1, r.events
    assert r.verdict == "THEFT" and abs(r.t_take - 11.0) <= 1.0, (r.verdict, r.t_take)


def test_take_right_before_clip_end():
    """가져간 직후(0.9초 뒤) 영상이 끝남 → debounce(1.5초)를 못 채워도 반출로 확정."""
    frames, script = make_scenario(taker_top=GREEN, taker_bottom=YELLOW)
    frames = frames[:int(14.9 * FPS)]
    r = run(frames, script)["B1"]
    taken = [e for e in r.events if e["kind"] == "taken"]
    assert taken and taken[0]["at_clip_end"], r.events
    assert r.verdict == "THEFT" and abs(r.t_take - 14.0) <= 1.0, (r.verdict, r.t_take)


def _scene(n_sec, people, obj_box_at, extra=None):
    """obj_box_at(t) → 물체 bbox 또는 None, extra(t) → 사람 bbox 밖의 가림 사각형(가방 등) 또는 None."""
    frames, script = [], {}
    for i in range(int(n_sec * FPS)):
        t = i / FPS
        img = np.full((H, W, 3), BG, np.uint8)
        b = obj_box_at(t)
        if b is not None:
            img[b[1]:b[3], b[0]:b[2]] = (40, 40, 160)
        if extra is not None and extra(t) is not None:
            x1, y1, x2, y2 = extra(t)
            img[y1:y2, x1:x2] = (25, 25, 25)
        for t0, t1, x, tid, top, bottom in people:
            if t0 <= t < t1:
                (x1, y1, x2, y2), mid = person_box(x), (60 + 330) // 2
                img[y1:mid, x1:x2], img[mid:y2, x1:x2] = top, bottom
                script[i] = [Detection(tid, person_box(x), 0.9)]
        frames.append(img)
    return frames, script


def test_moved_back_nearby_is_not_theft():
    """N2: 다른 사람이 들었다가 원래 자리 '옆'(45px)에 내려놓고 떠남 → 반출 취소."""
    shifted = (OBJ_BOX[0] + 45, OBJ_BOX[1], OBJ_BOX[2] + 45, OBJ_BOX[3])
    frames, script = _scene(26, [(3.0, 6.0, 250, 1, RED, BROWN), (12.0, 19.0, 190, 2, GREEN, YELLOW)],
                            lambda t: None if t < 4.0 else OBJ_BOX if t < 14.0 else None if t < 16.5 else shifted)
    r = run(frames, script)["B1"]
    kinds = [e["kind"] for e in r.events if e["kind"] in ("taken", "returned")]
    assert kinds == ["taken", "returned"] and r.verdict == "OWNER", (kinds, r.verdict)


def test_long_occlusion_take_time():
    """T5/T4: 반출자의 가방(사람 bbox 밖)이 물건 자리를 3초간 덮은 사이에 가져감 → 가방이 비킨 시각이 아니라
    실제로 사라진 시각(±1초)으로 보정되어야 한다."""
    bag = (OBJ_BOX[0] - 15, OBJ_BOX[1] - 15, OBJ_BOX[2] + 15, OBJ_BOX[3] + 15)
    frames, script = _scene(24, [(3.0, 6.0, 250, 1, RED, BROWN), (11.0, 16.0, 190, 2, GREEN, YELLOW)],
                            lambda t: OBJ_BOX if 4.0 <= t < 12.5 else None,
                            extra=lambda t: bag if 12.0 <= t < 15.0 else None)
    r = run(frames, script)["B1"]
    taken = [e for e in r.events if e["kind"] == "taken"]
    assert taken and abs(r.t_take - 12.5) <= 1.0, (r.t_take, taken)


def test_change_without_person_is_not_an_object():
    """사람 없이 생긴 정지 변화(조명·화면 끝에 걸친 몸)는 물체로 등록하지 않고 배경으로 흡수 →
    그 뒤 주인이 실제로 놓은 물건을 정상 감시해야 한다 (c027·c028 실측 실패 대책)."""
    glare = (60, 40, 120, 90)                                   # 3초부터 생기는 밝은 영역 (사람 없음)
    frames, script = _scene(26, [(8.0, 11.0, 250, 1, RED, BROWN), (16.0, 21.0, 190, 2, GREEN, YELLOW)],
                            lambda t: OBJ_BOX if 9.0 <= t < 18.0 else None)
    for i, img in enumerate(frames):
        if i / FPS >= 3.0:
            img[glare[1]:glare[3], glare[0]:glare[2]] = (250, 250, 250)
    r = run(frames, script)["B1"]
    kinds = [e["kind"] for e in r.events if e["kind"] in ("candidate_rejected", "placed", "taken")]
    placed = [e for e in r.events if e["kind"] == "placed"]
    assert kinds[0] == "candidate_rejected" and placed and placed[0]["owner_id"] == 1, r.events
    assert r.verdict == "THEFT" and abs(r.t_take - 18.0) <= 1.0, (r.verdict, r.t_take)


def test_monitor_resets_after_owner_takes_back():
    """주인이 직접 가져간(같은 track) 뒤에는 감시 자리를 비우고 다른 물건을 다시 찾아야 한다 (실측 c020 대책).
    A: 주인이 놓았다가 직접 회수 → B: 주인이 다른 자리에 놓고 떠남 → 다른 사람이 B를 가져감 = 도난."""
    box_b = (430, 200, 460, 240)
    # 주인(id 1, 한 track): A 앞(250) → 멀리(20) → A 앞에서 회수 → B 앞(350)에서 놓기 → 퇴장. 반출자(id 2): B 오른쪽(520)
    owner_x = lambda t: 250 if t < 6 else 20 if t < 8.5 else 250 if t < 10.5 else 350 if t < 14 else None
    frames, script = _scene(34, [(24.0, 30.0, 520, 2, GREEN, YELLOW)], lambda t: None)
    for i, img in enumerate(frames):
        t = i / FPS
        if 4.0 <= t < 9.5:
            img[OBJ_BOX[1]:OBJ_BOX[3], OBJ_BOX[0]:OBJ_BOX[2]] = (40, 40, 160)
        if 12.0 <= t < 26.0:
            img[box_b[1]:box_b[3], box_b[0]:box_b[2]] = (160, 40, 40)
        x = owner_x(t) if 3.0 <= t else None
        if x is not None:
            img[60:195, x:x + 90], img[195:330, x:x + 90] = RED, BROWN
            script[i] = [Detection(1, person_box(x), 0.9)] + script.get(i, [])
    r = run(frames, script)["B1"]
    kinds = [e["kind"] for e in r.events if e["kind"] in ("placed", "taken")]
    assert kinds == ["placed", "taken", "placed", "taken"], r.events
    assert r.verdict == "THEFT" and abs(r.t_take - 26.0) <= 1.0, (r.verdict, r.t_take)


def test_object_mask_refined_after_owner_leaves():
    """물체 등록 때 주인 곁의 그림자가 한 덩어리로 들어가도, 주인이 떠난 뒤 '남아 있는 부분'으로 영역을 보정해
    그림자가 사라질 때 가짜 반출이 생기지 않고, 실제 반출 시각을 맞춘다 (실측 c032 대책)."""
    shadow = (OBJ_BOX[2], OBJ_BOX[1], OBJ_BOX[2] + 40, OBJ_BOX[3])      # 물체 오른쪽에 붙은 어두운 영역
    owner_x = lambda t: 250 if t < 6.0 else 20                          # 놓고 멀리 떨어져 섰다가 9초에 퇴장
    frames, script = _scene(26, [(3.0, 9.0, 0, 1, RED, BROWN), (16.0, 21.0, 190, 2, GREEN, YELLOW)],
                            lambda t: OBJ_BOX if 4.0 <= t < 18.0 else None)
    for i, img in enumerate(frames):
        t = i / FPS
        if 4.0 <= t < 9.0:
            img[shadow[1]:shadow[3], shadow[0]:shadow[2]] = (60, 60, 60)
        if 3.0 <= t < 9.0:                                              # 주인 위치를 시간에 따라 바꿔 그림
            x = owner_x(t)
            img[60:330, :] = np.where(img[60:330, :] == RED, BG, img[60:330, :]).astype(np.uint8)
            img[60:195, x:x + 90], img[195:330, x:x + 90] = RED, BROWN
            script[i] = [Detection(1, person_box(x), 0.9)] + [d for d in script.get(i, []) if d.track_id != 1]
    r = run(frames, script)["B1"]
    kinds = [e["kind"] for e in r.events if e["kind"] in ("placed", "object_refined", "taken", "returned")]
    assert "object_refined" in kinds and kinds.count("taken") == 1, r.events
    assert r.verdict == "THEFT" and abs(r.t_take - 18.0) <= 1.0, (r.verdict, r.t_take)


def test_vlm_view_dependent_attributes_only_hold():
    """2안 속성 판정: 로고·줄무늬(보는 방향에 따라 보였다 안 보였다 함)만 다르면 THEFT가 아니라 UNKNOWN (N1 대책),
    방향과 무관한 속성(가방·겉옷 등)이 다르면 THEFT, 모두 같으면 OWNER. VLM 서버 없이 답만 흉내 낸다."""
    from plan2_vlm.vlm_judge import DEFAULT_ATTRIBUTES, VLMJudge
    from theft_core.types import Verdict
    judge = VLMJudge({"api": "openai", "d_theft": 0.7, "d_owner": 0.2}, 0.15)
    base = {k: 0.0 for k in DEFAULT_ATTRIBUTES}

    def decide(taker_diff):
        answers = {"owner": dict(base), "taker": {**base, **taker_diff}}
        judge._attribute_vector = lambda img: answers[img]
        return judge._by_attributes("owner", "taker", {})[0]

    assert decide({}) == Verdict.OWNER
    assert decide({"stripes": 1.0}) == Verdict.UNKNOWN          # 같은 점퍼, 뒷모습에서 줄무늬가 안 보임
    assert decide({"logo": 0.95, "stripes": 0.9}) == Verdict.UNKNOWN
    assert decide({"bag": 1.0}) == Verdict.THEFT                # T4: 소지품
    assert decide({"logo": 1.0, "outerwear": 0.9}) == Verdict.THEFT
    assert decide({"short_sleeve": 0.5}) == Verdict.UNKNOWN     # 애매한 차이(0.2~0.7) → 보류


def test_ensemble_needs_agreement():
    """조합 판정: 한 묶음에서만 보인 차이는 도난 근거가 아니다(VLM), crop 조합에 따라 갈리면 바로 결론 금지(경량)."""
    import numpy as np
    from plan2_vlm.vlm_judge import DEFAULT_ATTRIBUTES, VLMJudge
    from theft_core.judge.light import LightJudge
    from theft_core.config import LightCfg
    from theft_core.types import LightDecision, PersonCrop, Verdict
    judge = VLMJudge({"api": "openai", "d_theft": 0.7, "d_owner": 0.4}, 0.15)
    z = {k: 0.0 for k in DEFAULT_ATTRIBUTES}
    # 반출자 묶음 1에서만 '니트·후드'(어두운 옷의 잡음, 실측 c028) → THEFT 아님
    assert judge._decide([z, z], [{**z, "knit": 1.0, "hood": 1.0}, z], {})[0] != Verdict.THEFT
    # 두 묶음 모두에서 가방 → THEFT
    assert judge._decide([z, z], [{**z, "bag": 1.0}, {**z, "bag": 0.9}], {})[0] == Verdict.THEFT
    # 평균 차이가 작으면 OWNER (한 묶음 0.5 잡음 → 평균 0.25)
    assert judge._decide([z, z], [{**z, "knit": 0.5}, z], {})[0] == Verdict.OWNER

    def crop(t, bgr):
        img = np.zeros((120, 50, 3), np.uint8); img[:] = bgr
        return PersonCrop(1, t, int(t * 30), img, None, (0, 0, 50, 120), False, False, False, 1.0)
    lj = LightJudge(LightCfg(ensemble=True), 0.15)
    owner = [crop(i, (40, 60, 160)) for i in range(4)]
    same = [crop(10 + i, (40, 60, 160)) for i in range(4)]
    mixed = [crop(10, (40, 60, 160)), crop(11, (40, 60, 160)), crop(12, (160, 60, 40)), crop(13, (160, 60, 40))]
    assert lj.judge(owner, same).decision == LightDecision.OWNER
    r = lj.judge(owner, mixed)                       # 앞 절반은 같은 색, 뒤 절반은 다른 색
    assert r.decision == LightDecision.AMBIGUOUS and r.spread[0] < r.spread[1]


def test_batch_continues_when_one_clip_fails(tmp_path=None):
    """영상 하나가 깨져 처리 중 오류가 나도 전체 실행이 멈추지 않고, 그 영상은 UNKNOWN(보류)으로 기록된다."""
    import tempfile
    from theft_core.cli import run_offline
    from theft_core.pipeline import ClipResult
    tmp = Path(tmp_path or tempfile.mkdtemp())
    good, bad = tmp / "c001_T1_on.mp4", tmp / "c002_N1_on.mp4"
    good.write_bytes(b"x"); bad.write_bytes(b"not a video")

    class StubPipeline:
        policies = ["B1", "P"]

        def run_clip(self, path, video_out=None, crops_dir=None, on_event=None):
            if path == bad:
                raise RuntimeError("cannot open video source")
            return {p: ClipResult("c001", p, "THEFT", 10.0, "fast", 0, {}, 1.0, 1200, 40.0, 100) for p in self.policies}

    run_dir = tmp / "run"; run_dir.mkdir()
    run_offline(Config(), [good, bad], StubPipeline(), run_dir, None, False, quiet=True)
    rows = {r["clip_id"]: r for r in csv.DictReader(open(run_dir / "answers.csv", encoding="utf-8"))}
    assert rows["c001"]["answer"] == "THEFT" and rows["c002"]["answer"] == "UNKNOWN", rows
    err = json.loads((run_dir / "clips" / "c002_N1_on.json").read_text(encoding="utf-8"))["P"]
    assert err["path"] == "error" and "cannot open" in err["detail"]["error"]


def test_scoring_rules():
    s = ScoreCfg()
    theft = Label("c1", "T1", "THEFT", 10.0, "color")
    owner = Label("c2", "N1", "OWNER", 12.0, "-")
    assert score_clip("THEFT", 10.8, theft, s)[0] == "correct"
    assert score_clip("THEFT", 11.5, theft, s)[0] == "wrong_time"
    assert score_clip("OWNER", None, theft, s)[0] == "miss"
    assert score_clip("UNKNOWN", None, theft, s)[0] == "unknown"
    assert score_clip("THEFT", 12.0, owner, s)[0] == "false_alarm"
    assert score_clip("OWNER", 30.0, owner, s)[0] == "correct"


def _presence_series(spec):
    """spec: [(구간 길이 초, present, coverage)] → (times, samples)"""
    from theft_core.presence import PresenceSample
    times, samples, t = [], [], 0.0
    for dur, p, c in spec:
        for _ in range(int(dur * FPS)):
            times.append(t)
            samples.append(PresenceSample(p, c))
            t += 1 / FPS
    return times, samples


def test_autolabel_take_with_grip_occlusion():
    """손이 쥐는 동안(coverage 낮음, present 1.0) 은 '아직 제자리' → 들리는 순간이 t_take."""
    from theft_core.presence import estimate_take
    times, samples = _presence_series([(10, 1.0, 1.0), (1.0, 1.0, 0.05), (0.5, 0.0, 0.6), (5, 0.0, 1.0)])
    est = estimate_take(times, samples)
    assert est.final_absent and abs(est.t_take - 11.0) < 0.1, est


def test_autolabel_returned_object_is_not_take():
    """N2: 들었다가 제자리에 놓으면 끝까지 '보임' → 반출 아님."""
    from theft_core.presence import estimate_take
    times, samples = _presence_series([(10, 1.0, 1.0), (3, 0.0, 1.0), (5, 1.0, 1.0)])
    assert not estimate_take(times, samples).final_absent


def test_label_rules():
    from datatools.labels import answer_of, needs_take_time, next_clip_id, parse_name
    assert parse_name("c012_T3_on") == {"clip_id": "c012", "type": "T3", "tag": "on"}
    assert parse_name("c002_N1a_on")["type"] == "N1a" and parse_name("도난") is None
    assert answer_of("T5") == "THEFT" and answer_of("N2") == "OWNER"
    assert needs_take_time("N1a") and not needs_take_time("N3")
    assert next_clip_id(["c001", "c007"]) == "c008"


def test_config_override():
    cfg = Config.load(None, ["fsm.debounce_sec=2.5", "gate.enabled=false", "heavy.model=x.onnx"])
    assert cfg.fsm.debounce_sec == 2.5 and cfg.gate.enabled is False and cfg.heavy["model"] == "x.onnx"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
