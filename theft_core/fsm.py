"""S2 — 이벤트 상태기계.

    EMPTY ──(정지 물체 등장)──▶ PLACED ──(주인 이탈)──▶ OWNER_AWAY
      PLACED / OWNER_AWAY ──(물체가 debounce 이상 사라짐)──▶ TAKEN ──(제자리에 다시 놓임)──▶ 이전 상태

- 주인: 물체가 나타난 시점 ± owner_search_sec 안에 ROI 근처(대각선 × owner_max_dist)까지 온 가장 가까운 track.
  아무도 오지 않았으면 물체로 등록하지 않고 'candidate_rejected' → 배경으로 흡수 (물건은 사람이 놓는다:
  조명 변화·화면 끝에 걸친 몸 등)
- 반출자: 마지막으로 물체가 보인 시점 − 1s ~ 확정 시점 사이 ROI에 가장 가까웠던 track
- 사람이 ROI를 가리는 동안(occluded)은 '사라짐'으로 세지 않는다 (N4 대책)
- 반출 후 같은 자리에 다시 보이거나, 원래 크기의 moved_back_dist배 안에 비슷한 크기로 다시 놓이면 'returned' (N2)
- 반출자 = 주인 track이고 놓은 뒤 track_gap_sec 넘게 끊긴 적이 없으면 same_track → 판정 없이 OWNER.
  반출자 ID가 주인 ID와 같으면(끊김 무관) 감시 자리를 비우고 다른 물체를 다시 찾는다
  (주인 발밑 등 가짜 변화가 감시 자리를 차지해 진짜 물건을 못 보는 문제 대책)
- 픽셀별 '언제부터 정지' 기록은 감시 중에도 유지 → 다시 찾은 물체도 실제 놓인 시각으로 주인을 찾는다
- 등장·반출 시각은 정해져 있지 않다 → 클립이 debounce 전에 끝나도 `flush()`가 반출을 확정한다
"""
from __future__ import annotations

import math
from typing import List, Optional

import cv2
import numpy as np

from . import geometry as G
from .config import FsmCfg, ObjectCfg
from .objects import ObjectMonitor, ObjectObservation, StaticObjectFinder
from .tracks import TrackHistory
from .types import Box, FsmEvent, FsmState


class EventFSM:
    def __init__(self, fcfg: FsmCfg, ocfg: ObjectCfg, work_hw, scale: float,
                 frame_w: int, frame_h: int, history: TrackHistory):
        self.cfg = fcfg
        self.ocfg = ocfg
        self.scale = scale
        self.diag = math.hypot(frame_w, frame_h)
        self.history = history
        self.finder = StaticObjectFinder(ocfg, work_hw)

        self.state = FsmState.EMPTY
        self.monitor: Optional[ObjectMonitor] = None
        self.roi: Optional[Box] = None          # 원본 해상도 ROI
        self.owner_id: Optional[int] = None
        self.owner_left = False
        self.last_obs: Optional[ObjectObservation] = None
        self.t_appear: Optional[float] = None    # 물체가 놓이기 시작한 시각 (주인 crop 시간 범위)
        self.t_placed: Optional[float] = None
        self._away_t: Optional[float] = None    # 주인 이탈 시각 (물체 영역 보정 시점 계산)
        self._refined = False

        self._far_since: Optional[float] = None
        self._last_present_t: Optional[float] = None
        self._absent_since: Optional[float] = None
        self._present_since: Optional[float] = None
        self._state_before_take = FsmState.PLACED
        self._occluded = False
        self._occl_flip_t: Optional[float] = None

    # ------------------------------------------------------------------ main
    def update(self, t: float, fg_mask: np.ndarray, person_mask: np.ndarray) -> List[FsmEvent]:
        if self.state == FsmState.EMPTY:
            return self._update_empty(t, fg_mask, person_mask)

        self.finder.record(fg_mask, person_mask, t)   # 감시 중에도 다른 정지 물체의 '언제부터' 기록 유지
        obs = self.monitor.observe(fg_mask, person_mask)
        self.last_obs = obs
        events: List[FsmEvent] = self._track_occlusion(t, obs)
        if self.state in (FsmState.PLACED, FsmState.OWNER_AWAY):
            if self.state == FsmState.PLACED:
                events += self._check_owner_away(t)
                if self.state == FsmState.OWNER_AWAY:
                    self._away_t = t
            elif not self._refined and self._away_t is not None and t - self._away_t >= self.cfg.refine_delay_sec:
                events += self._refine_object(t, obs, person_mask)
            events += self._check_taken(t, obs)
        elif self.state == FsmState.TAKEN:
            events += self._check_returned(t, obs, fg_mask, person_mask)
        return events

    # ------------------------------------------------------------------ states
    def _update_empty(self, t, fg_mask, person_mask) -> List[FsmEvent]:
        cand = self.finder.update(fg_mask, person_mask, t)
        if cand is None:
            return []
        obj_full = G.scale(cand.box_small, 1.0 / self.scale)
        w, h = obj_full[2] - obj_full[0], obj_full[3] - obj_full[1]
        roi = G.expand(obj_full, w * self.ocfg.roi_pad, h * self.ocfg.roi_pad)
        # 주인 = 물체가 '나타난 시점 전후'에 가장 가까이 있던 사람. 확정이 늦어져도(사람이 계속 근처에 있었거나 감시 자리가
        # 다른 물체에 잡혀 있던 경우) 나중에 다가온 사람(반출자)을 주인으로 잡지 않도록 구간 끝을 제한 (실측 c014)
        owner = self.history.nearest_to(roi, cand.t_appear - self.cfg.owner_search_sec,
                                        min(t, cand.t_appear + self.cfg.owner_search_sec),
                                        max_dist=self.cfg.owner_max_dist * self.diag)
        if owner is None:
            # 물건은 사람이 놓는다: 근처에 아무도 없었는데 생긴 정지 변화 = 조명 변화, 화면 끝에 살짝 걸친 몸 등.
            # 물체로 등록하면 이후 실제 물건을 못 본다 → 등록하지 않고 배경으로 흡수하도록 알림 (장기 배경 갱신)
            self.finder.since[cand.mask_small > 0] = np.inf
            return [FsmEvent("candidate_rejected", t, {"roi": roi, "mask": cand.mask_small,
                                                       "area_ratio": cand.area_ratio})]
        self.monitor = ObjectMonitor(cand, self.ocfg)
        self.roi = roi
        self.owner_id = owner
        self.t_appear, self.t_placed = cand.t_appear, t
        self._away_t, self._refined = None, False
        self.state = FsmState.PLACED
        self.owner_left = False
        self._last_present_t = t
        return [FsmEvent("placed", t, {"roi": self.roi, "owner_id": self.owner_id,
                                       "t_appear": cand.t_appear, "area_ratio": cand.area_ratio})]

    def _refine_object(self, t: float, obs: ObjectObservation, person_mask: np.ndarray) -> List[FsmEvent]:
        """물체 영역 보정 (주인이 떠나고 refine_delay_sec 뒤 1회): 등록 당시 영역에는 주인 곁의 그림자·어두운 부분이
        물체와 한 덩어리로 묶여 들어갈 수 있다. 주인이 떠난 뒤에도 '정지한 채 남아 있는' 픽셀만 남긴다
        (실측 c032: 쇼핑백 + 책상 앞판 그림자가 한 영역 → 쇼핑백이 들린 뒤에도 2.4초 동안 '있음')."""
        if obs.status != "present" or self.finder._near_person(self.monitor.box_small, person_mask):
            return []                            # 가려졌거나 사람이 곁에 있으면 다음 프레임에 다시
        self._refined = True
        static = (t - self.finder.since) >= self.ocfg.stable_sec
        keep = self.monitor.mask & static
        n_old, n_new = int(self.monitor.mask.sum()), int(keep.sum())
        if n_new >= 0.9 * n_old or n_new < 0.3 * n_old:
            return []                            # 거의 그대로이거나, 너무 많이 사라짐(보정이 오히려 위험) → 유지
        n, labels, stats, _ = cv2.connectedComponentsWithStats(keep.astype(np.uint8), connectivity=8)
        big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        keep = labels == big
        x, y, w, h = stats[big, :4]
        self.monitor.set_mask(keep, (float(x), float(y), float(x + w), float(y + h)))
        obj_full = G.scale(self.monitor.box_small, 1.0 / self.scale)
        fw, fh = obj_full[2] - obj_full[0], obj_full[3] - obj_full[1]
        self.roi = G.expand(obj_full, fw * self.ocfg.roi_pad, fh * self.ocfg.roi_pad)
        return [FsmEvent("object_refined", t, {"roi": self.roi, "kept": round(int(keep.sum()) / n_old, 2)})]

    def _check_owner_away(self, t: float) -> List[FsmEvent]:
        if self.owner_id is None:
            self.state = FsmState.OWNER_AWAY
            self.owner_left = True
            return [FsmEvent("owner_away", t, {"reason": "no_owner"})]
        last = self.history.last_seen(self.owner_id)
        gone = last is None or (t - last.t) > self.cfg.away_sec
        far = False
        if not gone:
            d = G.edge_distance(last.box, self.roi) / self.diag
            if d > self.cfg.away_dist_ratio:
                self._far_since = t if self._far_since is None else self._far_since
                far = (t - self._far_since) >= self.cfg.away_sec
            else:
                self._far_since = None
        if gone or far:
            self.state = FsmState.OWNER_AWAY
            self.owner_left = True
            return [FsmEvent("owner_away", t, {"reason": "gone" if gone else "far"})]
        return []

    def _track_occlusion(self, t: float, obs: ObjectObservation) -> List[FsmEvent]:
        """표시용 이벤트: 물체가 사람에게 가려짐/다시 보임 (0.3초 이상 유지될 때만 → 깜빡임 방지)."""
        occl = obs.status == "occluded"
        if occl != self._occluded:
            self._occl_flip_t = t if self._occl_flip_t is None else self._occl_flip_t
            if t - self._occl_flip_t >= 0.3:
                self._occluded, self._occl_flip_t = occl, None
                return [FsmEvent("occluded" if occl else "visible", t, {})]
        else:
            self._occl_flip_t = None
        return []

    def _check_taken(self, t: float, obs: ObjectObservation) -> List[FsmEvent]:
        if obs.status == "present":
            events = [FsmEvent("absent_cancel", t, {})] if self._absent_since is not None else []
            self._last_present_t = t
            self._absent_since = None
            return events
        if obs.status != "absent":
            return []  # occluded / uncertain: 판단 보류 (타이머 유지)
        events: List[FsmEvent] = []
        if self._absent_since is None:
            self._absent_since = t
            events.append(FsmEvent("absent_start", t, {"debounce": self.cfg.debounce_sec}))
        if t - self._absent_since < self.cfg.debounce_sec:
            return events
        return events + self._confirm_take(t)

    def flush(self, t: float) -> List[FsmEvent]:
        """클립(스트림) 종료 시 호출: 사라짐이 진행 중이면 debounce를 다 채우지 못했어도 반출로 확정.
        끝까지 보이지 않았으므로 '제자리 복귀'일 수 없다. 너무 짧은 사라짐(깜빡임)은 제외."""
        if self.state not in (FsmState.PLACED, FsmState.OWNER_AWAY) or self._absent_since is None:
            return []
        if t - self._absent_since < self.cfg.end_min_absent_sec:
            return []
        return self._confirm_take(t, at_clip_end=True)

    def _confirm_take(self, t: float, at_clip_end: bool = False) -> List[FsmEvent]:
        t_take = self._estimate_take_time()
        taker = self.history.nearest_to(self.roi, self._last_present_t - 1.0, t)
        # 같은 track ID + 놓은 뒤 끊김 없이 계속 보임 = 추적기가 같은 사람으로 이어 붙였다는 근거 (실측 c004: 0.06초 끊김).
        # 끊김이 길면 ByteTrack이 떠난 주인의 ID를 새로 들어온 다른 사람에게 다시 붙일 수 있다 (실측 c014) → 외형으로 판정
        same_id = taker is not None and taker == self.owner_id
        # 끊김은 '물건이 처음 사라진 순간'까지만 본다: 확정 대기(debounce) 동안 주인이 화면을 나간 것은
        # 누가 가져갔는지와 무관하다 (실측 c033: 확정 시각까지 재면 1.03초 끊김으로 계산돼 오경보)
        t_end = (self._absent_since if self._absent_since is not None else t) + 0.5
        same_track = (same_id and self.t_placed is not None
                      and self.history.max_gap(taker, self.t_placed, min(t, t_end)) <= self.cfg.track_gap_sec)
        self._state_before_take = self.state
        self.state = FsmState.TAKEN
        self._present_since = None
        if not same_id:
            self.finder.reset()                 # 옮겨서 되돌려 놓은 물체를 새로 찾기 위해
        ev = FsmEvent("taken", t, {"t_take": t_take, "taker_id": taker, "owner_id": self.owner_id,
                                   "same_track": same_track, "same_id": same_id,
                                   "last_present": self._last_present_t,
                                   "first_absent": self._absent_since, "at_clip_end": at_clip_end})
        if same_id:
            # 주인 ID가 가져감 = 이 물건의 사건은 끝 (주인 회수든, 주인 ID를 물려받은 다른 사람이든 판정은 이 반출로 끝남).
            # 감시 자리를 비워 다른 물건을 다시 찾는다 (실측 c016·c020: 주인 발밑·지나간 자리의 가짜 변화가 자리를
            # 차지해, 나중에 놓인 진짜 물건을 끝까지 못 봄)
            self._reset_to_empty()
        return [ev]

    def _reset_to_empty(self) -> None:
        self.state = FsmState.EMPTY
        self.monitor, self.roi, self.owner_id, self.owner_left = None, None, None, False
        self.t_appear = self.t_placed = None
        self._far_since = self._absent_since = self._present_since = None
        self._occluded, self._occl_flip_t = False, None
        # finder 기록(픽셀별 '언제부터 정지')은 지우지 않는다: 감시 중에 다른 곳에 놓인 물체가 실제로 놓인 시각으로
        # 다시 잡혀야 그 시각 전후의 주인을 찾을 수 있다 (실측 c014)

    def _check_returned(self, t: float, obs: ObjectObservation, fg_mask: np.ndarray,
                        person_mask: np.ndarray) -> List[FsmEvent]:
        moved = self._check_moved_back(t, fg_mask, person_mask)
        if moved:
            return moved
        if obs.status != "present":
            if obs.status == "absent":
                self._present_since = None
            return []
        self._present_since = t if self._present_since is None else self._present_since
        if t - self._present_since < self.cfg.reappear_sec:
            return []
        self.state = self._state_before_take
        self._last_present_t = t
        self._absent_since = None
        return [FsmEvent("returned", t, {})]

    def _check_moved_back(self, t: float, fg_mask: np.ndarray, person_mask: np.ndarray) -> List[FsmEvent]:
        """N2 대책: 들었다가 원래 자리 '근처'에 조금 옮겨 내려놓은 경우. 원래 마스크로는 '없음'이므로
        새 정지 물체를 찾아, 원래 물체와 가깝고 크기가 비슷하면 같은 물건이 돌아온 것으로 보고 반출을 취소한다."""
        cand = self.finder.update(fg_mask, person_mask, t)
        if cand is None:
            return []
        old = self.monitor.box_small
        ow, oh = old[2] - old[0], old[3] - old[1]
        nw, nh = cand.box_small[2] - cand.box_small[0], cand.box_small[3] - cand.box_small[1]
        dist = math.hypot((old[0] + old[2] - cand.box_small[0] - cand.box_small[2]) / 2,
                          (old[1] + old[3] - cand.box_small[1] - cand.box_small[3]) / 2)
        area_ratio = (nw * nh) / max(1.0, ow * oh)
        if dist > self.cfg.moved_back_dist * max(ow, oh) or not (0.4 <= area_ratio <= 2.5):
            return []                            # 멀리 놓인 다른 물체 → 이 이벤트와 무관
        self.monitor = ObjectMonitor(cand, self.ocfg)
        obj_full = G.scale(cand.box_small, 1.0 / self.scale)
        w, h = obj_full[2] - obj_full[0], obj_full[3] - obj_full[1]
        self.roi = G.expand(obj_full, w * self.ocfg.roi_pad, h * self.ocfg.roi_pad)
        self.state = self._state_before_take
        self._last_present_t, self._absent_since, self._present_since = t, None, None
        return [FsmEvent("returned", t, {"moved": True, "shift_px": round(dist / self.scale, 1), "roi": self.roi})]

    def _estimate_take_time(self) -> float:
        lp, fa = self._last_present_t, self._absent_since
        mode = self.cfg.take_time_mode
        if mode == "last_seen":
            return lp
        if mode == "first_absent":
            return fa
        return 0.5 * (lp + fa)
