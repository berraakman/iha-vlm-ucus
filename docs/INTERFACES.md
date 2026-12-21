# Arayüz sözleşmesi

Modüller **yalnızca** bu mesajlarla konuşur. İsimler, alanlar ve birimler birebir kullanılır.
Değişiklik sadece `interface/<konu>` branch'inde, üç onayla yapılır. Yeni alan varsayılan değerli eklenir. Alan silmek veya anlamını değiştirmek yasak.

Kodu: `src/uavlm/interfaces/messages.py` ve `modules.py` (main'de hazır). Kod ile bu doküman çelişirse **kod esas alınır**.
Kullanım: `from uavlm.interfaces import VehicleState, SubGoal, Controller`

## Kurallar
- Koordinat: yerel **NED**, metre. `Vec3 = (north, east, down)`, irtifa = −down. Açılar radyan.
- Zaman: **simülasyon zamanı**, saniye. Mesajlarda duvar saati kullanılmaz.
- Tüm mesajlar `@dataclass(frozen=True)`.
- Her üretilen mesaj `Header` taşır. `parent_ids` hesaplamada kullanılan mesajların `msg_id`'leridir (XAI zinciri).

## Mesajlar (`messages.py`)

```python
Vec3 = tuple[float, float, float]; Vec2 = tuple[float, float]

class Header:            msg_id: str; source: str  # modül no, ör. "M06"
                         stamp: float; parent_ids: tuple[str, ...] = ()

class MissionCommand:    mission_id: str; text: str; issued_at: float

# --- Dilara üretir
class ImuSample:         accel_mps2: Vec3; gyro_radps: Vec3
class CameraIntrinsics:  fx: float; fy: float; cx: float; cy: float; width: int; height: int
class CameraFrame:       frame_id: str; capture_time: float; image: object | None   # HxWx3 uint8
                         position_ned: Vec3; attitude_rpy: Vec3; intrinsics: CameraIntrinsics
class SensorFrame:       header: Header; capture_time: float; imu: ImuSample; airspeed_mps: float
                         gnss_position_ned: Vec3; ahrs_attitude_rpy: Vec3
                         camera: CameraFrame | None; injected_delay_s: float = 0.0
class VehicleState:      header: Header; time: float; last_measurement_time: float   # age_s = time - last_measurement_time
                         position_ned: Vec3; velocity_ned: Vec3; attitude_rpy: Vec3; airspeed_mps: float
                         wind_ned: Vec3 = (0,0,0); position_std_m: Vec3 = (0,0,0)
class WorldObject:       object_id: str; name: str; kind: str; position_ned: Vec3; radius_m: float = 10.0; tags: tuple[str, ...] = ()
class WorldMap:          map_id: str; objects: tuple[WorldObject, ...]

# --- Berra üretir
class CoverageEvidence:  header: Header; frame_id: str; capture_time: float
                         footprint_ne: tuple[Vec2, ...]; visible_object_ids: tuple[str, ...]; visible_fraction: float = 1.0
class ClaimStatus(Enum): SUPPORTED | CONTRADICTED | UNKNOWN | CONFLICT | STALE
class Claim:             claim_id: str; subject: str; relation: str; region_center_ne: Vec2 | None
                         region_radius_m: float; horizon_s: float; confidence: float; source_frame_id: str | None
class SubGoalKind(Enum): GOTO | OBSERVE | ORBIT | SURVEY | RETURN | LOITER
class SubGoal:           goal_id: str  # çağrılar arasında SABİT
                         kind: SubGoalKind; target_ned: Vec3; accept_radius_m: float = 40.0
                         min_duration_s: float = 0.0; view_heading_rad: float | None = None
                         priority: int = 0; claim_ids: tuple[str, ...] = ()
class SemanticPlan:      header: Header; mission_id: str; phase: str; subgoals: tuple[SubGoal, ...]
                         claims: tuple[Claim, ...]; uncertainties: tuple[str, ...] = (); model_name: str = ""; latency_s: float = 0.0
class GroundedClaim:     claim_id: str; status: ClaimStatus; calibrated_confidence: float
                         evidence_ids: tuple[str, ...]; evidence_age_s: float; visible_fraction: float; reason: str
class GroundingResult:   header: Header; claims: tuple[GroundedClaim, ...]

# --- Recep üretir
class Trajectory:        traj_id: str; generator: str   # "dubins3d" | "rrt_star" | "opt" | "flow_matching" | ...
                         times: tuple[float, ...]; positions_ned: tuple[Vec3, ...]; airspeeds_mps: tuple[float, ...]
                         parent_traj_id: str | None = None   # M12 düzeltmesinde dolu
class CandidateSet:      header: Header; goal_id: str; candidates: tuple[Trajectory, ...]
class CandidateEvaluation: traj_id: str; feasible: bool; first_violation: str | None  # ör. "bank_limit@t=12.4"
                         risk: float; energy_wh: float; observation_quality: float; tracking_effort: float
                         extra: tuple[tuple[str, float], ...] = ()
class EvaluationSet:     header: Header; evaluations: tuple[CandidateEvaluation, ...]
class Selection:         header: Header; selected_traj_id: str | None  # None = uygun aday yok
                         scores: tuple[tuple[str, float], ...]; policy: str; reason: str
class Reference:         header: Header; ref_id: str; trajectory: Trajectory | None; accepted: bool
                         first_violation: str | None = None; fallback_requested: bool = False
class ControlCommand:    roll_rad: float; pitch_rad: float; throttle: float   # 0..1, simülatörün iç döngüsüne setpoint
class ControlSequence:   header: Header; ref_id: str; start_time: float; dt: float
                         commands: tuple[ControlCommand, ...]; solver_status: str  # "ok" | "failed" | "timeout"
                         solve_time_s: float; valid_until: float

# --- Dilara üretir
class CommandMode(Enum): NOMINAL | FALLBACK
class AuthorizedCommand: header: Header; command: ControlCommand; mode: CommandMode; source_seq_id: str | None; reason: str
```

Ortak kurulum tipleri (değerleri Dilara'nın YAML dosyalarından gelir, YAML yükleyicileri de Dilara'nın işidir):

```python
class PlatformLimits:    name: str; v_min_mps; v_max_mps; v_cruise_mps; bank_max_rad; climb_angle_max_rad
                         descent_angle_max_rad; mass_kg; battery_wh; cruise_power_w
                         min_turn_radius_m(v) = v² / (g·tan(bank_max))
class Scenario:          scenario_id: str; world: WorldMap; mission: MissionCommand
                         initial_position_ned: Vec3; initial_heading_rad; initial_airspeed_mps
                         wind_ned: Vec3 = (0,0,0); gust_std_mps = 0; sensor_delay_s = 0
                         mass_scale = 1.0; drag_scale = 1.0   # model belirsizliği
                         duration_s = 300; seed = 0
```

## Modül imzaları (`modules.py`, `typing.Protocol`)

| Slot | Sahibi | Metot |
|---|---|---|
| Simulator | Dilara | `reset(scenario) -> SensorFrame` · `step(cmd: AuthorizedCommand, dt) -> SensorFrame` · `ground_truth() -> VehicleState` (sadece değerlendirme) |
| StateEstimator | Dilara | `update(frame: SensorFrame, now: float) -> VehicleState` |
| CommandGate | Dilara | `authorize(seq: ControlSequence \| None, state, now) -> AuthorizedCommand` |
| CoverageProjector | Berra | `project(camera: CameraFrame, state, world: WorldMap) -> CoverageEvidence` |
| SceneInterpreter | Berra | `interpret(mission, camera \| None, state, world) -> SemanticPlan` |
| ClaimGrounder | Berra | `ground(plan, state, coverage \| None, world, now) -> GroundingResult` |
| CandidateGenerator | Recep | `generate(state, goal: SubGoal, platform) -> CandidateSet` |
| CandidateEvaluator | Recep | `evaluate(cands, state, goal, grounding, platform) -> EvaluationSet` |
| Selector | Recep | `select(cands, evals, grounding, state) -> Selection` |
| ReferenceSupervisor | Recep | `refine_and_check(selection, cands, state, platform) -> Reference` |
| Controller | Recep | `solve(reference, state, platform, now) -> ControlSequence` |

## Davranış sözleşmesi (her modül garanti eder)
- **StateEstimator:** `last_measurement_time <= time`, kullandığı `SensorFrame`'i `parent_ids`'e yazar.
- **CommandGate:** `now > valid_until`, `solver_status != "ok"` veya çözüm yoksa → `FALLBACK` (loiter).
- **CoverageProjector:** en az 3 köşeli poligon, `visible_fraction` 0–1 arası.
- **SceneInterpreter:** `goal_id`'ler benzersiz ve **aynı görev için çağrılar arasında sabit**. Alt hedeflerin `claim_ids`'i mevcut iddialara işaret eder. `confidence` 0–1 arası.
- **ClaimGrounder:** her iddia için tam bir sonuç, boş olmayan `reason`, kalibre güven 0–1 arası.
- **CandidateGenerator:** adaylar mevcut zamandan (≤1 s) ve konumdan (≤5 m) başlar, `traj_id`'ler benzersiz.
- **CandidateEvaluator:** her aday için bir değerlendirme. Infeasible adayda `first_violation` zorunlu.
- **Selector:** sadece feasible aday seçer (yoksa `None`), `reason` boş olmaz.
- **ReferenceSupervisor:** kabul edilen referansta trajectory var ve ihlal yok. Reddedilende neden yazılı.
- **Controller:** `|roll| <= bank_max`, `0 <= throttle <= 1`, `ref_id` doğru.
