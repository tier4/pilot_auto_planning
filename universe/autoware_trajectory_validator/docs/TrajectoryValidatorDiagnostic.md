# TrajectoryValidatorDiagnostic

`TrajectoryValidatorDiagnostic` reads the `ValidationReport` array produced by the validator node every cycle, decides how severe the situation is, and publishes a set of named `DiagnosticStatus` values that a downstream diagnostic graph can read to choose a safety action.

---

## Concepts

### RiskLevel

Each filter plugin rates every candidate trajectory and writes one `MetricReport` per (candidate, filter) pair.
The `MetricReport.risk.level` field carries a `RiskLevel` value:

| `MetricReport.risk.level` | Meaning                      |
| ------------------------- | ---------------------------- |
| `SAFE`                    | no concern                   |
| `LOW_CAUTION`             | minor concern, treated as OK |
| `HIGH_CAUTION`            | notable concern              |
| `DANGER`                  | trajectory at risk           |
| `FATAL`                   | critical failure             |

A candidate is feasible when its worst active-filter risk is `HIGH_CAUTION` or lower. `HIGH_CAUTION` therefore remains usable, and a frame rated `HIGH_CAUTION` still fires the matching comfortable statuses.

### Action enum

Internally, `TrajectoryValidatorDiagnostic` works with a four-step `Action` enum.
`convert_risk_level_to_action()` translates a `RiskLevel` into an `Action`:

| `MetricReport.risk.level` | → `Action`    |
| ------------------------- | ------------- |
| `SAFE`                    | `NONE`        |
| `LOW_CAUTION`             | `NONE`        |
| `HIGH_CAUTION`            | `COMFORTABLE` |
| `DANGER`                  | `MODERATE`    |
| `FATAL`                   | `EMERGENCY`   |

**`SAFE` and `LOW_CAUTION` both map to `NONE`.** A candidate whose worst active-filter level is `SAFE` or `LOW_CAUTION` is treated as usable. If any such candidate is present, the frame rating is `NONE` and no filter status fires.

`convert_risk_level_to_action()` in `risk_action.hpp` is the **only** place these constants are named, so updating the scale means editing one function.

### DiagnosticStatus published level

Each `Action` maps to a `DiagnosticStatus` level:

| `Action`      | published level |
| ------------- | --------------- |
| `NONE`        | `OK`            |
| `COMFORTABLE` | `ERROR`         |
| `MODERATE`    | `ERROR`         |
| `EMERGENCY`   | `ERROR`         |

---

## How a cycle works

The class is **stateless across cycles**. Every cycle it recomputes from scratch and re-publishes every tracked status.

```text
ValidationReport[]  (one entry per candidate trajectory)
        │
        ▼
1. If the report list is empty:
   publish no_candidates_diag_status_name at ERROR, unless that name is empty
        │
        ▼
2. Otherwise, for each candidate, the candidate rating is the worst Action among its active filters
        │
        ▼
3. The frame rating is the best (minimum) candidate rating
        │
        ▼
4. If the frame rating is NONE:
   every filter status stays OK
   Otherwise, a filter fires only when its Action equals the frame rating
   on a candidate whose own rating also equals the frame rating.
   Tied best candidates all count.
   The configured_action whose threshold exactly matches that Action is the one that fires.
        │
        ▼
5. Publish ALL preset statuses every cycle:
   - active ones at ERROR
   - inactive and shadow-mode ones at OK
```

**Why publish everything every cycle?** A `DiagnosticStatus` that stops being sent goes stale and the diagnostic graph may interpret the silence as a hardware fault. Sending inactive statuses at `OK` prevents false alarms.

**Why the frame rating?** The diagnostic follows the best candidate the selector can still use. A filter status fires only for filters that sit at that best rating. Mixed rejection is covered by this rule: if every candidate has some active filter at `DANGER` or `FATAL`, the frame rating is at least `MODERATE`, and the filters that match that rating fire. `HIGH_CAUTION` does not reject a candidate, and a frame of `COMFORTABLE` still fires the matching comfortable statuses. There is no separate no-valid-trajectory status.

**`SAFE` / `LOW_CAUTION` vs `DANGER` example.** Two candidates — A has one filter at `LOW_CAUTION`, B has one filter at `DANGER`:

| Candidate | filter_x level | Candidate rating                      |
| --------- | -------------- | ------------------------------------- |
| A         | `LOW_CAUTION`  | `NONE` (`LOW_CAUTION` maps to `NONE`) |
| B         | `DANGER`       | `MODERATE`                            |

The frame rating is `NONE`, the minimum of `NONE` and `MODERATE`. No filter status fires, because candidate A is still usable.

### Candidate rating and frame rating

**Within one candidate — `std::max` (harshest active filter governs)**

The candidate rating is the worst Action among that candidate's active filters. Shadow-filter metrics are skipped. A filter that produces several metrics on the same candidate contributes its worst Action.

| Pattern      | Sequence                                               | Result    |
| ------------ | ------------------------------------------------------ | --------- |
| min only     | NONE                                                   | NONE      |
| max only     | EMERGENCY                                              | EMERGENCY |
| min then max | emplace NONE → `max(NONE, EMERGENCY)` = EMERGENCY      | EMERGENCY |
| max then min | emplace EMERGENCY → `max(EMERGENCY, NONE)` = EMERGENCY | EMERGENCY |

Order does not matter — `std::max` is commutative.

#### Across candidates

The frame rating is the minimum candidate rating.

### Which filter statuses fire

A filter fires when, on some candidate, (1) the candidate's rating equals the frame rating and (2) the filter's own Action on that candidate equals the frame rating.

Tied best candidates all count, so the published set is the union of matching filters across those candidates.

`get_active_statuses` then fires only the configured status whose Action matches exactly. A filter configured for both `MODERATE` and `EMERGENCY` fires only the `MODERATE` status at `MODERATE`, and only the `EMERGENCY` status at `EMERGENCY`.

**Mixed rejection.** Candidate A fails `filter_1` at `DANGER` and passes `filter_2`. Candidate B passes `filter_1` and fails `filter_2` at `DANGER`. Both candidates rate `MODERATE`, so the frame is `MODERATE`. `filter_1` matches on A and `filter_2` matches on B, so both moderate statuses fire.

**Tied best candidates.** Candidate A fails both filters at `DANGER`. Candidate B fails `filter_1` at `DANGER` and passes `filter_2`. Both candidates rate `MODERATE`. `filter_2` is at `MODERATE` on tied candidate A, so its moderate status fires even though candidate B passes `filter_2`.

**Frame action only.** Two candidates both rate `MODERATE`. One of them also has a second filter at `HIGH_CAUTION`. The frame is `MODERATE`, so only the `MODERATE` filter status fires. The `COMFORTABLE` filter stays silent because its Action is below the frame rating.

**`HIGH_CAUTION` best candidate.** The best candidate is `HIGH_CAUTION` on `filter_1`. A worse candidate is `FATAL` on `filter_2`. The frame is `COMFORTABLE`, so only `filter_1`'s comfortable status fires. `filter_2` stays silent.

**All candidates `FATAL` on different filters.** Each candidate is `FATAL` on a different filter. The frame is `EMERGENCY`, and each filter is at `EMERGENCY` on its tied best candidate, so both emergency statuses fire.

### No candidate trajectories

When the `ValidationReport` array is empty, the generator produced no candidates. The class publishes `no_candidates_diag_status_name` at `ERROR`. The default name is `trajectory_validator_no_candidate_trajectory`. An empty name is not registered, and that cycle publishes nothing for this path.

This is the only status besides the per-filter statuses. A non-empty report list never uses `no_candidates_diag_status_name`. If every candidate has some active filter at `DANGER` or `FATAL`, the frame-rating rule fires the matching filter statuses instead.

### Shadow-mode filters

Filters loaded via `shadow_mode_filter_names` are excluded from the Action aggregation entirely. Their `MetricReport` entries still appear in the published `ValidationReportArray` topic (for debug), but they do not influence the candidate rating or the frame rating. Their configured_action status names are published at `OK` every cycle.

The wrapper identifies shadow filters by calling `plugin->get_name()` on plugins with `is_shadow_mode() == true` and passing the resulting names as `active_filter_names` to the class. Any filter name **not** in `active_filter_names` is treated as shadow.

---

## Configured actions parameter

The mapping from `(filter_name, Action)` to a status name is configured in:

```text
config/trajectory_validator_diagnostic.param.yaml
```

```yaml
/**:
  ros__parameters:
    configured_actions:
      - uncrossable_boundary_departure_filter:moderate:trajectory_validator_uncrossable_boundary_departure_danger
    no_candidates_diag_status_name: trajectory_validator_no_candidate_trajectory
```

Each configured_actions entry is a colon-separated triple:

```text
<filter_name>:<action>:<diagnostic_status_name>
```

| Field                    | Description                                                                                                  |
| ------------------------ | ------------------------------------------------------------------------------------------------------------ |
| `filter_name`            | the name returned by `plugin->get_name()` — lowercase snake_case                                             |
| `action`                 | one of `none`, `comfortable`, `moderate`, `emergency`                                                        |
| `diagnostic_status_name` | the name published in `DiagnosticStatus.name` (without the node-name prefix added by `DiagnosticsInterface`) |

The class creates one `DiagnosticsInterface` publisher for each distinct `diagnostic_status_name` found in the configured_actions, plus one for `no_candidates_diag_status_name` when that name is non-empty. This preset is built once at startup and never changes at runtime.

### Finding the filter name

The filter name is what `plugin->get_name()` returns, **not** the plugin class name used in `filter_names` / `shadow_mode_filter_names`. The two differ in naming convention:

| Parameter value                                | `get_name()` value                        |
| ---------------------------------------------- | ----------------------------------------- |
| `"safety::UncrossableBoundaryDepartureFilter"` | `"uncrossable_boundary_departure_filter"` |

To find the filter name for any plugin, either check its `get_name()` implementation or run the node and look at the `ValidationReportArray` topic — the `validator_name` field in each `MetricReport` is the filter name.

---

## How to add a new diagnostic

**Step 1 — identify the filter name and the action level.**

Run the node (or check the plugin source) to find the filter name. Decide which `Action` level should fire the new status.

**Step 2 — choose a diagnostic status name.**

Pick a descriptive name that the diagnostic graph will reference. Convention: `trajectory_validator_<filter>_<tier>`, e.g. `trajectory_validator_collision_check_danger`.

**Step 3 — add a line to `trajectory_validator_diagnostic.param.yaml`.**

```yaml
/**:
  ros__parameters:
    configured_actions:
      - uncrossable_boundary_departure_filter:moderate:trajectory_validator_uncrossable_boundary_departure_danger
      - collision_check_filter:moderate:trajectory_validator_collision_check_danger
```

No code change is needed. The class reads `configured_actions` at startup and creates the publisher automatically.

**Step 4 — wire the new name in the diagnostic graph.**

The full status name seen on `/diagnostics` is `"<node_name>: <diagnostic_status_name>"`. Add a node in the diagnostic graph that listens to this full name and maps it to the intended safety action.

---

## Data-flow diagram

```text
filter plugins
    │  MetricReport { validator_name, risk.level }
    ▼
ValidationReport[]  ──────────────────────────────────────────────┐
    │                                                              │
    │  TrajectoryValidatorDiagnostic.update_and_publish()          │  (published as
    │                                                              │   ValidationReportArray
    │  1. if the report list is empty, fire                        │   topic — unaffected
    │     no_candidates_diag_status_name                           │   by this class)
    │  2. compute each candidate rating: worst Action per          │
    │     active filter (skip shadow filters)                      │
    │  3. frame rating = best candidate rating                     │
    │  4. if the frame rating is not NONE, fire each filter        │
    │     whose Action equals the frame rating on a best           │
    │     candidate                                                │
    │  5. publish all statuses (triggered at ERROR, rest at OK)    │
    │                                                              │
    ▼                                                              │
/diagnostics  ◄────────────────────────────────────────────────────┘
    │
    ▼
diagnostic graph → chooses safety action (comfortable / moderate / emergency stop)
```

The validator report published on the ROS topic is **not modified** by this class — it always reflects what every plugin (including shadow-mode ones) produced. The diagnostic only looks at the report; it does not filter it.
