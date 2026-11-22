# Industry use case and requirements

## Use case
A municipal corporation (example: Dehradun Municipal Corporation / Smart City SPV) runs a fleet of
garbage trucks and buses with dash-cams. Today potholes are found through citizen complaints and
periodic manual surveys, so repairs are reactive and the worst roads before the monsoon are not known
in time. The system turns routine dash-cam footage into a ranked, geotagged repair list.

## Stakeholders and needs → measurable requirements

| Stakeholder | Need | Measurable requirement | Acceptance test (config key) |
|---|---|---|---|
| Road maintenance engineer | Find real defects, few false alarms | Detection mAP@0.5 ≥ 0.50 on held-out images | `accept.map50` (critical) |
| Engineer / contractor | Know how bad each defect is | Severity macro-F1 ≥ 0.55 (low / medium / high, missed = wrong) | `accept.severity_f1` (critical) |
| Estimator | Outline of damaged area for material quantity | Segmentation mIoU ≥ 0.45 | `accept.seg_miou` |
| Field crew | Find the defect on the ground | Median geotag error ≤ 6 m | `accept.geotag_median_m` |
| IT / fleet ops | Runs on a CPU edge box in the vehicle or a ward server | p95 latency ≤ 400 ms per frame on CPU; model ≤ 150 MB | `accept.latency_p95_ms` |
| Operations | Works in rain, night, blur, cheap cameras | worst mAP drop under 5 corruptions ≤ 25 % | `accept.robust_max_drop` |
| Commissioner / planners | Spend budget where it matters most | Ranked segment list with forecast (+6 months) and priority bands | `rank` command output |
| Citizens / auditors | Fair, explainable decisions | Every ticket shows image, box, mask, severity basis and location; human confirms P1 | report + GUI |

Critical tests must pass for any deployment. Verdict rule (implemented in `Main.goNoGo`):
**GO** = all pass; **CONDITIONAL GO** = critical pass and at most 2 non-critical fail (decision support with
human confirmation only); otherwise **NO-GO**.

## Deployment constraints
* CPU-only inference (no GPU in vehicles); Java 17 runtime; ONNX Runtime; offline operation, results
  synced when the vehicle returns to depot.
* Images may contain faces and number plates → process on device, store only defect crops +
  coordinates, blur/strip before any public release (not implemented here; see responsible use).
* GPS from consumer receivers: 3–5 m typical, worse in urban canyons.
* Indian monsoon (Jun–Sep) drives deterioration → forecasts must be seasonal.

## Out of scope
Pothole depth (needs stereo/LiDAR), automatic work-order closure, contractor penalties.
