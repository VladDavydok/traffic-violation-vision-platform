# Testing

This repository has three test layers:

- Fast Python unit tests for detector helper logic.
- Docker-backed API integration tests for the dashboard flow.
- Dataset and benchmark scripts that write CSV/JSON reports for diploma evaluation.

The tests compute real outputs from the code under test. They do not claim accuracy thresholds; reports contain the measured values only.

## Install Test Dependencies

Use the same environment that already runs the detector, then install only the test tooling:

```powershell
python -m pip install -r requirements-test.txt
```

`requirements-test.txt` intentionally does not install OpenCV or NumPy. Those are production detector dependencies, and reinstalling them from a test requirements file can break `cv2` or `supervision`.

If `cv2` was accidentally overwritten and the detector fails with `AttributeError: module 'cv2' has no attribute 'FONT_HERSHEY_SIMPLEX'`, repair the active environment with one OpenCV package only:

```powershell
python -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python
python -m pip install opencv-contrib-python==4.10.0.84
```

Then verify:

```powershell
python -c "import cv2; print(cv2.__version__); print(hasattr(cv2, 'FONT_HERSHEY_SIMPLEX'))"
```

The expected second line is `True`.

## Fast Unit Tests

These do not require GPU, CARLA, YOLO model downloads, EasyOCR, or Tesseract. OCR and external services are mocked or avoided.

```powershell
python -m pytest tests/python -q --json-report --json-report-file=reports/unit-tests.json --junitxml=reports/unit-tests.xml
```

Covered modules:

- `detector/red_light_violation.py`
- `detector/oncoming_violation.py`
- `detector/plate_ocr.py`
- `detector/camera_verification.py`
- manifest creation helpers in `detector/violation_detector_client.py`

## API Integration Tests

Start the Docker stack:

```powershell
docker compose up -d --build
```

Then run:

```powershell
python -m pytest tests/integration -q --json-report --json-report-file=reports/integration-tests.json --junitxml=reports/integration-tests.xml
```

Defaults match `.env.api.example`:

- `DASHBOARD_API_URL=http://127.0.0.1:8081`
- `BOOTSTRAP_ADMIN_USERNAME=admin`
- `BOOTSTRAP_ADMIN_PASSWORD=admin123`
- `INGEST_SHARED_TOKEN=ingest-dev-token`
- `EVIDENCE_HMAC_KEY=evidence-dev-secret`
- `DASHBOARD_KEY_PART=dashboard-secret-part`

If your `.env.api` differs, set test-only environment variables before running:

```powershell
$env:DASHBOARD_API_URL="http://127.0.0.1:8081"
$env:DASHBOARD_TEST_ADMIN_USERNAME="admin"
$env:DASHBOARD_TEST_ADMIN_PASSWORD="your-test-password"
$env:DASHBOARD_TEST_INGEST_TOKEN="your-test-ingest-token"
$env:DASHBOARD_TEST_EVIDENCE_HMAC_KEY="your-test-hmac-key"
$env:DASHBOARD_TEST_KEY_PART="your-dashboard-key-part"
python -m pytest tests/integration -q
```

The integration tests use unique `pytest_...` case IDs, so they do not need to wipe the database. They verify:

- unauthenticated operator endpoints return `401`
- admin login works
- `/api/cases/upsert` accepts a valid manifest
- `/api/cases/:caseId/media` accepts JSON base64 media with matching SHA-256/HMAC
- case listing shows `pending_review`
- review confirmation and manual plate correction work
- re-ingest does not overwrite `confirmed`
- tampered media is rejected
- camera registration/listing works

### Requests Dependency Warning

If pytest prints a warning like this:

```text
RequestsDependencyWarning: urllib3 (...) or chardet (...)/charset_normalizer (...) doesn't match a supported version
```

it means the installed `requests` package sees dependency versions outside the range it was tested with. This is a warning, not a failed test. When the run ends with `2 passed`, the integration tests passed successfully.

To remove the warning, reinstall the test dependencies in the active environment:

```powershell
python -m pip install --upgrade --force-reinstall -r requirements-test.txt
```

## E2E Dataset Tests

Create a dataset directory:

```text
dataset/
  ground_truth.csv
  clip_001.mp4
  clip_002.mp4
```

`ground_truth.csv` must contain:

```csv
clip,expected_violation_type,expected_plate,lighting_condition,notes
clip_001.mp4,red_light,AB1234CD,day,example
clip_002.mp4,none,,day,no violation
```

A template is available at `tests/e2e/ground_truth.template.csv`.

### How To Build The E2E Dataset

1. Create a separate dataset folder, for example:

```powershell
mkdir dataset_e2e
```

2. Add short video clips in `.mp4` format. Recommended clip length is 5-20 seconds. Keep clips short enough that test runs are practical, but long enough for the detector to see the approach, violation moment, and a few frames after it.

Good first dataset structure:

```text
dataset_e2e/
  ground_truth.csv
  red_light_001.mp4
  red_light_002.mp4
  oncoming_001.mp4
  negative_001.mp4
```

3. Include at least three scenario groups:

- `red_light`: vehicle crosses the stop line while the traffic light is red.
- `oncoming_lane`: vehicle drives in the oncoming lane / wrong side of the double-yellow center line.
- `none`: no violation. These negative examples are important because they reveal false positives.

4. For each clip, decide the ground truth manually before running the detector. Do not use detector output as the label. Watch the clip and record:

- exact expected violation type: `red_light`, `oncoming_lane`, or `none`
- expected plate text if the plate is visible
- lighting condition: for example `day`, `night`, `rain`, `fog`, `dusk`, `shadow`
- notes: anything relevant, such as `plate partially occluded`, `vehicle far away`, `wet road`

5. Create `ground_truth.csv` in the dataset folder. Example:

```csv
clip,expected_violation_type,expected_plate,lighting_condition,notes
red_light_001.mp4,red_light,AB1234CD,day,clear red-light violation
red_light_002.mp4,red_light,AA0001BB,night,plate visible only near end
oncoming_001.mp4,oncoming_lane,BC5678EA,day,vehicle crosses double yellow line
negative_001.mp4,none,,day,normal driving with no violation
```

6. Keep the `clip` value exactly equal to the video filename. The runner looks for each file relative to the dataset directory.

7. Use consistent plate formatting. Recommended format is uppercase letters and digits without spaces or hyphens, for example `AB1234CD`. If no plate is visible or no violation is expected, leave `expected_plate` empty.

8. Start with a small balanced dataset:

- 3-5 red-light clips
- 3-5 oncoming-lane clips
- 3-5 negative clips

Then expand it with difficult cases:

- night / low light
- rain / fog / shadows
- partially visible plates
- far vehicles
- multiple vehicles in one frame
- borderline cases where the vehicle stops near the line but does not cross

9. Before running the full E2E test, verify that one clip can be published over ZMQ:

```powershell
python scripts/zmq_video_publisher.py .\dataset_e2e\red_light_001.mp4 --address tcp://127.0.0.1:5555
```

Run this while the detector is subscribed to the same `ZMQ_SUB_ADDRESS`.

10. Run the full dataset:

```powershell
python scripts/run_e2e_dataset.py .\dataset_e2e --cases-dir .\violations\cases --reports-dir .\reports --zmq-address tcp://127.0.0.1:5555
```

11. After the run, inspect:

- `reports/test_results.csv`: one row per clip, with expected vs predicted values.
- `reports/summary.json`: precision, recall, F1, OCR exact accuracy, and OCR character accuracy.

12. For diploma reporting, copy actual values from the generated reports. Do not write that the model reached a threshold unless the report really shows it.

Because the detector currently reads ZMQ instead of video files directly, the runner publishes each clip over ZMQ using `scripts/zmq_video_publisher.py`.

Run with an already-running detector:

```powershell
python scripts/run_e2e_dataset.py .\dataset --cases-dir .\violations\cases --reports-dir .\reports --zmq-address tcp://127.0.0.1:5555
```

Or let the runner start the detector:

```powershell
python scripts/run_e2e_dataset.py .\dataset --detector-command "python detector/violation_detector_client.py" --cases-dir .\violations\cases --reports-dir .\reports
```

Outputs:

- `reports/test_results.csv`
- `reports/summary.json`

The CSV includes:

```text
clip, expected_violation_type, predicted_violation_type, expected_plate,
predicted_plate, tp, fp, fn, exact_plate_match, char_accuracy,
processing_fps, case_latency_ms
```

The summary JSON includes precision, recall, F1 by violation type and OCR exact/character accuracy.

## Performance Report

Measure clip decode/JPEG throughput:

```powershell
python scripts/benchmark_detector.py --clip .\dataset\clip_001.mp4 --max-frames 300 --reports-dir .\reports
```

Measure API upload timings against Docker:

```powershell
python scripts/benchmark_detector.py --api-base-url http://127.0.0.1:8081 --api-upload-count 5 --reports-dir .\reports
```

Outputs:

- `reports/performance.json`
- `reports/performance.csv`

Metrics:

- average FPS when `--clip` is supplied
- p50/p95 frame processing time when `--clip` is supplied
- p50/p95 API upload time when `--api-upload-count` is supplied
- p50/p95 API health availability check after upload
- CPU percent if `psutil` is installed
- GPU usage is recorded as `not_measured` unless a future GPU probe is added

## Test Categories

- Fast: `tests/python`
- Docker required: `tests/integration`
- Slow/video dependent: `scripts/run_e2e_dataset.py`
- GPU/CARLA dependent: full detector runs with real YOLO/CARLA streams

## Limitations

- Unit tests intentionally do not load YOLO, EasyOCR, Tesseract, ONNX Runtime, or CARLA.
- E2E accuracy depends on the supplied clips and detector configuration.
- The detector has no direct video-file input path, so E2E uses a ZMQ publisher adapter.
- Performance benchmarking measures available paths honestly; unavailable CPU/GPU metrics are marked `not_measured`.
