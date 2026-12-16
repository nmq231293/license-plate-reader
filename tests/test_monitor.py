from src.monitor import Monitor


def test_alert_needs_enough_requests_and_errors():
    monitor = Monitor(max_error_rate=0.1, min_requests=10)
    monitor.record(0.1, error="ValueError")
    assert not monitor.alert  # too few requests
    for _ in range(9):
        monitor.record(0.1, [0.9])
    assert not monitor.alert  # exactly 10% errors
    monitor.record(0.1, error="ValueError")
    assert monitor.alert
    assert "High error rate" in monitor.summary()


def test_old_requests_are_forgotten():
    monitor = Monitor(window=5)
    monitor.record(0.1, error="ValueError")
    for _ in range(5):
        monitor.record(0.2, [])
    assert monitor.error_rate == 0
    assert "no plate found 100%" in monitor.summary()
