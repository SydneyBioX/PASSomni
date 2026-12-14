from backend.algorithms.common import sensor_key
from backend.algorithms.dashboard_pipeline import run_completed_algorithm


def run_sensor_algorithm(sensor_location, context):
    key = sensor_key(sensor_location)
    return run_completed_algorithm(context, key)
