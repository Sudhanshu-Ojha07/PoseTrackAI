"""
utils.py
---------
Utility functions for calculating joint angles and exporting posture data.
Designed to support future integration with fitness or health analytics platforms.
"""

import numpy as np
import json

def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    return 360 - angle if angle > 180.0 else angle

def export_posture_data(counter, stage, output_file="pose_data.json"):
    """Exports data for integration with external platforms."""
    data = {"repetitions": counter, "stage": stage}
    with open(output_file, "w") as f:
        json.dump(data, f, indent=4)
