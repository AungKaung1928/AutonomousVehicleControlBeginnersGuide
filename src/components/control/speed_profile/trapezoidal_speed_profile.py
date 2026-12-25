"""
trapezoidal_speed_profile.py

Author: Shisato Yano
"""

from math import sqrt


class TrapezoidalSpeedProfile:
    """
    Speed profile class using trapezoidal input
    """

    def __init__(self, max_spd_mps, max_accel_mps2, distance_m):
        """
        Constructor
        max_spd_mps: Maximum speed[m/s]
        max_accel_mps2: Maximum acceleration/deceleration[m/s2]
        distance_m: Course distance[m]
        """
        
        if distance_m < 0.0:
            raise ValueError(f"distance_m must not be negative: {distance_m}")

        self.max_spd_mps = max_spd_mps
        self.max_accel_mps2 = max_accel_mps2
        self.distance_m = distance_m

        # Peak speed of the profile. If the distance is too short to reach
        # max_spd_mps and stop again, the profile is a triangle: accelerate
        # over half the distance and decelerate over the other half, so
        # peak^2 / accel = distance.
        self.peak_spd_mps = min(self.max_spd_mps, sqrt(self.max_accel_mps2 * self.distance_m))

        self.accel_time_s = self.peak_spd_mps / self.max_accel_mps2
        self.decel_time_s = self.accel_time_s

        accel_dist_m = self.peak_spd_mps * self.accel_time_s / 2
        decel_dist_m = self.peak_spd_mps * self.decel_time_s / 2
        if self.peak_spd_mps > 0.0:
            self.const_time_s = max(0.0, (self.distance_m - accel_dist_m - decel_dist_m) / self.peak_spd_mps)
        else:
            self.const_time_s = 0.0

        self.target_speed_mps = 0.0

    def decide_target_speed_mps(self, elapsed_time_sec, delta_time_sec):
        """
        Public function to decide target speed[m/s]
        elapsed_time_sec: Elapsed time[sec], counted by controller module
        delta_time_sec: Delta time per cycle to update speed[sec]
        Return decided target speed[m/s]
        """
        
        if elapsed_time_sec <= self.accel_time_s:
            self.target_speed_mps += self.max_accel_mps2 * delta_time_sec
            if self.target_speed_mps >= self.peak_spd_mps:
                self.target_speed_mps = self.peak_spd_mps
        elif self.accel_time_s < elapsed_time_sec <= (self.accel_time_s + self.const_time_s):
            self.target_speed_mps = self.peak_spd_mps
        else:
            self.target_speed_mps -= self.max_accel_mps2 * delta_time_sec
            if self.target_speed_mps <= 0.0:
                self.target_speed_mps = 0.0
        return self.target_speed_mps
