"""Navigation-grade INS with rotation modulation (RINS) and full physical error modelling.

Modules
  earth       WGS-84 geometry, rotation, normal gravity; random gravity disturbance field
  ship        analytic ship trajectory with sea-state wave motion
  rotation    single/dual-axis IMU indexing (rotation modulation) schemes
  truth       exact ideal IMU increments (Gauss-Legendre quadrature of analytic signals)
  imu_model   navigation-grade IMU error model (bias, ARW/VRW, instability, RRW, SF,
              misalignment, g-sensitivity, K2, thermal, quantization, size effect)
  strapdown   high-order two-speed strapdown mechanization (coning, sculling, size effect)
  kalman      31-state error-state Kalman filter (calibration + gravity disturbance states)
  navigator   end-to-end scenario: GNSS-aided alignment then 24 h free inertial
"""
from .navigator import NMI, GravityConfig, NavConfig, NavResult, run

__all__ = ["NMI", "GravityConfig", "NavConfig", "NavResult", "run"]
