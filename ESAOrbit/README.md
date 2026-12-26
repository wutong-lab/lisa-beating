# Spacecraft ephemerides

These six plain-text arrays are the ESAOrbit inputs used by the original LISA beating analysis. Each contains 1,721 rows of three Cartesian components. `SCP1.dat` through `SCP3.dat` contain positions in astronomical units. `SCV1.dat` through `SCV3.dat` contain velocities in astronomical units per day.

The [orbit reader](../lisa_beating/_vendor/Triangle/Orbit.py) uses one day between rows and converts positions and velocities to SI units. The separate 10-second time step in the main-text waveform calculation is the signal sampling interval. Keep all six filenames unchanged. The shipped scripts do not require an additional HDF5 orbit file.
