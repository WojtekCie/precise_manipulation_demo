"""In-air tilt dither for check 4(g): the TCP (peg tip) target circles its start orientation, base axes.
hold 3 s; per amplitude: ramp 1.5 s, 8 s at full amplitude, ramp down 1.5 s, hold 3 s. Circle at 1.3 Hz
(= base_primitive dither_hz 1 x 1.3). Rows every 10 ms; press 0, guard 0, segment 0."""
import math, sys
f = 1.3; dt = 0.01
rows = [(0.0, 0.0, 0.0)]
t = 0.0
def hold(s):
  global t
  t += s; rows.append((t, 0.0, 0.0))
def circle(amp_deg, ramp=1.5, full=8.0):
  global t
  a = math.radians(amp_deg); t0 = t; T = 2 * ramp + full
  n = int(round(T / dt))
  for i in range(1, n + 1):
    tt = i * dt
    g = min(1.0, tt / ramp, (T - tt) / ramp)
    g = 0.5 - 0.5 * math.cos(math.pi * max(0.0, g))  # smooth ramp
    w = 2 * math.pi * f * tt
    rows.append((t0 + tt, g * a * math.sin(w), g * a * math.cos(w)))
  t = t0 + T
hold(3.0)
for amp in (0.5, 0.8):
  circle(amp); hold(3.0)
with open(sys.argv[1], "w") as fh:
  fh.write("t,dx,dy,dz,rx,ry,rz,press,guard,segment\n")
  for (tt, rx, ry) in rows:
    fh.write(f"{tt:.3f},0,0,0,{rx:.7f},{ry:.7f},0,0,0,0\n")
print(len(rows), "rows,", round(t, 1), "s")
