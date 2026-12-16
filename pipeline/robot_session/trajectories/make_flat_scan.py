"""Check 4(g) without tools: rock the peg's flat end face on the board and find where it sits flat.

Start: the round peg 4-7 mm above flat board (where posture_session.sh 0 leaves it), roughly upright.
The target goes down 8 mm at 1 mm/s (the tip lands on the board; the z spring + the press hold it there),
the press ramps in, then the orientation (about the tip, base axes) sweeps 0 -> +A -> -A -> 0 about base x,
then the same about base y, slowly; press off; back up to the start. The tip rises r |tilt - flat| as the
face rocks onto its edge: the minimum of the logged tip z against the logged tilt is where the face is flat.

  python3 make_flat_scan.py flat_scan.csv [--amp-deg 2] [--rate-deg-s 0.15]
"""
import argparse, math
p = argparse.ArgumentParser()
p.add_argument("out"); p.add_argument("--amp-deg", type=float, default=2.0)
p.add_argument("--rate-deg-s", type=float, default=0.15); p.add_argument("--descent-mm", type=float, default=8.0)
a = p.parse_args()
rows = [[0.0] + [0.0] * 6 + [0.0]]  # t, dx dy dz rx ry rz, press
def add(dt, dz=None, rx=None, ry=None, press=None):
  last = rows[-1]
  rows.append([last[0] + dt, 0.0, 0.0, last[3] if dz is None else dz, last[4] if rx is None else rx,
               last[5] if ry is None else ry, 0.0, last[7] if press is None else press])
z = -a.descent_mm * 1e-3
add(a.descent_mm / 1.0, dz=z)        # down at 1 mm/s
add(1.0, press=1.0); add(2.0)        # press ramp, settle
A, rate = math.radians(a.amp_deg), math.radians(a.rate_deg_s)
for axis in ("rx", "ry"):
  for target in (A, -A, 0.0):
    cur = rows[-1][4 if axis == "rx" else 5]
    add(abs(target - cur) / rate, **{axis: target})
    add(2.0)                         # dwell at each end
add(1.0, press=0.0)                  # press off
add(a.descent_mm / 2.0, dz=0.0); add(1.0)  # back up at 2 mm/s
with open(a.out, "w") as f:
  f.write("t,dx,dy,dz,rx,ry,rz,press,guard,segment\n")
  for r in rows:
    f.write(f"{r[0]:.3f},{r[1]:.6f},{r[2]:.6f},{r[3]:.6f},{r[4]:.7f},{r[5]:.7f},{r[6]:.6f},{r[7]:.3f},0,0\n")
print(f"{len(rows)} rows, {rows[-1][0]:.0f} s")
