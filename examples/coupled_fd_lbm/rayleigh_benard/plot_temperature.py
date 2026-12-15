"""Render the temperature of one output step of rayleigh_benard.i.

usage: python plot_temperature.py rayleigh_benard.xmf STEP out.png
STEP indexes the output steps in the file (negative counts from the end, -1 the last). Needs
numpy, h5py and matplotlib. The XDMF file of a parallel run holds one block per rank; they are
stitched into the full grid.
"""

import os
import sys
import xml.etree.ElementTree as ET

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

xmf, index, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
base = os.path.dirname(os.path.abspath(xmf))

domain = ET.parse(xmf).getroot().find("Domain")
ny, nx = [int(v) - 1 for v in domain.find("Topology").get("Dimensions").split()]
steps = domain.find("Grid").findall("Grid")
step = steps[index]

T = np.full((ny, nx), np.nan)
# a parallel run has a spatial collection of rank blocks, a serial one a single grid
for block in step.findall("Grid") or [step]:
    geometry = block.find("Geometry")
    origin = geometry.findall("DataItem")[0].text if geometry is not None else "0 0"
    oy, ox = [int(float(v)) for v in origin.split()]
    for attribute in block.findall("Attribute"):
        if attribute.get("Name") != "T":
            continue
        item = attribute.find("DataItem")
        by, bx = [int(v) for v in item.get("Dimensions").split()]
        name, dataset = item.text.strip().split(":")
        with h5py.File(os.path.join(base, name), "r") as h5:
            T[oy : oy + by, ox : ox + bx] = h5[dataset][...].reshape(by, bx)

height = 3.2
fig = plt.figure(figsize=(height * nx / ny, height), dpi=200)
ax = fig.add_axes([0, 0, 1, 1])
ax.imshow(T, origin="lower", cmap="jet", vmin=-0.5, vmax=0.5, interpolation="bilinear")
ax.set_axis_off()
fig.savefig(out)
print(f"step {index} of {len(steps)} (t = {step.find('Time').get('Value')}) -> {out}")
