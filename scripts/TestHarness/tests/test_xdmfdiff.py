# *                    DO NOT MODIFY THIS HEADER
# *            Marlin, a Fourier spectral solver for MOOSE
# *
# *            Copyright 2024 Battelle Energy Alliance, LLC
# *                        ALL RIGHTS RESERVED
# *
# *        Licensed under LGPL 2.1, please see LICENSE for details
# *             https://www.gnu.org/licenses/lgpl-2.1.html

"""
Tests for scripts/xdmfdiff.py on synthetic XDMFTensorOutput style files.

The files written here mirror the layout XDMFTensorOutput produces: a single uniform
grid per time step for a serial run, and a spatial collection of per rank uniform
grids (one HDF5 file per rank) for a parallel run. Node centered attributes of a
parallel run hold n_local+1 nodes per axis, so that neighboring ranks share one node
layer and the last layer is the periodic image of the first one.
"""

import contextlib
import io
import itertools
import os
import subprocess
import sys
import tempfile
import unittest

import h5py
import numpy as np

SCRIPT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SCRIPT = os.path.join(SCRIPT_DIR, "xdmfdiff.py")
sys.path.insert(0, SCRIPT_DIR)

import xdmfdiff

XYZ = "xyz"
TIMES = (0.02, 0.04)


def splits(n, parts):
    """Split n cells into contiguous (begin, end) chunks, uneven if n % parts != 0."""
    bounds = [(n * p) // parts for p in range(parts + 1)]
    return list(zip(bounds[:-1], bounds[1:]))


def analytic_fields(n, step):
    """
    Cell and node centered fields on a grid with n cells per axis (domain axis order).
    Returns two dicts mapping attribute names to arrays with shapes n and n+1.
    """
    dim = len(n)
    cell_idx = np.meshgrid(*[np.arange(m) for m in n], indexing="ij")
    node_idx = np.meshgrid(*[np.arange(m + 1) for m in n], indexing="ij")

    def wave(idx, phase):
        value = np.zeros(idx[0].shape)
        for d in range(dim):
            value = value + np.sin(2.0 * np.pi * (d + 1) * idx[d] / n[d] + phase + d)
        return value * (1.0 + step)

    cell = {"sV": wave(cell_idx, 0.3)}
    for c in range(dim * dim):
        cell[f"F_{c}"] = wave(cell_idx, 0.1 * c) + (c % (dim + 1) == 0)
    # periodic fluctuation plus an affine part, as for a displacement field
    node = {}
    for c in range(dim):
        node[f"disp_{XYZ[c]}"] = wave(node_idx, 0.7 * c) + 0.01 * node_idx[c]
    return cell, node


def write_series(
    directory,
    base,
    n,
    procs=None,
    transpose=False,
    spacing=None,
    cell_names=None,
    node_names=None,
    node_layers=1,
    modify=None,
):
    """
    Write an XDMF/HDF5 series like XDMFTensorOutput does and return the .xmf path.

    n          cells per axis (domain axis order)
    procs      None for a serial file, or the number of ranks along each axis
    transpose  write the axes in reversed order, like the transpose option
    node_layers extra node layers per rank block (1 is what the writer does)
    modify     callback(rank, step, center, name, block) -> block, for corrupting data
    """
    dim = len(n)
    spacing = spacing or [0.19635 * (d + 1) for d in range(dim)]
    axes = list(reversed(range(dim))) if transpose else list(range(dim))
    geometry_type = "ORIGIN_" + "".join("D" + XYZ[d].upper() for d in range(dim))
    topology_type = f"{dim}DCoRectMesh"

    def fmt(values):
        return " ".join(f"{v:.6g}" for v in values)

    def mapped(values):
        return [values[a] for a in axes]

    def geometry(origin, indent):
        return (
            f'{indent}<Geometry Type="{geometry_type}">\n'
            f'{indent}\t<DataItem Format="XML" Dimensions="{dim}">{fmt(origin)}</DataItem>\n'
            f'{indent}\t<DataItem Format="XML" Dimensions="{dim}">{fmt(mapped(spacing))}</DataItem>\n'
            f"{indent}</Geometry>\n"
        )

    if procs is None:
        ranks = [tuple((0, m) for m in n)]
    else:
        ranks = list(itertools.product(*[splits(n[d], procs[d]) for d in range(dim)]))

    def h5name(rank):
        return f"{base}.h5" if procs is None else f"{base}.rank{rank:04d}.h5"

    handles = [
        h5py.File(os.path.join(directory, h5name(r)), "w") for r in range(len(ranks))
    ]

    xmf = '<?xml version="1.0"?>\n'
    xmf += (
        '<Xdmf xmlns:xi="http://www.w3.org/2003/XInclude" Version="2.2">\n\t<Domain>\n'
    )
    xmf += f'\t\t<Topology TopologyType="{topology_type}" Dimensions="{fmt(mapped([m + 1 for m in n]))}" />\n'
    xmf += geometry([0.0] * dim, "\t\t")
    xmf += (
        '\t\t<Grid Name="TimeSeries" GridType="Collection" CollectionType="Temporal">\n'
    )

    for step, time in enumerate(TIMES):
        cell, node = analytic_fields(n, step)
        if cell_names is not None:
            cell = {name: cell[name] for name in cell_names}
        if node_names is not None:
            node = {name: node[name] for name in node_names}

        if procs is None:
            xmf += f'\t\t\t<Grid Name="T{step}" GridType="Uniform">\n'
            xmf += f'\t\t\t\t<Time Value="{time}" />\n'
            xmf += (
                '\t\t\t\t<xi:include xpointer="xpointer(//Xdmf/Domain/Topology)" />\n'
            )
            xmf += (
                '\t\t\t\t<xi:include xpointer="xpointer(//Xdmf/Domain/Geometry)" />\n'
            )
        else:
            xmf += f'\t\t\t<Grid Name="T{step}" GridType="Collection" CollectionType="Spatial">\n'
            xmf += f'\t\t\t\t<Time Value="{time}" />\n'

        for rank, bounds in enumerate(ranks):
            indent = "\t\t\t\t"
            if procs is not None:
                indent += "\t"
                nodes = [e - b + 1 for b, e in bounds]
                origin = [b * spacing[d] for d, (b, e) in enumerate(bounds)]
                xmf += f'\t\t\t\t<Grid Name="Rank{rank}" GridType="Uniform">\n'
                xmf += f'{indent}<Topology TopologyType="{topology_type}" Dimensions="{fmt(mapped(nodes))}" />\n'
                xmf += geometry(mapped(origin), indent)

            for center, fields, extra in (
                ("Cell", cell, 0),
                ("Node", node, node_layers),
            ):
                for name in sorted(fields):
                    block = fields[name][
                        tuple(slice(b, e + extra) for b, e in bounds)
                    ].copy()
                    if modify is not None:
                        block = modify(rank, step, center, name, block)
                    block = np.ascontiguousarray(np.transpose(block, axes))
                    handles[rank].create_dataset(f"{name}.{step}", data=block)
                    xmf += f'{indent}<Attribute Name="{name}" Center="{center}">\n'
                    xmf += (
                        f'{indent}\t<DataItem DataType="Float" Dimensions="{fmt(block.shape)}" '
                        f'Format="HDF">{h5name(rank)}:/{name}.{step}</DataItem>\n'
                    )
                    xmf += f"{indent}</Attribute>\n"

            if procs is not None:
                xmf += "\t\t\t\t</Grid>\n"
        xmf += "\t\t\t</Grid>\n"

    xmf += "\t\t</Grid>\n\t</Domain>\n</Xdmf>\n"
    for handle in handles:
        handle.close()
    path = os.path.join(directory, base + ".xmf")
    with open(path, "w") as stream:
        stream.write(xmf)
    return path


class TestXDMFDiff(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def compare(self, file_a, file_b, centers=("Cell", "Node"), **kwargs):
        """Run the comparison in process, return (has_diff, output)."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            has_diff = xdmfdiff.compare_series(
                file_a, file_b, None, centers=centers, **kwargs
            )
        return has_diff, out.getvalue()

    def assertSame(self, file_a, file_b, **kwargs):
        has_diff, out = self.compare(file_a, file_b, **kwargs)
        self.assertFalse(has_diff, out)

    def assertDiffers(self, file_a, file_b, regex, **kwargs):
        has_diff, out = self.compare(file_a, file_b, **kwargs)
        self.assertTrue(has_diff, out)
        self.assertRegex(out, regex)
        return out

    def testLoadedNodeData(self):
        """Merged per rank node blocks reproduce the global node array exactly."""
        n = (7, 5)
        path = write_series(self.dir, "par", n, procs=(3, 2))
        series = xdmfdiff.XdmfSeries(path)
        try:
            for step in range(len(TIMES)):
                snap = series.load_snapshot(step_index=step)
                cell, node = analytic_fields(n, step)
                self.assertEqual(sorted(snap.cell_fields), sorted(cell))
                self.assertEqual(sorted(snap.node_fields), sorted(node))
                for name, values in cell.items():
                    np.testing.assert_array_equal(snap.cell_fields[name], values)
                for name, values in node.items():
                    np.testing.assert_array_equal(snap.node_fields[name], values)
                    count, max_abs, _, _ = snap.node_overlaps[name]
                    # 2 interior layers of 6 nodes and 1 interior layer of 8 nodes cross
                    # in 2 nodes, which four ranks write (three repeated writes each)
                    self.assertEqual(count, (2 * 6 + 8 - 2) + 2 * 2)
                    self.assertEqual(max_abs, 0.0)
        finally:
            series.close()

    def testSerialVsParallel2D(self):
        n = (32, 9)
        serial = write_series(self.dir, "serial", n)
        self.assertSame(serial, serial)
        for procs in ((2, 1), (3, 1), (5, 1), (1, 2), (3, 2)):
            with self.subTest(procs=procs):
                par = write_series(self.dir, "par%d%d" % procs, n, procs=procs)
                self.assertSame(serial, par)
                self.assertSame(par, serial)
                for centers in (("Cell",), ("Node",)):
                    self.assertSame(serial, par, centers=centers)

    def testSerialVsParallel3D(self):
        n = (8, 7, 5)
        serial = write_series(self.dir, "serial", n)
        for procs in ((3, 1, 1), (1, 1, 2), (3, 2, 1), (2, 1, 3), (2, 3, 2)):
            with self.subTest(procs=procs):
                par = write_series(self.dir, "par%d%d%d" % procs, n, procs=procs)
                self.assertSame(serial, par)
                self.assertSame(serial, par, step_index=1)
                self.assertSame(serial, par, time_value=TIMES[0])

    def testParallelVsParallel(self):
        n = (8, 7, 5)
        slab = write_series(self.dir, "slab", n, procs=(3, 1, 1))
        pencil = write_series(self.dir, "pencil", n, procs=(2, 4, 1))
        many = write_series(self.dir, "many", n, procs=(8, 1, 1))
        self.assertSame(slab, pencil)
        self.assertSame(pencil, many)
        self.assertSame(many, slab)

    def testMoreRanksThanCells(self):
        """Ranks without any cells along an axis still write a single node layer."""
        n = (3, 4)
        serial = write_series(self.dir, "serial", n)
        par = write_series(self.dir, "par", n, procs=(5, 1))
        self.assertSame(serial, par)

    def testTransposed(self):
        for n, procs in (((6, 9), (3, 1)), ((6, 5, 4), (2, 3, 1))):
            with self.subTest(n=n):
                tag = str(len(n))
                serial = write_series(self.dir, "serial" + tag, n, transpose=True)
                par = write_series(
                    self.dir, "par" + tag, n, procs=procs, transpose=True
                )
                self.assertSame(serial, par)
                # the transposed and untransposed layouts are different meshes
                plain = write_series(self.dir, "plain" + tag, n, procs=procs)
                with self.assertRaisesRegex(RuntimeError, "Topology dimensions differ"):
                    self.compare(serial, plain)

    def testInconsistentSharedLayer(self):
        """Two ranks disagreeing on a shared node layer are reported."""
        n = (9, 6)
        serial = write_series(self.dir, "serial", n)

        def make(base, delta):
            def modify(rank, step, center, name, block):
                # first node layer of the second rank, shared with the first rank
                if rank == 1 and step == 1 and name == "disp_y":
                    block[0, 2] += delta
                return block

            return write_series(self.dir, base, n, procs=(3, 1), modify=modify)

        bad = make("bad", 1e-3)
        regex = (
            r"t=0\.04: point field 'disp_y' in .*bad\.xmf: inconsistent values on nodes "
            r"shared between grids \(worst at node \(3, 2\), rewritten by grid 'TimeSeries/T1/Rank1'\): "
            r"max_abs=1\.0000\d\de-03"
        )
        out = self.assertDiffers(serial, bad, regex)
        self.assertNotIn("disp_x", out)
        self.assertNotIn("t=0.02", out)
        self.assertDiffers(bad, serial, regex)
        self.assertDiffers(bad, bad, regex)
        self.assertDiffers(serial, bad, regex, centers=("Node",))
        self.assertDiffers(serial, bad, regex, step_index=1)
        # cell data is unaffected, and so is the other time step
        self.assertSame(serial, bad, centers=("Cell",))
        self.assertSame(serial, bad, step_index=0)
        # the comparison tolerances apply to the shared nodes, too
        self.assertSame(serial, bad, abs_error=1e-2, rel_error=1e-2)
        self.assertDiffers(serial, bad, regex, abs_error=1e-2, rel_error=1e-5)

        roundoff = make("roundoff", 1e-13)
        self.assertDiffers(serial, roundoff, "inconsistent values on nodes shared")
        self.assertSame(serial, roundoff, abs_error=1e-10, rel_error=1e-10)

    def testInconsistentSharedNaN(self):
        n = (9, 6)
        serial = write_series(self.dir, "serial", n)

        def modify(rank, step, center, name, block):
            if rank == 2 and name == "disp_x":
                block[0, 0] = np.nan
            return block

        bad = write_series(self.dir, "bad", n, procs=(3, 1), modify=modify)
        self.assertDiffers(
            serial,
            bad,
            r"point field 'disp_x' in .*inconsistent values .* max_abs=inf",
            abs_error=1e-2,
            rel_error=1e-2,
        )

    def testWrongValues(self):
        n = (8, 7, 5)
        serial = write_series(self.dir, "serial", n)

        def modify(rank, step, center, name, block):
            # interior entries of the last rank
            if rank == 5 and step == 0 and name in ("disp_z", "F_4"):
                block[1, 1, 1] += 0.5
            return block

        bad = write_series(self.dir, "bad", n, procs=(3, 2, 1), modify=modify)
        out = self.assertDiffers(
            serial, bad, r"t=0\.02: point field 'disp_z': max_abs=5\.000000e-01"
        )
        self.assertRegex(out, r"t=0\.02: cell field 'F_4': max_abs=5\.000000e-01")
        self.assertNotIn("inconsistent", out)
        self.assertNotIn("t=0.04", out)
        self.assertEqual(len(out.strip().splitlines()), 3, out)
        out = self.assertDiffers(serial, bad, "point field 'disp_z'", centers=("Node",))
        self.assertNotIn("F_4", out)
        out = self.assertDiffers(serial, bad, "cell field 'F_4'", centers=("Cell",))
        self.assertNotIn("disp_z", out)
        self.assertSame(serial, bad, abs_error=1.0, rel_error=1.0)

    def testWrongNodeLayout(self):
        """Node blocks that do not hold n_local+1 nodes per axis are rejected."""
        n = (9, 6)
        serial = write_series(self.dir, "serial", n)
        short = write_series(self.dir, "short", n, procs=(3, 1), node_layers=0)
        with self.assertRaisesRegex(
            RuntimeError, r"Attribute 'disp_x' on grid .* has spatial shape"
        ):
            self.compare(serial, short)
        # the cell data in that file is still fine
        self.assertSame(serial, short, centers=("Cell",))

    def testMissingRank(self):
        """Nodes (and cells) that no rank has written are an error."""
        n = (9, 6)
        serial = write_series(self.dir, "serial", n)
        par = write_series(self.dir, "par", n, procs=(3, 1))
        with open(par) as stream:
            lines = stream.read().splitlines(keepends=True)
        begin = [i for i, line in enumerate(lines) if 'Name="Rank1"' in line]
        end = [i for i, line in enumerate(lines) if 'Name="Rank2"' in line]
        for b, e in reversed(list(zip(begin, end))):
            del lines[b:e]
        with open(par, "w") as stream:
            stream.writelines(lines)
        for centers, center in ((("Node",), "node"), (("Cell",), "cell")):
            with self.assertRaisesRegex(
                RuntimeError, f"Incomplete coverage for {center} field"
            ):
                self.compare(serial, par, centers=centers)

    def testOverlappingCells(self):
        """Cell blocks must not overlap (only nodes are shared between ranks)."""
        n = (9, 6)
        serial = write_series(self.dir, "serial", n)
        par = write_series(self.dir, "par", n, procs=(3, 1))
        with open(par) as stream:
            text = stream.read()
        # move the second rank (cells 3-5) on top of the first one
        shifted = text.replace(">0.58905 0<", ">0.19635 0<")
        self.assertNotEqual(text, shifted)
        with open(par, "w") as stream:
            stream.write(shifted)
        with self.assertRaisesRegex(RuntimeError, "Overlapping data detected"):
            self.compare(serial, par, centers=("Cell",))

    def testCenterMismatch(self):
        """Node data that is missing from one of the files is an error."""
        n = (9, 6)
        serial = write_series(self.dir, "serial", n)
        par = write_series(self.dir, "par", n, procs=(3, 1), node_names=())
        with self.assertRaisesRegex(RuntimeError, "center mismatch for 'Node'"):
            self.compare(serial, par)

    def testCommandLine(self):
        """Exit codes and options as used by the XDMFDiff tester."""
        n = (9, 6)
        serial = write_series(self.dir, "serial", n)
        par = write_series(self.dir, "par", n, procs=(3, 1))

        def modify(rank, step, center, name, block):
            if rank == 1 and name == "disp_x":
                block[0, 0] += 1e-3
            return block

        bad = write_series(self.dir, "bad", n, procs=(3, 1), modify=modify)

        def run(*args):
            return subprocess.run(
                [sys.executable, SCRIPT] + list(args),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )

        tol = ["--abs-error", "1e-4", "--rel-error", "1e-4"]
        result = run(serial, par, "--centers", "both", *tol)
        self.assertEqual(result.returncode, 0, result.stdout)
        # the default is to compare cell data only
        result = run(serial, bad, *tol)
        self.assertEqual(result.returncode, 0, result.stdout)
        for center in ("node", "both"):
            result = run(serial, bad, "--centers", center, *tol)
            self.assertEqual(result.returncode, 1, result.stdout)
            self.assertIn("inconsistent values on nodes shared", result.stdout)


if __name__ == "__main__":
    unittest.main(module=__name__, verbosity=2)
