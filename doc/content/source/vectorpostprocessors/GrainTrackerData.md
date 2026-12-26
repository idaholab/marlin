# GrainTrackerData

!syntax description /VectorPostprocessors/GrainTrackerData

## Overview

Outputs one row per grain of a `GrainTracker`, sorted by the persistent grain id:

| Column | Content |
| - | - |
| `grain_id` | persistent grain id |
| `parent_id` | id of the grain this grain split off from, or -1 |
| `order_parameter` | index of the order parameter the grain occupies (after remapping) |
| `volume` | number of cells |
| `centroid_x`, `centroid_y`, `centroid_z` | centroid in cell coordinates (periodic directions are handled) |
| property columns | the values of the [GrainProperty.md] objects listed in [!param](/VectorPostprocessors/GrainTrackerData/properties), one column per component |

The table never shrinks. When the number of grains decreases it is padded with rows of
`grain_id = -1`; these rows carry no data.

## Example Input File Syntax

!listing test/tests/grain_tracker/grain_tracker_properties.i block=VectorPostprocessors

!syntax parameters /VectorPostprocessors/GrainTrackerData

!syntax inputs /VectorPostprocessors/GrainTrackerData

!syntax children /VectorPostprocessors/GrainTrackerData
